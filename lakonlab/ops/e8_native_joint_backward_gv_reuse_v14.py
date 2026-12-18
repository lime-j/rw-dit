"""Private v14: reuse prefix scratch for GV after an exact early Ddelta tree.

Fixed B128/T256-or-288/D768/rank24 BF16 controller specialization. The cached
writer statistics and inverse RMS must belong to the exact supplied forward
inputs. NC and native DB/GU/GD/GW stay outside. This is a standalone experiment;
no model/backend imports it. GPU correctness/resource validation is required.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda

from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt
from .e8_native_direction_remat_logits_v7 import _finish_stat, _sum_stat
from .e8_native_projection_norm_writer_cute_v5 import _sum_scratch_bf16
from .e8_native_silu_backward_cute_v9 import native_silu_backward_half_bf16


@cute.jit
def _sigmoid_bf16(value):
    return cutlass.Float32(cutlass.BFloat16(_div(1., _add(1., cute.math.exp(-cutlass.Float32(value))))))


@cute.jit
def _writer_y(h, u, alpha, coefficient, ratio):
    v = cutlass.Float32(cutlass.BFloat16(_mul(u, alpha)))
    tangent = _add(v, -_mul(h, ratio))
    update = cutlass.Float32(cutlass.BFloat16(_add(v, _mul(coefficient, tangent))))
    return _add(h, update)


@cute.jit
def _up_projection(hidden, up, saved, debug_l, mma, tid, first_row,
                   diagnostic: cutlass.Constexpr):
    tm = mma.get_slice(tid)
    av = cute.make_tensor(hidden.iterator, cute.make_layout((16, 32), stride=(32, 1)))
    bv = cute.make_tensor(up.iterator, cute.make_layout((256, 32), stride=(32, 1)))
    cv = cute.make_tensor(hidden.iterator, cute.make_layout((16, 256), stride=(256, 1)))
    ra = mma.make_fragment_A(tm.partition_A(av))
    rb = mma.make_fragment_B(tm.partition_B(bv))
    rc = mma.make_fragment_C(tm.partition_C(cv))
    ca = tm.partition_A(cute.make_identity_tensor((16, 32)))
    cb = tm.partition_B(cute.make_identity_tensor((256, 32)))
    cc = tm.partition_C(cute.make_identity_tensor((16, 256)))
    for j in cutlass.range_constexpr(cute.size(ra)):
        rr, kk = ca[j]
        ra[j] = cutlass.BFloat16(0.)
        if rr < 8 and kk < 24:
            ra[j] = hidden[first_row + rr, kk]
    for tile in range(6):
        for j in cutlass.range_constexpr(cute.size(rb)):
            column, kk = cb[j]
            rb[j] = cutlass.BFloat16(0.)
            if kk < 24:
                rb[j] = up[tile * 256 + column, kk]
        rc.fill(0.)
        cute.gemm(mma, rc, ra, rb, rc)
        for j in cutlass.range_constexpr(cute.size(rc)):
            rr, column = cc[j]
            if rr < 8:
                rounded = cutlass.BFloat16(rc[j])
                saved[rr, tile * 256 + column] = rounded
                if cutlass.const_expr(diagnostic):
                    debug_l[first_row + rr, tile * 256 + column] = rounded


@cute.jit
def _direction(h, value, gate, writer_l, delta, gain, inv, writer_stats,
               scale, gout, db, saved, prefix, statistics,
               dl, ds, dshift, debug_y, debug_prefix, tid, block,
               tokens: cutlass.Constexpr, mult: cutlass.Constexpr,
               eps: cutlass.Constexpr, diagnostic: cutlass.Constexpr):
    lane = tid % 32
    local_row = tid // 64
    halfwarp = (tid // 32) % 2
    sublane = tid % 64
    row = block * 8 + local_row
    coefficient = cutlass.Float32(delta[row // tokens, 0])
    wa0 = cutlass.Float32(cutlass.BFloat16(_mul(2., _sigmoid_bf16(writer_l[row, 0]))))
    wa1 = cutlass.Float32(cutlass.BFloat16(_mul(2., _sigmoid_bf16(writer_l[row, 1]))))
    wr0, wr1 = writer_stats[1, row * 2], writer_stats[1, row * 2 + 1]
    i0, i1 = inv[row, 0], inv[row, 1]
    n0v = cute.make_rmem_tensor((12,), cutlass.Float32)
    n1v = cute.make_rmem_tensor((12,), cutlass.Float32)
    mixed = cute.make_rmem_tensor((12,), cutlass.Float32)
    reference = cute.make_rmem_tensor((12,), cutlass.Float32)
    pm = cute.make_rmem_tensor((2,), cutlass.Float32)
    pr = cute.make_rmem_tensor((2,), cutlass.Float32)
    pg = cute.make_rmem_tensor((2,), cutlass.Float32)
    for j in cutlass.range_constexpr(12):
        column = sublane * 2 + j % 2 + (j // 2) * 128
        u = cutlass.Float32(cutlass.BFloat16(_mul(cutlass.Float32(value[row, column]),
                                               cutlass.Float32(gate[row // tokens, column]))))
        yy0 = _writer_y(h[row, column], u, wa0, coefficient, wr0)
        yy1 = _writer_y(h[row, 768 + column], u, wa1, coefficient, wr1)
        if cutlass.const_expr(diagnostic):
            debug_y[row, column], debug_y[row, 768 + column] = yy0, yy1
        n0, n1 = _mul(_mul(yy0, i0), gain[0, column]), _mul(_mul(yy1, i1), gain[1, column])
        n0v[j], n1v[j] = n0, n1
        s0, s1 = _sigmoid_bf16(saved[local_row, column]), _sigmoid_bf16(saved[local_row, 768 + column])
        a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s0)))
        a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s1)))
        mmix = _mul(.5, _add(_mul(a0, n0), _mul(a1, n1)))
        rref = _mul(.5, _add(n0, n1))
        factor = cutlass.Float32(cutlass.BFloat16(_add(1., cutlass.Float32(scale[row // tokens, column]))))
        grad = _mul(cutlass.Float32(gout[row, column]), factor)
        mixed[j], reference[j] = mmix, rref
        if cutlass.const_expr(j < 2):
            pm[j], pr[j], pg[j] = _mul(mmix, mmix), _mul(rref, rref), _mul(grad, mmix)
        else:
            pm[j % 2] = _add(pm[j % 2], _mul(mmix, mmix))
            pr[j % 2] = _add(pr[j % 2], _mul(rref, rref))
            pg[j % 2] = _add(pg[j % 2], _mul(grad, mmix))
    _finish_stat(pm, statistics, local_row, 0, lane, halfwarp)
    _finish_stat(pr, statistics, local_row, 1, lane, halfwarp)
    _finish_stat(pg, statistics, local_row, 2, lane, halfwarp)
    cute.arch.sync_threads()
    mm = _mul(_sum_stat(statistics, local_row, 0, lane), 1. / 768)
    rr = _mul(_sum_stat(statistics, local_row, 1, lane), 1. / 768)
    dot = _sum_stat(statistics, local_row, 2, lane)
    am, ar = _sqrt(cute.arch.fmax(mm, eps * eps)), _sqrt(cute.arch.fmax(rr, eps * eps))
    denom = cute.arch.fmax(am, eps)
    ratio = _div(ar, denom)
    gam = _mul(-dot, _div(ratio, denom))
    if am < eps:
        gam = cutlass.Float32(0.)
    grr = _div(_div(dot, denom), _mul(ar, 2.))
    gmm = _div(gam, _mul(am, 2.))
    if rr < eps * eps:
        grr = cutlass.Float32(0.)
    if mm < eps * eps:
        gmm = cutlass.Float32(0.)
    # The prefix planes are dead until the second pass. Stage both full-width
    # modulation products here, then preserve the native eight-row left sum.
    for j in cutlass.range_constexpr(12):
        column = sublane * 2 + j % 2 + (j // 2) * 128
        original_g = cutlass.Float32(gout[row, column])
        prefix[0, local_row, column] = _mul(original_g, _mul(mixed[j], ratio))
        prefix[1, local_row, column] = original_g
    cute.arch.sync_threads()
    for tile in cutlass.range_constexpr(2):
        column = tid + tile * 512
        if column < 768:
            dtotal, htotal = cutlass.Float32(0.), cutlass.Float32(0.)
            for partial_row in cutlass.range_constexpr(8):
                dtotal = _add(dtotal, prefix[0, partial_row, column])
                htotal = _add(htotal, prefix[1, partial_row, column])
            ds[block, column], dshift[block, column] = dtotal, htotal
    cute.arch.sync_threads()
    # Each owner reads its original gout from B1 before replacing that same
    # coordinate with branch1 prefix. No extra global gout load is introduced.
    for stripe in cutlass.range_constexpr(6):
        for part in cutlass.range_constexpr(2):
            j = stripe * 2 + part
            column = sublane * 2 + part + stripe * 128
            mmix, rref = mixed[j], reference[j]
            s0 = _sigmoid_bf16(saved[local_row, column])
            s1 = _sigmoid_bf16(saved[local_row, 768 + column])
            a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s0)))
            a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s1)))
            original_g = prefix[1, local_row, column]
            factor = cutlass.Float32(cutlass.BFloat16(_add(1., cutlass.Float32(scale[row // tokens, column]))))
            grad = _mul(original_g, factor)
            gr = _mul(_mul(grr, 1. / 768), _mul(rref, 2.))
            gm = _add(_mul(grad, ratio), _mul(_mul(gmm, 1. / 768), _mul(mmix, 2.)))
            ghm, ghr = _mul(gm, .5), _mul(gr, .5)
            p0 = _add(_add(cutlass.Float32(db[row, column]), ghr), _mul(ghm, a0))
            p1 = _add(_add(cutlass.Float32(db[row, 768 + column]), ghr), _mul(ghm, a1))
            prefix[0, local_row, column], prefix[1, local_row, column] = p0, p1
            if cutlass.const_expr(diagnostic):
                debug_prefix[row, column], debug_prefix[row, 768 + column] = p0, p1
            for branch in cutlass.range_constexpr(2):
                nv = n0v[j] if cutlass.const_expr(branch == 0) else n1v[j]
                sig = s0 if cutlass.const_expr(branch == 0) else s1
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ghm, nv)))
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ga, mult)))
                om = cutlass.Float32(cutlass.BFloat16(_add(1., -sig)))
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ga, om)))
                result = cutlass.BFloat16(_mul(ga, sig))
                saved[local_row, branch * 768 + column] = result
                dl[row, branch * 768 + column] = result
    # GH spans the entire shared DL tile, so it must await every producer.
    cute.arch.sync_threads()


@cute.jit
def _gh_gp(saved, up, pre, gp, gp_shared, debug_gh, mma, tid, first_row,
           diagnostic: cutlass.Constexpr):
    """Only the first eight warps call this unchanged K32/native-GH schedule."""
    tm = mma.get_slice(tid)
    av = cute.make_tensor(up.iterator, cute.make_layout((16, 32), stride=(32, 1)))
    bv = cute.make_tensor(up.iterator, cute.make_layout((64, 32), stride=(32, 1)))
    cv = cute.make_tensor(gp.iterator, cute.make_layout((16, 64), stride=(64, 1)))
    ra = mma.make_fragment_A(tm.partition_A(av))
    rb = mma.make_fragment_B(tm.partition_B(bv))
    rc = mma.make_fragment_C(tm.partition_C(cv))
    ca = tm.partition_A(cute.make_identity_tensor((16, 32)))
    cb = tm.partition_B(cute.make_identity_tensor((64, 32)))
    cc = tm.partition_C(cute.make_identity_tensor((16, 64)))
    rc.fill(0.)
    for chunk in range(48):
        for j in cutlass.range_constexpr(cute.size(ra)):
            rr, kk = ca[j]
            ra[j] = cutlass.BFloat16(0.)
            if rr < 8:
                ra[j] = saved[rr, chunk * 32 + kk]
        for j in cutlass.range_constexpr(cute.size(rb)):
            column, kk = cb[j]
            rb[j] = cutlass.BFloat16(0.)
            if column < 24:
                rb[j] = up[chunk * 32 + kk, column]
        cute.gemm(mma, rc, ra, rb, rc)
    for j in cutlass.range_constexpr(cute.size(rc)):
        rr, column = cc[j]
        if rr < 8 and column < 24:
            gh = cutlass.BFloat16(rc[j])
            result = native_silu_backward_half_bf16(gh, pre[first_row + rr, column])
            gp[first_row + rr, column] = result
            gp_shared[rr, column] = cutlass.Float32(result)
            if cutlass.const_expr(diagnostic):
                debug_gh[first_row + rr, column] = gh


@cute.jit
def _down_projection(gp_shared, down, saved, debug_da, mma, tid, first_row,
                     diagnostic: cutlass.Constexpr):
    tm = mma.get_slice(tid)
    av = cute.make_tensor(down.iterator, cute.make_layout((16, 32), stride=(32, 1)))
    bv = cute.make_tensor(down.iterator, cute.make_layout((256, 32), stride=(32, 1)))
    cv = cute.make_tensor(down.iterator, cute.make_layout((16, 256), stride=(256, 1)))
    ra = mma.make_fragment_A(tm.partition_A(av))
    rb = mma.make_fragment_B(tm.partition_B(bv))
    rc = mma.make_fragment_C(tm.partition_C(cv))
    ca = tm.partition_A(cute.make_identity_tensor((16, 32)))
    cb = tm.partition_B(cute.make_identity_tensor((256, 32)))
    cc = tm.partition_C(cute.make_identity_tensor((16, 256)))
    for j in cutlass.range_constexpr(cute.size(ra)):
        rr, kk = ca[j]
        ra[j] = cutlass.BFloat16(0.)
        if rr < 8 and kk < 24:
            ra[j] = cutlass.BFloat16(gp_shared[rr, kk])
    for tile in range(6):
        for j in cutlass.range_constexpr(cute.size(rb)):
            column, kk = cb[j]
            rb[j] = cutlass.BFloat16(0.)
            if kk < 24:
                rb[j] = down[kk, tile * 256 + column]
        rc.fill(0.)
        cute.gemm(mma, rc, ra, rb, rc)
        for j in cutlass.range_constexpr(cute.size(rc)):
            rr, column = cc[j]
            if rr < 8:
                rounded = cutlass.BFloat16(rc[j])
                saved[rr, tile * 256 + column] = rounded
                if cutlass.const_expr(diagnostic):
                    debug_da[first_row + rr, tile * 256 + column] = rounded


@cute.jit
def _delta_group8(first, second, lane):
    """Native eight-term left association across four physical two-value lanes."""
    base = lane - lane % 4
    total = cute.arch.shuffle_sync(first, base)
    total = _add(total, cute.arch.shuffle_sync(second, base))
    for neighbor in cutlass.range_constexpr(1, 4):
        total = _add(total, cute.arch.shuffle_sync(first, base + neighbor))
        total = _add(total, cute.arch.shuffle_sync(second, base + neighbor))
    return total


@cute.jit
def _read_delta_stats(statistics, row, lane):
    """Complete original XOR8/4/2/1 and masked-fourth-segment expression."""
    partial = cute.make_rmem_tensor((3,), cutlass.Float32)
    group = lane % 8
    for segment in cutlass.range_constexpr(3):
        lower = segment * 16 + group
        upper = lower + 8
        total = _add(statistics[row, 1 + lower // 32, lower % 32],
                     statistics[row, 1 + upper // 32, upper % 32])
        for step in cutlass.range_constexpr(3):
            total = _add(total, cute.arch.shuffle_sync(total, lane ^ (4 >> step)))
        partial[segment] = cute.arch.shuffle_sync(total, 0)
    return _add(_add(partial[0], partial[2]), _add(partial[1], cutlass.Float32(0.)))


@cute.jit
def _norm_writer(h, value, gate, writer_l, delta, gain, inv, writer_stats,
                 carrier, saved, prefix, statistics, dh, dv, dwriter_l,
                 dgate_partial, ddelta_partial, dgain_partial, debug_dy,
                 tid, block, tokens: cutlass.Constexpr,
                 with_carrier: cutlass.Constexpr, diagnostic: cutlass.Constexpr):
    lane = tid % 32
    local_row = tid // 64
    halfwarp = (tid // 32) % 2
    sublane = tid % 64
    row = block * 8 + local_row
    scratch = cute.make_tensor(prefix.iterator, cute.make_layout((8, 768), stride=(768, 1)))
    u = cute.make_rmem_tensor((12,), cutlass.Float32)
    du = cute.make_rmem_tensor((12,), cutlass.Float32)
    hv = cute.make_rmem_tensor((12,), cutlass.Float32)
    gwv = cute.make_rmem_tensor((12,), cutlass.Float32)
    pn = cute.make_rmem_tensor((2,), cutlass.Float32)
    pr = cute.make_rmem_tensor((2,), cutlass.Float32)
    coefficient = cutlass.Float32(delta[row // tokens, 0])
    delta_sum = cutlass.Float32(0.)
    for j in cutlass.range_constexpr(12):
        column = sublane * 2 + j % 2 + (j // 2) * 128
        u[j] = cutlass.Float32(cutlass.BFloat16(_mul(cutlass.Float32(value[row, column]),
                                                  cutlass.Float32(gate[row // tokens, column]))))
    for branch in cutlass.range_constexpr(2):
        sigmoid = _sigmoid_bf16(writer_l[row, branch])
        alpha = cutlass.Float32(cutlass.BFloat16(_mul(2., sigmoid)))
        hh = writer_stats[0, row * 2 + branch]
        denom = cute.arch.fmax(hh, 1.e-12)
        ratio = writer_stats[1, row * 2 + branch]
        inverse = inv[row, branch]
        for j in cutlass.range_constexpr(12):
            column = sublane * 2 + j % 2 + (j // 2) * 128
            hv[j] = h[row, branch * 768 + column]
            yy = _writer_y(hv[j], u[j], alpha, coefficient, ratio)
            gn = _add(prefix[branch, local_row, column], cutlass.Float32(saved[local_row, branch * 768 + column]))
            gwv[j] = _mul(gn, gain[branch, column])
            # Branch0 prefix is consumed at this coordinate before overwrite.
            scratch[local_row, column] = _mul(gn, _mul(yy, inverse))
            product = _mul(gwv[j], yy)
            if cutlass.const_expr(j < 2):
                pn[j] = product
            else:
                pn[j % 2] = _add(pn[j % 2], product)
        _finish_stat(pn, statistics, local_row, 0, lane, halfwarp)
        cute.arch.sync_threads()
        dot = _sum_stat(statistics, local_row, 0, lane)
        inv3 = _mul(_mul(inverse, inverse), inverse)
        normscale = _mul(_mul(_mul(dot, -.5), inv3), 1. / 768)
        # All gain products and the norm-dot statistic are consumed before
        # recycling prefix0 for GV and statistics1/2 for Ddelta partials.
        for stripe in cutlass.range_constexpr(2):
            column = tid + stripe * 512
            if column < 768:
                total = scratch[0, column]
                for partial_row in cutlass.range_constexpr(1, 8):
                    total = _add(total, scratch[partial_row, column])
                dgain_partial[block, branch * 768 + column] = total
        cute.arch.sync_threads()
        delta_pair = cutlass.Float32(0.)
        delta_lower = cutlass.Float32(0.)
        for j in cutlass.range_constexpr(12):
            column = sublane * 2 + j % 2 + (j // 2) * 128
            yy = _writer_y(hv[j], u[j], alpha, coefficient, ratio)
            grad = _add(_mul(gwv[j], inverse), _mul(normscale, _mul(yy, 2.)))
            if cutlass.const_expr(with_carrier):
                grad = _add(grad, carrier[row, branch * 768 + column])
            scratch[local_row, column] = grad
            if cutlass.const_expr(diagnostic):
                debug_dy[row, branch * 768 + column] = grad
            gi = cutlass.Float32(cutlass.BFloat16(grad))
            product = _mul(-_mul(gi, coefficient), hv[j])
            if cutlass.const_expr(j < 2):
                pr[j] = product
            else:
                pr[j % 2] = _add(pr[j % 2], product)
            vv = cutlass.Float32(cutlass.BFloat16(_mul(u[j], alpha)))
            delta_term = _mul(gi, _add(vv, -_mul(hv[j], ratio)))
            if cutlass.const_expr(j % 2 == 0):
                delta_pair = delta_term
            else:
                group = _delta_group8(delta_pair, delta_term, lane)
                if cutlass.const_expr((j // 2) % 2 == 0):
                    delta_lower = group
                else:
                    # Native XOR16 pairs adjacent 128-column chunks. Keep only
                    # virtual lanes0..15; these are sufficient for final lane0.
                    virtual = (j // 4) * 16 + halfwarp * 8 + lane // 4
                    if lane % 4 == 0:
                        statistics[local_row, 1 + virtual // 32, virtual % 32] = _add(delta_lower, group)
        # Stat0 is disjoint from the 48 Ddelta partials in stats1/2. The existing
        # gratio exchange barrier protects both reductions, without a new one.
        _finish_stat(pr, statistics, local_row, 0, lane, halfwarp)
        cute.arch.sync_threads()
        gratio = _sum_stat(statistics, local_row, 0, lane)
        if halfwarp == 0:
            delta_sum = _add(delta_sum, _read_delta_stats(statistics, local_row, lane))
        gdot = _div(gratio, denom)
        gdenom = _mul(-gratio, _div(ratio, denom))
        if hh < 1.e-12:
            gdenom = cutlass.Float32(0.)
        for j in cutlass.range_constexpr(12):
            column = sublane * 2 + j % 2 + (j // 2) * 128
            vv = cutlass.Float32(cutlass.BFloat16(_mul(u[j], alpha)))
            gi = cutlass.Float32(cutlass.BFloat16(scratch[local_row, column]))
            gpart = _mul(gi, coefficient)
            gh_square = _mul(gdenom, _mul(2., hv[j]))
            gh_radial, gh_dot = _mul(-gpart, ratio), _mul(gdot, vv)
            dh[row, branch * 768 + column] = _add(_add(_add(scratch[local_row, column], gh_radial), gh_square), gh_dot)
            grad_v = cutlass.Float32(cutlass.BFloat16(_add(_add(gi, gpart), _mul(gdot, hv[j]))))
            contribution = cutlass.Float32(cutlass.BFloat16(_mul(alpha, grad_v)))
            if cutlass.const_expr(branch == 0):
                # DA branch0 is dead. Preserve the original +0 FP32 addition
                # before BF16 storage, including its signed-zero behavior.
                saved[local_row, column] = cutlass.BFloat16(_add(0., contribution))
            else:
                du[j] = _add(cutlass.Float32(saved[local_row, column]), contribution)
            scratch[local_row, column] = cutlass.Float32(cutlass.BFloat16(_mul(grad_v, u[j])))
        cute.arch.sync_threads()
        if halfwarp == 0:
            gl = cutlass.Float32(cutlass.BFloat16(_sum_scratch_bf16(scratch, local_row, lane)))
            gl = cutlass.Float32(cutlass.BFloat16(_mul(2., gl)))
            om = cutlass.Float32(cutlass.BFloat16(_add(1., -sigmoid)))
            gl = cutlass.Float32(cutlass.BFloat16(_mul(gl, om)))
            if lane == 0:
                dwriter_l[row, branch] = cutlass.BFloat16(_mul(gl, sigmoid))
        cute.arch.sync_threads()
    if halfwarp == 0 and lane == 0:
        ddelta_partial[row // tokens, row % tokens] = delta_sum
    for j in cutlass.range_constexpr(12):
        column = sublane * 2 + j % 2 + (j // 2) * 128
        grad_u = cutlass.Float32(cutlass.BFloat16(du[j]))
        dv[row, column] = cutlass.BFloat16(_mul(grad_u, cutlass.Float32(gate[row // tokens, column])))
        scratch[local_row, column] = cutlass.Float32(cutlass.BFloat16(_mul(grad_u, cutlass.Float32(value[row, column]))))
    cute.arch.sync_threads()
    for stripe in cutlass.range_constexpr(2):
        column = tid + stripe * 512
        if column < 768:
            total = scratch[0, column]
            for partial_row in cutlass.range_constexpr(1, 8):
                total = _add(total, scratch[partial_row, column])
            dgate_partial[block, column] = total


class JointBackwardGVReuse:
    @cute.jit
    def __call__(self, h: cute.Tensor, value: cute.Tensor, gate: cute.Tensor,
                 writer_l: cute.Tensor, delta: cute.Tensor, gain: cute.Tensor,
                 inv: cute.Tensor, writer_stats: cute.Tensor, hidden: cute.Tensor,
                 pre: cute.Tensor, up: cute.Tensor, down: cute.Tensor,
                 scale: cute.Tensor, gout: cute.Tensor, db: cute.Tensor,
                 carrier: cute.Tensor, dh: cute.Tensor, dv: cute.Tensor,
                 dgate_partial: cute.Tensor, dwriter_l: cute.Tensor,
                 ddelta_partial: cute.Tensor, dgain_partial: cute.Tensor,
                 dl: cute.Tensor, gp: cute.Tensor, ds: cute.Tensor,
                 dshift: cute.Tensor, debug_y: cute.Tensor, debug_l: cute.Tensor,
                 debug_prefix: cute.Tensor, debug_gh: cute.Tensor,
                 debug_da: cute.Tensor, debug_dy: cute.Tensor,
                 tokens: cutlass.Constexpr, mult: cutlass.Constexpr,
                 eps: cutlass.Constexpr, with_carrier: cutlass.Constexpr,
                 diagnostic: cutlass.Constexpr, stream: cuda.CUstream):
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        mma16 = cute.make_tiled_mma(op, cute.make_layout((1, 16, 1)))
        mma8 = cute.make_tiled_mma(op, cute.make_layout((1, 8, 1)))
        self.kernel(h, value, gate, writer_l, delta, gain, inv, writer_stats,
                    hidden, pre, up, down, scale, gout, db, carrier, dh, dv,
                    dgate_partial, dwriter_l, ddelta_partial, dgain_partial,
                    dl, gp, ds, dshift, debug_y, debug_l, debug_prefix,
                    debug_gh, debug_da, debug_dy, mma16, mma8, tokens, mult,
                    eps, with_carrier, diagnostic).launch(
                        grid=(h.shape[0] // 8, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, h: cute.Tensor, value: cute.Tensor, gate: cute.Tensor,
               writer_l: cute.Tensor, delta: cute.Tensor, gain: cute.Tensor,
               inv: cute.Tensor, writer_stats: cute.Tensor, hidden: cute.Tensor,
               pre: cute.Tensor, up: cute.Tensor, down: cute.Tensor,
               scale: cute.Tensor, gout: cute.Tensor, db: cute.Tensor,
               carrier: cute.Tensor, dh: cute.Tensor, dv: cute.Tensor,
               dgate_partial: cute.Tensor, dwriter_l: cute.Tensor,
               ddelta_partial: cute.Tensor, dgain_partial: cute.Tensor,
               dl: cute.Tensor, gp: cute.Tensor, ds: cute.Tensor,
               dshift: cute.Tensor, debug_y: cute.Tensor, debug_l: cute.Tensor,
               debug_prefix: cute.Tensor, debug_gh: cute.Tensor,
               debug_da: cute.Tensor, debug_dy: cute.Tensor,
               mma16: cute.TiledMma, mma8: cute.TiledMma,
               tokens: cutlass.Constexpr, mult: cutlass.Constexpr,
               eps: cutlass.Constexpr, with_carrier: cutlass.Constexpr,
               diagnostic: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        allocator = cutlass.utils.SmemAllocator()
        saved = allocator.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3, 3, 6), 0,
                cute.make_layout((8, 1536), stride=(1536, 1))), 16)
        prefix = allocator.allocate_tensor(cutlass.Float32,
            cute.make_layout((2, 8, 768), stride=(6144, 768, 1)), 16)
        statistics = allocator.allocate_tensor(cutlass.Float32,
            cute.make_layout((8, 3, 32), stride=(96, 32, 1)), 16)
        gp_shared = cute.make_tensor(statistics.iterator,
                                    cute.make_layout((8, 32), stride=(32, 1)))
        _up_projection(hidden, up, saved, debug_l, mma16, tid, block * 8, diagnostic)
        cute.arch.sync_threads()
        _direction(h, value, gate, writer_l, delta, gain, inv, writer_stats,
                   scale, gout, db, saved, prefix, statistics,
                   dl, ds, dshift, debug_y, debug_prefix, tid, block, tokens,
                   mult, eps, diagnostic)
        # Direction's final barrier protects shared DL and dead statistics.
        if tid < 256:
            _gh_gp(saved, up, pre, gp, gp_shared, debug_gh, mma8, tid,
                   block * 8, diagnostic)
        cute.arch.sync_threads()
        _down_projection(gp_shared, down, saved, debug_da, mma16, tid,
                         block * 8, diagnostic)
        cute.arch.sync_threads()
        _norm_writer(h, value, gate, writer_l, delta, gain, inv, writer_stats,
                     carrier, saved, prefix, statistics, dh, dv, dwriter_l,
                     dgate_partial, ddelta_partial, dgain_partial, debug_dy,
                     tid, block, tokens, with_carrier, diagnostic)


_compiled = {}


def native_joint_backward_cute(h, value, gate, writer_logits, delta, gain, inv,
        writer_stats, hidden, pre, up, down, scale, gout, db, carrier=None,
        mult=2., eps=1e-6):
    """Return ten gradients; DL has H shape, GP is BF16 [B*T,24]."""
    return _run(h, value, gate, writer_logits, delta, gain, inv, writer_stats,
                hidden, pre, up, down, scale, gout, db, carrier, mult, eps, False)[0]


def check_native_joint_backward(h, value, gate, writer_logits, delta, gain, inv,
        writer_stats, hidden, pre, up, down, scale, gout, db, carrier=None,
        mult=2., eps=1e-6):
    """Return (normal10, dict Y/L/prefix/GH/GP/DA/norm_DY/delta_partial) for diagnosis only."""
    return _run(h, value, gate, writer_logits, delta, gain, inv, writer_stats,
                hidden, pre, up, down, scale, gout, db, carrier, mult, eps, True)


def _run(h, value, gate, writer_logits, delta, gain, inv, writer_stats,
         hidden, pre, up, down, scale, gout, db, carrier, mult, eps, diagnostic):
    if h.ndim != 3:
        raise ValueError('requires H[B128,T256/288,1536]')
    b, t, width = h.shape
    n = b * t
    if b != 128 or t not in (256, 288) or width != 1536:
        raise ValueError('requires B128 T256/288 D1536 rank24')
    if (value.shape != (b, t, 768) or gate.shape != (b, 768)
            or writer_logits.shape != (b, t, 2) or delta.shape != (b, 1)
            or gain.shape != (2, 768) or inv.numel() != 2 * n
            or writer_stats.shape != (2, 2 * n) or up.shape != (1536, 24)
            or down.shape != (24, 1536) or hidden.numel() != n * 24
            or pre.numel() != n * 24 or scale.shape != (b, 768)
            or gout.shape != value.shape or db.shape != h.shape):
        raise ValueError('invalid fixed-shape native joint VJP operands')
    if any(z.dtype != torch.float32 for z in (h, gain, inv, writer_stats)):
        raise ValueError('H/gain/inverse RMS/cached writer statistics must remain FP32')
    low = (value, gate, writer_logits, delta, hidden, pre, up, down, scale, gout, db)
    if any(z.dtype != torch.bfloat16 for z in low):
        raise ValueError('projected/adjoint/pointwise operands must retain native BF16')
    operands = (h, value, gate, writer_logits, delta, gain, inv, writer_stats,
                hidden, pre, up, down, scale, gout, db)
    if not h.is_cuda or any(z.device != h.device for z in operands):
        raise ValueError('all operands must be on the same CUDA device')
    if any(not z.is_contiguous() for z in operands):
        raise ValueError('private native joint API requires contiguous inputs')
    if carrier is not None and (carrier.shape != h.shape or carrier.dtype != torch.float32
                                or carrier.device != h.device or not carrier.is_contiguous()):
        raise ValueError('carrier adjoint must be contiguous matching CUDA FP32')
    dh, dv = torch.empty_like(h), torch.empty_like(value)
    dwriter = torch.empty_like(writer_logits)
    dgate = h.new_empty((n // 8, 768))
    ddelta = h.new_empty((b, t))
    dgain = h.new_empty((n // 8, 1536))
    dl = torch.empty_like(db)
    gp = hidden.new_empty((n, 24))
    ds, dshift = h.new_empty((n // 8, 768)), h.new_empty((n // 8, 768))
    if diagnostic:
        debug = dict(Y=torch.empty_like(h), L=torch.empty_like(db),
                     prefix=torch.empty_like(h), GH=hidden.new_empty((n, 24)),
                     GP=gp, DA=torch.empty_like(db), norm_DY=torch.empty_like(h), delta_partial=ddelta)
    else:
        debug = dict(Y=h, L=db, prefix=h, GH=gp, GP=gp, DA=db, norm_DY=h)
    tensors = (h.view(n, 1536), value.view(n, 768), gate, writer_logits.view(n, 2),
        delta, gain, inv.view(n, 2), writer_stats, hidden.view(n, 24), pre.view(n, 24),
        up, down, scale, gout.view(n, 768), db.view(n, 1536),
        (h if carrier is None else carrier).view(n, 1536), dh.view(n, 1536),
        dv.view(n, 768), dgate, dwriter.view(n, 2), ddelta, dgain, dl.view(n, 1536),
        gp, ds, dshift, debug['Y'].view(n, 1536), debug['L'].view(n, 1536),
        debug['prefix'].view(n, 1536), debug['GH'].view(n, 24),
        debug['DA'].view(n, 1536), debug['norm_DY'].view(n, 1536))
    views = [from_dlpack(z.detach(), assumed_align=16) for z in tensors]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (h.device.index, b, t, carrier is not None, float(mult), float(eps), diagnostic)
    if key not in _compiled:
        _compiled[key] = cute.compile(JointBackwardGVReuse(), *views, t, mult, eps,
                                      carrier is not None, diagnostic, stream)
    _compiled[key](*views, stream)
    normal = (dh, dv, dgate.view(b, t // 8, 768).sum(1).to(gate.dtype), dwriter,
              ddelta.sum(1, keepdim=True).to(delta.dtype), dgain.sum(0).reshape_as(gain),
              dl, gp, ds.view(b, t // 8, 768).sum(1).to(scale.dtype),
              dshift.view(b, t // 8, 768).sum(1).to(scale.dtype))
    return normal, (debug if diagnostic else {})
