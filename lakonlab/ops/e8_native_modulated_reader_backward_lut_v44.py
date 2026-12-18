"""Private v44: frozen direct-X v23 with only immediate-BF16 sigmoid LUT calls."""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt
from .e8_native_direction_remat_logits_v7 import _finish_stat, _sum_stat
from .e8_native_silu_backward_cute_v9 import native_silu_backward_half_bf16
from .e8_sigmoid_lut_cute_v42 import sigmoid_bf16_lut as _sigmoid_bf16, sigmoid_table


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
def _db_projection_stripe(control_grad, write_weight, db_tile, debug_db, mma,
                          tid, first_row, stripe, diagnostic: cutlass.Constexpr):
    """Use native BF16 MMA, never an IEEE scalar rank-two approximation."""
    tm = mma.get_slice(tid)
    av = cute.make_tensor(control_grad.iterator, cute.make_layout((16, 32), stride=(32, 1)))
    bv = cute.make_tensor(write_weight.iterator, cute.make_layout((256, 32), stride=(32, 1)))
    cv = cute.make_tensor(control_grad.iterator, cute.make_layout((16, 256), stride=(256, 1)))
    ra = mma.make_fragment_A(tm.partition_A(av))
    rb = mma.make_fragment_B(tm.partition_B(bv))
    rc = mma.make_fragment_C(tm.partition_C(cv))
    ca = tm.partition_A(cute.make_identity_tensor((16, 32)))
    cb = tm.partition_B(cute.make_identity_tensor((256, 32)))
    cc = tm.partition_C(cute.make_identity_tensor((16, 256)))
    for j in cutlass.range_constexpr(cute.size(ra)):
        rr, kk = ca[j]
        ra[j] = cutlass.BFloat16(0.)
        if rr < 8 and kk < 2:
            ra[j] = control_grad[first_row + rr, kk]
    for j in cutlass.range_constexpr(cute.size(rb)):
        column, kk = cb[j]
        rb[j] = cutlass.BFloat16(0.)
        if kk < 2:
            source_column = (column // 128) * 768 + stripe * 128 + column % 128
            rb[j] = write_weight[kk, source_column]
    rc.fill(0.)
    cute.gemm(mma, rc, ra, rb, rc)
    for j in cutlass.range_constexpr(cute.size(rc)):
        rr, column = cc[j]
        if rr < 8:
            rounded = cutlass.BFloat16(rc[j])
            db_tile[rr, column] = rounded
            if cutlass.const_expr(diagnostic):
                source_column = (column // 128) * 768 + stripe * 128 + column % 128
                debug_db[first_row + rr, source_column] = rounded


@cute.jit
def _direction(x, gain, inv, sigmoid_lut,
               scale, gout, control_grad, write_weight, saved, prefix, statistics, db_tile,
               dl, ds, dshift, debug_prefix, debug_db, mma, tid, block,
               tokens: cutlass.Constexpr, mult: cutlass.Constexpr,
               eps: cutlass.Constexpr, diagnostic: cutlass.Constexpr):
    lane = tid % 32
    local_row = tid // 64
    halfwarp = (tid // 32) % 2
    sublane = tid % 64
    row = block * 8 + local_row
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
        yy0, yy1 = x[row, column], x[row, 768 + column]
        n0, n1 = _mul(_mul(yy0, i0), gain[0, column]), _mul(_mul(yy1, i1), gain[1, column])
        n0v[j], n1v[j] = n0, n1
        s0, s1 = _sigmoid_bf16(saved[local_row, column], sigmoid_lut), _sigmoid_bf16(saved[local_row, 768 + column], sigmoid_lut)
        # This coordinate has the same owner in both direction passes.
        # Original L was already diagnosed by the producer; its only remaining
        # use is this sigmoid. The existing statistics barrier protects reuse.
        saved[local_row, column] = cutlass.BFloat16(s0)
        saved[local_row, 768 + column] = cutlass.BFloat16(s1)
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
        _db_projection_stripe(control_grad, write_weight, db_tile, debug_db, mma,
                              tid, block * 8, stripe, diagnostic)
        cute.arch.sync_threads()
        for part in cutlass.range_constexpr(2):
            j = stripe * 2 + part
            column = sublane * 2 + part + stripe * 128
            mmix, rref = mixed[j], reference[j]
            s0 = cutlass.Float32(saved[local_row, column])
            s1 = cutlass.Float32(saved[local_row, 768 + column])
            a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s0)))
            a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s1)))
            original_g = prefix[1, local_row, column]
            factor = cutlass.Float32(cutlass.BFloat16(_add(1., cutlass.Float32(scale[row // tokens, column]))))
            grad = _mul(original_g, factor)
            gr = _mul(_mul(grr, 1. / 768), _mul(rref, 2.))
            gm = _add(_mul(grad, ratio), _mul(_mul(gmm, 1. / 768), _mul(mmix, 2.)))
            ghm, ghr = _mul(gm, .5), _mul(gr, .5)
            p0 = _add(_add(cutlass.Float32(db_tile[local_row, sublane * 2 + part]), ghr), _mul(ghm, a0))
            p1 = _add(_add(cutlass.Float32(db_tile[local_row, 128 + sublane * 2 + part]), ghr), _mul(ghm, a1))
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
        # Every consumer completes before the next stripe overwrites DBtile.
        cute.arch.sync_threads()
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
def _norm(x, gain, inv, carrier, saved, prefix, statistics, dx, gain_product,
          tid, block, with_carrier: cutlass.Constexpr):
    lane = tid % 32
    local_row = tid // 64
    halfwarp = (tid // 32) % 2
    sublane = tid % 64
    row = block * 8 + local_row
    xv = cute.make_rmem_tensor((12,), cutlass.Float32)
    gw = cute.make_rmem_tensor((12,), cutlass.Float32)
    pn = cute.make_rmem_tensor((2,), cutlass.Float32)
    for branch in cutlass.range_constexpr(2):
        inverse = inv[row, branch]
        for j in cutlass.range_constexpr(12):
            column = sublane * 2 + j % 2 + (j // 2) * 128
            xv[j] = x[row, branch * 768 + column]
            gn = _add(prefix[branch, local_row, column], cutlass.Float32(saved[local_row, branch * 768 + column]))
            gw[j] = _mul(gn, gain[branch, column])
            gain_product[row, branch * 768 + column] = _mul(gn, _mul(xv[j], inverse))
            product = _mul(gw[j], xv[j])
            if cutlass.const_expr(j < 2):
                pn[j] = product
            else:
                pn[j % 2] = _add(pn[j % 2], product)
        _finish_stat(pn, statistics, local_row, 0, lane, halfwarp)
        cute.arch.sync_threads()
        dot = _sum_stat(statistics, local_row, 0, lane)
        inv3 = _mul(_mul(inverse, inverse), inverse)
        normscale = _mul(_mul(_mul(dot, -.5), inv3), 1. / 768)
        for j in cutlass.range_constexpr(12):
            column = sublane * 2 + j % 2 + (j // 2) * 128
            result = _add(_mul(gw[j], inverse), _mul(normscale, _mul(xv[j], 2.)))
            if cutlass.const_expr(with_carrier):
                result = _add(result, carrier[row, branch * 768 + column])
            dx[row, branch * 768 + column] = result
        # Stat0 is recycled by the second branch only after every reader ends.
        cute.arch.sync_threads()


class ModulatedReaderBackwardLUT:
    @cute.jit
    def __call__(self, x: cute.Tensor, gain: cute.Tensor, inv: cute.Tensor,
                 hidden: cute.Tensor, pre: cute.Tensor, up: cute.Tensor,
                 down: cute.Tensor, scale: cute.Tensor, gout: cute.Tensor,
                 control_grad: cute.Tensor, write_weight: cute.Tensor,
                 carrier: cute.Tensor, dx: cute.Tensor, gain_product: cute.Tensor,
                 dl: cute.Tensor, gp: cute.Tensor, ds: cute.Tensor,
                 dshift: cute.Tensor, debug_l: cute.Tensor,
                 debug_prefix: cute.Tensor, debug_gh: cute.Tensor,
                 debug_da: cute.Tensor, debug_db: cute.Tensor, sigmoid_lut: cute.Tensor,
                 tokens: cutlass.Constexpr, mult: cutlass.Constexpr,
                 eps: cutlass.Constexpr, with_carrier: cutlass.Constexpr,
                 diagnostic: cutlass.Constexpr, stream: cuda.CUstream):
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        mma16 = cute.make_tiled_mma(op, cute.make_layout((1, 16, 1)))
        mma8 = cute.make_tiled_mma(op, cute.make_layout((1, 8, 1)))
        self.kernel(x, gain, inv, hidden, pre, up, down, scale, gout,
                    control_grad, write_weight, carrier, dx, gain_product,
                    dl, gp, ds, dshift, debug_l, debug_prefix,
                    debug_gh, debug_da, debug_db, sigmoid_lut, mma16, mma8, tokens, mult,
                    eps, with_carrier, diagnostic).launch(
                        grid=(x.shape[0] // 8, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Tensor, gain: cute.Tensor, inv: cute.Tensor,
               hidden: cute.Tensor, pre: cute.Tensor, up: cute.Tensor,
               down: cute.Tensor, scale: cute.Tensor, gout: cute.Tensor,
               control_grad: cute.Tensor, write_weight: cute.Tensor,
               carrier: cute.Tensor, dx: cute.Tensor, gain_product: cute.Tensor,
               dl: cute.Tensor, gp: cute.Tensor, ds: cute.Tensor,
               dshift: cute.Tensor, debug_l: cute.Tensor,
               debug_prefix: cute.Tensor, debug_gh: cute.Tensor,
               debug_da: cute.Tensor, debug_db: cute.Tensor, sigmoid_lut: cute.Tensor,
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
        db_tile = allocator.allocate_tensor(cutlass.BFloat16,
            cute.make_layout((8, 256), stride=(256, 1)), 16)
        gp_shared = cute.make_tensor(statistics.iterator,
                                    cute.make_layout((8, 32), stride=(32, 1)))
        _up_projection(hidden, up, saved, debug_l, mma16, tid, block * 8, diagnostic)
        cute.arch.sync_threads()
        _direction(x, gain, inv, sigmoid_lut, scale, gout, control_grad, write_weight,
                   saved, prefix, statistics, db_tile, dl, ds, dshift,
                   debug_prefix, debug_db, mma16, tid, block, tokens,
                   mult, eps, diagnostic)
        if tid < 256:
            _gh_gp(saved, up, pre, gp, gp_shared, debug_gh, mma8, tid,
                   block * 8, diagnostic)
        cute.arch.sync_threads()
        _down_projection(gp_shared, down, saved, debug_da, mma16, tid,
                         block * 8, diagnostic)
        cute.arch.sync_threads()
        _norm(x, gain, inv, carrier, saved, prefix, statistics, dx, gain_product,
              tid, block, with_carrier)


_compiled = {}


def native_modulated_reader_backward(x, gain, inv, hidden, pre, up, down,
        scale, gout, control_grad, write_weight, carrier=None, mult=2., eps=1e-6):
    """Return (DX, Dgain, DL, GP, Dscale, Dshift), with native ATen gain sum.

    control_grad is already divided by 2 and rounded to BF16; DL has X shape,
    GP is BF16 [B*T,24]. The caller retains native GU/GD/GW GEMMs and NC.
    """
    return _run(x, gain, inv, hidden, pre, up, down, scale, gout, control_grad,
                write_weight, carrier, mult, eps, False)[0]


def check_native_modulated_reader_backward(x, gain, inv, hidden, pre, up, down,
        scale, gout, control_grad, write_weight, carrier=None, mult=2., eps=1e-6):
    """Return (normal6, diagnostics L/prefix/DB/GH/GP/DA/DX/gain_product)."""
    return _run(x, gain, inv, hidden, pre, up, down, scale, gout, control_grad,
                write_weight, carrier, mult, eps, True)


def _run(x, gain, inv, hidden, pre, up, down, scale, gout, control_grad,
         write_weight, carrier, mult, eps, diagnostic):
    if x.ndim != 3:
        raise ValueError('requires X[B128,T256/288,1536]')
    b, t, width = x.shape
    n = b * t
    if b != 128 or t not in (256, 288) or width != 1536:
        raise ValueError('requires B128 T256/288 D1536 rank24')
    if (gain.shape != (2, 768) or inv.numel() != 2 * n
            or up.shape != (1536, 24) or down.shape != (24, 1536)
            or hidden.numel() != n * 24 or pre.numel() != n * 24
            or scale.shape != (b, 768) or gout.shape != (b, t, 768)
            or control_grad.numel() != n * 2 or write_weight.shape != (2, 1536)):
        raise ValueError('invalid fixed-shape native reader VJP operands')
    if any(z.dtype != torch.float32 for z in (x, gain, inv)):
        raise ValueError('X/gain/inverse RMS must remain FP32')
    low = (hidden, pre, up, down, scale, gout, control_grad, write_weight)
    if any(z.dtype != torch.bfloat16 for z in low):
        raise ValueError('projected/adjoint/pointwise operands must retain native BF16')
    operands = (x, gain, inv, *low)
    if not x.is_cuda or any(z.device != x.device for z in operands):
        raise ValueError('all operands must be on the same CUDA device')
    if any(not z.is_contiguous() for z in operands):
        raise ValueError('private native reader API requires contiguous inputs')
    if carrier is not None and (carrier.shape != x.shape or carrier.dtype != torch.float32
                                or carrier.device != x.device or not carrier.is_contiguous()):
        raise ValueError('carrier adjoint must be contiguous matching CUDA FP32')
    dx = torch.empty_like(x)
    gain_product = x.new_empty((n, 1536))
    dl = torch.empty_like(x, dtype=torch.bfloat16)
    gp = hidden.new_empty((n, 24))
    ds, dshift = x.new_empty((n // 8, 768)), x.new_empty((n // 8, 768))
    if diagnostic:
        debug = dict(L=torch.empty_like(dl), prefix=torch.empty_like(x),
                     GH=hidden.new_empty((n, 24)), GP=gp, DA=torch.empty_like(dl),
                     DX=dx, DB=torch.empty_like(dl), gain_product=gain_product)
    else:
        debug = dict(L=dl, prefix=x, GH=gp, DA=dl, DB=dl)
    tensors = (x.view(n, 1536), gain, inv.view(n, 2), hidden.view(n, 24),
        pre.view(n, 24), up, down, scale, gout.view(n, 768),
        control_grad.view(n, 2), write_weight,
        (x if carrier is None else carrier).view(n, 1536), dx.view(n, 1536),
        gain_product, dl.view(n, 1536), gp, ds, dshift,
        debug['L'].view(n, 1536), debug['prefix'].view(n, 1536),
        debug['GH'].view(n, 24), debug['DA'].view(n, 1536), debug['DB'].view(n, 1536),
        sigmoid_table(x.device))
    views = [from_dlpack(z.detach(), assumed_align=16) for z in tensors]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (x.device.index, b, t, carrier is not None, float(mult), float(eps), diagnostic)
    if key not in _compiled:
        _compiled[key] = cute.compile(ModulatedReaderBackwardLUT(), *views, t, mult, eps,
                                      carrier is not None, diagnostic, stream)
    _compiled[key](*views, stream)
    # native_reduce_config mirrors this native ATen FP32 column sum, including
    # four independent accumulators and CTA tree. Do not pre-sum eight rows.
    normal = (dx, gain_product.sum(0).reshape_as(gain), dl, gp,
              ds.view(b, t // 8, 768).sum(1).to(scale.dtype),
              dshift.view(b, t // 8, 768).sum(1).to(scale.dtype))
    return normal, (debug if diagnostic else {})
