"""Private v28 final-reader VJP: saved logits, FP32 G, native exact gain sum.

Derived from frozen v23 without its DB or AdaLN paths. This fixed M8/16-warp
kernel fuses direction + native GH/SiLU GP + DA + RMS input gradient.
Saved BF16 logits and NC policy is unchanged. Native GU/GD remain external.
Final reader has no separate carrier adjoint. Dgain retains the full FP32
product followed by ATen sum(0), never the joint writer eight-row tree.
No shared model/backend imports this standalone candidate.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt
from .e8_native_direction_remat_logits_v7 import _finish_stat, _sum_stat
from .e8_native_silu_backward_cute_v9 import native_silu_backward_half_bf16
from .e8_sigmoid_rcp_cute_v17 import sigmoid_bf16_rcp as _sigmoid_bf16


@dsl_user_op
def _final_dl_mul(a, b, *, loc=None, ip=None):
    # The frozen final-only Triton VJP uses mul.rn.ftz.f32 at this exact DL
    # boundary. Preserve that observable DL tensor, including signed zero;
    # all other direction/norm arithmetic and SiLU keep their native RN ops.
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip),
         cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        'mul.rn.ftz.f32 $0, $1, $2;', '=f,f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def _load_logits(logits, saved, debug_l, tid, first_row,
                 diagnostic: cutlass.Constexpr):
    for tile in cutlass.range_constexpr(24):
        index = tid + tile * 512
        rr, column = index // 1536, index % 1536
        value = logits[first_row + rr, column]
        saved[rr, column] = value
        if cutlass.const_expr(diagnostic):
            debug_l[first_row + rr, column] = value


@cute.jit
def _direction(x, gain, inv, gout, saved, prefix, statistics, dl,
               debug_prefix, tid, block, mult: cutlass.Constexpr,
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
        s0, s1 = _sigmoid_bf16(saved[local_row, column]), _sigmoid_bf16(saved[local_row, 768 + column])
        # This coordinate has the same owner in both direction passes.
        # Original L was already diagnosed by the producer; its only remaining
        # use is this sigmoid. The existing statistics barrier protects reuse.
        saved[local_row, column] = cutlass.BFloat16(s0)
        saved[local_row, 768 + column] = cutlass.BFloat16(s1)
        a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s0)))
        a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s1)))
        mmix = _mul(.5, _add(_mul(a0, n0), _mul(a1, n1)))
        rref = _mul(.5, _add(n0, n1))
        grad = gout[row, column]
        # B1 is temporarily unused. Each second-pass coordinate has the same
        # owner, which reads original FP32 G before replacing it with DN1.
        prefix[1, local_row, column] = grad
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
    for stripe in cutlass.range_constexpr(6):
        for part in cutlass.range_constexpr(2):
            j = stripe * 2 + part
            column = sublane * 2 + part + stripe * 128
            mmix, rref = mixed[j], reference[j]
            s0 = cutlass.Float32(saved[local_row, column])
            s1 = cutlass.Float32(saved[local_row, 768 + column])
            a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s0)))
            a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult, s1)))
            original_g = prefix[1, local_row, column]
            grad = original_g
            gr = _mul(_mul(grr, 1. / 768), _mul(rref, 2.))
            gm = _add(_mul(grad, ratio), _mul(_mul(gmm, 1. / 768), _mul(mmix, 2.)))
            ghm, ghr = _mul(gm, .5), _mul(gr, .5)
            p0 = _add(ghr, _mul(ghm, a0))
            p1 = _add(ghr, _mul(ghm, a1))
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
                result = cutlass.BFloat16(_final_dl_mul(ga, sig))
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
def _norm(x, gain, inv, saved, prefix, statistics, dx, gain_product,
          tid, block):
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
            dx[row, branch * 768 + column] = result
        # Stat0 is recycled by the second branch only after every reader ends.
        cute.arch.sync_threads()


class FinalReaderBackward:
    @cute.jit
    def __call__(self, x: cute.Tensor, gain: cute.Tensor, inv: cute.Tensor,
                 logits: cute.Tensor, pre: cute.Tensor, up: cute.Tensor,
                 down: cute.Tensor, gout: cute.Tensor, dx: cute.Tensor,
                 gain_product: cute.Tensor, dl: cute.Tensor, gp: cute.Tensor,
                 debug_l: cute.Tensor, debug_prefix: cute.Tensor,
                 debug_gh: cute.Tensor, debug_da: cute.Tensor,
                 mult: cutlass.Constexpr, eps: cutlass.Constexpr,
                 diagnostic: cutlass.Constexpr, stream: cuda.CUstream):
        op = cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16, 8, 16))
        mma16 = cute.make_tiled_mma(op, cute.make_layout((1, 16, 1)))
        mma8 = cute.make_tiled_mma(op, cute.make_layout((1, 8, 1)))
        self.kernel(x, gain, inv, logits, pre, up, down, gout, dx, gain_product,
                    dl, gp, debug_l, debug_prefix, debug_gh, debug_da,
                    mma16, mma8, mult, eps, diagnostic).launch(
                        grid=(x.shape[0] // 8, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Tensor, gain: cute.Tensor, inv: cute.Tensor,
               logits: cute.Tensor, pre: cute.Tensor, up: cute.Tensor,
               down: cute.Tensor, gout: cute.Tensor, dx: cute.Tensor,
               gain_product: cute.Tensor, dl: cute.Tensor, gp: cute.Tensor,
               debug_l: cute.Tensor, debug_prefix: cute.Tensor,
               debug_gh: cute.Tensor, debug_da: cute.Tensor,
               mma16: cute.TiledMma, mma8: cute.TiledMma,
               mult: cutlass.Constexpr, eps: cutlass.Constexpr,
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
        _load_logits(logits, saved, debug_l, tid, block * 8, diagnostic)
        cute.arch.sync_threads()
        _direction(x, gain, inv, gout, saved, prefix, statistics, dl,
                   debug_prefix, tid, block, mult, eps, diagnostic)
        if tid < 256:
            _gh_gp(saved, up, pre, gp, gp_shared, debug_gh, mma8, tid,
                   block * 8, diagnostic)
        cute.arch.sync_threads()
        _down_projection(gp_shared, down, saved, debug_da, mma16, tid,
                         block * 8, diagnostic)
        cute.arch.sync_threads()
        _norm(x, gain, inv, saved, prefix, statistics, dx, gain_product, tid, block)


_compiled = {}


def native_final_reader_backward(x, gain, inv, logits, pre, up, down, gout,
                                 mult=2., eps=1e-6):
    """Return DX/Dgain/DL/GP; native GU/GD and parameter casts stay external.

    This final-only ABI has FP32 G and no independent carrier gradient.
    Saved logits/NC policy and the native Dgain ATen sum tree are unchanged.
    """
    return _run(x, gain, inv, logits, pre, up, down, gout, mult, eps, False)[0]


def check_native_final_reader_backward(x, gain, inv, logits, pre, up, down, gout,
                                       mult=2., eps=1e-6):
    """Return (normal4, diagnostics L/prefix/GH/GP/DA/DX/gain_product)."""
    return _run(x, gain, inv, logits, pre, up, down, gout, mult, eps, True)


def _run(x, gain, inv, logits, pre, up, down, gout, mult, eps, diagnostic):
    if x.ndim != 3:
        raise ValueError('requires X[B128,T256/288,1536]')
    b, t, width = x.shape
    n = b * t
    if b != 128 or t not in (256, 288) or width != 1536:
        raise ValueError('requires B128 T256/288 D1536 rank24')
    if (gain.shape != (2, 768) or inv.numel() != 2 * n
            or logits.shape != x.shape or up.shape != (1536, 24)
            or down.shape != (24, 1536) or pre.numel() != n * 24
            or gout.shape != (b, t, 768)):
        raise ValueError('invalid fixed-shape native final VJP operands')
    if any(z.dtype != torch.float32 for z in (x, gain, inv, gout)):
        raise ValueError('X/gain/inverse RMS/final upstream must remain FP32')
    if any(z.dtype != torch.bfloat16 for z in (logits, pre, up, down)):
        raise ValueError('saved/projected operands must retain native BF16')
    operands = (x, gain, inv, logits, pre, up, down, gout)
    if not x.is_cuda or any(z.device != x.device for z in operands):
        raise ValueError('all operands must be on the same CUDA device')
    if any(not z.is_contiguous() for z in operands):
        raise ValueError('private native final API requires contiguous inputs')
    dx = torch.empty_like(x)
    gain_product = x.new_empty((n, 1536))
    dl = torch.empty_like(logits)
    gp = pre.new_empty((n, 24))
    if diagnostic:
        debug = dict(L=torch.empty_like(dl), prefix=torch.empty_like(x),
                     GH=pre.new_empty((n, 24)), GP=gp, DA=torch.empty_like(dl),
                     DX=dx, gain_product=gain_product)
    else:
        debug = dict(L=dl, prefix=x, GH=gp, DA=dl)
    tensors = (x.view(n,1536),gain,inv.view(n,2),logits.view(n,1536),pre.view(n,24),
        up,down,gout.view(n,768),dx.view(n,1536),gain_product,dl.view(n,1536),gp,
        debug['L'].view(n,1536),debug['prefix'].view(n,1536),
        debug['GH'].view(n,24),debug['DA'].view(n,1536))
    views = [from_dlpack(z.detach(), assumed_align=16) for z in tensors]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (x.device.index,b,t,float(mult),float(eps),diagnostic)
    if key not in _compiled:
        _compiled[key] = cute.compile(FinalReaderBackward(),*views,mult,eps,diagnostic,stream)
    _compiled[key](*views,stream)
    # Native contiguous FP32 [N,1536] column reduction, as native_reduce_config.
    # Never replace with M8 partials: that changes the exact gain-gradient tree.
    normal = (dx,gain_product.sum(0).reshape_as(gain),dl,gp)
    return normal,(debug if diagnostic else {})
