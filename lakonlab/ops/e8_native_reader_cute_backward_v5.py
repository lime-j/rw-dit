"""Bounded CuTe E8 direction VJP -> BF16 tensor-core GH experiment.

One fixed M8/eight-warp layout, with 48 KiB FP32 normalization scratch and
24 KiB XOR-swizzled BF16 DL. Native SiLU backward remains an independent ATen
operation. No model dispatch imports this prototype.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add


@dsl_user_op
def _div(a, b, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type,
        [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
        'div.rn.f32 $0, $1, $2;', '=f,f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@dsl_user_op
def _sqrt(a, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type, [cutlass.Float32(a).ir_value(loc=loc, ip=ip)],
        'sqrt.rn.f32 $0, $1;', '=f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip))


@cute.jit
def _native_warp_sum(p, lane):
    s = _add(_add(_add(p[0], p[1]), p[2]), p[3])
    for offset in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync(s, (lane + (16 >> offset)) % 32)
        s = _add(s, other)
    return cute.arch.shuffle_sync(s, 0)


class DirectionGH:
    @cute.jit
    def __call__(self, x:cute.Tensor, gain:cute.Tensor, inv:cute.Tensor,
                 logits:cute.Tensor, scale:cute.Tensor, gout:cute.Tensor,
                 db:cute.Tensor, up:cute.Tensor, dn:cute.Tensor,
                 dl:cute.Tensor, gh:cute.Tensor, ds:cute.Tensor, dh:cute.Tensor,
                 tokens:cutlass.Constexpr, mult:cutlass.Constexpr,
                 eps:cutlass.Constexpr, stream:cuda.CUstream):
        mma = cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16, cutlass.Float32, (16,8,16)),
            cute.make_layout((1,8,1)))
        self.kernel(x,gain,inv,logits,scale,gout,db,up,dn,dl,gh,ds,dh,
                    mma,tokens,mult,eps).launch(
            grid=(x.shape[0]//8,1,1), block=(256,1,1), stream=stream)

    @cute.kernel
    def kernel(self, x:cute.Tensor, gain:cute.Tensor, inv:cute.Tensor,
               logits:cute.Tensor, scale:cute.Tensor, gout:cute.Tensor,
               db:cute.Tensor, up:cute.Tensor, dn:cute.Tensor,
               dl:cute.Tensor, gh:cute.Tensor, ds:cute.Tensor, dh:cute.Tensor,
               mma:cute.TiledMma, tokens:cutlass.Constexpr,
               mult:cutlass.Constexpr, eps:cutlass.Constexpr):
        tid,_,_ = cute.arch.thread_idx()
        block,_,_ = cute.arch.block_idx()
        lane, warp = tid%32, tid//32
        row = block*8+warp
        smem = cutlass.utils.SmemAllocator()
        norm = smem.allocate_tensor(cutlass.Float32,
            cute.make_layout((8,1536), stride=(1536,1)), 16)
        saved = smem.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((8,1536),stride=(1536,1))),16)
        mixed = cute.make_rmem_tensor((24,),cutlass.Float32)
        reference = cute.make_rmem_tensor((24,),cutlass.Float32)
        pm = cute.make_rmem_tensor((4,),cutlass.Float32)
        pr = cute.make_rmem_tensor((4,),cutlass.Float32)
        pg = cute.make_rmem_tensor((4,),cutlass.Float32)
        i0, i1 = inv[row,0], inv[row,1]
        # Native D768 vectorized sum: lane*4 + j%4 + 128*(j//4),
        # four serial accumulators, six chunks, then offsets16/8/4/2/1.
        for j in cutlass.range_constexpr(24):
            c = lane*4 + j%4 + (j//4)*128
            n0 = _mul(_mul(x[row,c],i0),gain[0,c])
            n1 = _mul(_mul(x[row,768+c],i1),gain[1,c])
            norm[warp,c], norm[warp,768+c] = n0, n1
            l0,l1 = cutlass.Float32(logits[row,c]),cutlass.Float32(logits[row,768+c])
            s0 = cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l0)))))
            s1 = cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l1)))))
            a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
            a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
            m = _mul(.5,_add(_mul(a0,n0),_mul(a1,n1)))
            r = _mul(.5,_add(n0,n1))
            factor = cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
            g = _mul(cutlass.Float32(gout[row,c]),factor)
            mixed[j], reference[j] = m,r
            if cutlass.const_expr(j<4):
                pm[j%4],pr[j%4],pg[j%4] = _mul(m,m),_mul(r,r),_mul(g,m)
            else:
                pm[j%4] = _add(pm[j%4],_mul(m,m))
                pr[j%4] = _add(pr[j%4],_mul(r,r))
                pg[j%4] = _add(pg[j%4],_mul(g,m))
        mm = _mul(_native_warp_sum(pm,lane),1./768)
        rr = _mul(_native_warp_sum(pr,lane),1./768)
        dot = _native_warp_sum(pg,lane)
        am = _sqrt(cute.arch.fmax(mm,eps*eps))
        ar = _sqrt(cute.arch.fmax(rr,eps*eps))
        denom = cute.arch.fmax(am,eps)
        ratio = _div(ar,denom)
        gam = _mul(-dot,_div(ratio,denom))
        if am<eps: gam = cutlass.Float32(0.)
        gar = _div(dot,denom)
        grr = _div(gar,_mul(ar,2.))
        gmm = _div(gam,_mul(am,2.))
        if rr<eps*eps: grr = cutlass.Float32(0.)
        if mm<eps*eps: gmm = cutlass.Float32(0.)
        for j in cutlass.range_constexpr(24):
            c = lane*4+j%4+(j//4)*128
            m,r = mixed[j],reference[j]
            n0,n1 = norm[warp,c],norm[warp,768+c]
            l0,l1 = cutlass.Float32(logits[row,c]),cutlass.Float32(logits[row,768+c])
            s0 = cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l0)))))
            s1 = cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l1)))))
            a0 = cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
            a1 = cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
            original_g = cutlass.Float32(gout[row,c])
            factor = cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
            g = _mul(original_g,factor)
            gr = _mul(_mul(grr,1./768),_mul(r,2.))
            gm = _add(_mul(g,ratio),_mul(_mul(gmm,1./768),_mul(m,2.)))
            ghm,ghr = _mul(gm,.5),_mul(gr,.5)
            dn[row,c] = _add(_add(cutlass.Float32(db[row,c]),ghr),_mul(ghm,a0))
            dn[row,768+c] = _add(_add(cutlass.Float32(db[row,768+c]),ghr),_mul(ghm,a1))
            for branch in cutlass.range_constexpr(2):
                n = n0 if cutlass.const_expr(branch==0) else n1
                s = s0 if cutlass.const_expr(branch==0) else s1
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ghm,n)))
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ga,mult)))
                om = cutlass.Float32(cutlass.BFloat16(_add(1.,-s)))
                ga = cutlass.Float32(cutlass.BFloat16(_mul(ga,om)))
                value = cutlass.BFloat16(_mul(ga,s))
                saved[warp,branch*768+c] = value
                dl[row,branch*768+c] = value
            # Normalization values are dead; recycle 48 KiB for DS/DShift.
            norm[warp,c] = _mul(original_g,_mul(m,ratio))
            norm[warp,768+c] = original_g
        cute.arch.sync_threads()
        thread_mma = mma.get_slice(tid)
        av = cute.make_tensor(dl.iterator,cute.make_layout((16,32),stride=(32,1)))
        bv = cute.make_tensor(up.iterator,cute.make_layout((64,32),stride=(32,1)))
        cv = cute.make_tensor(gh.iterator,cute.make_layout((16,64),stride=(64,1)))
        ra = mma.make_fragment_A(thread_mma.partition_A(av))
        rb = mma.make_fragment_B(thread_mma.partition_B(bv))
        rc = mma.make_fragment_C(thread_mma.partition_C(cv))
        ca = thread_mma.partition_A(cute.make_identity_tensor((16,32)))
        cb = thread_mma.partition_B(cute.make_identity_tensor((64,32)))
        cc = thread_mma.partition_C(cute.make_identity_tensor((16,64)))
        rc.fill(0.)
        for chunk in range(48):
            for j in cutlass.range_constexpr(cute.size(ra)):
                mma_row,k = ca[j]
                ra[j] = cutlass.BFloat16(0.)
                if mma_row<8: ra[j] = saved[mma_row,chunk*32+k]
            for j in cutlass.range_constexpr(cute.size(rb)):
                c,k = cb[j]
                rb[j] = cutlass.BFloat16(0.)
                if c<24: rb[j] = up[chunk*32+k,c]
            cute.gemm(mma,rc,ra,rb,rc)
        for j in cutlass.range_constexpr(cute.size(rc)):
            mma_row,c = cc[j]
            if mma_row<8 and c<24: gh[block*8+mma_row,c] = cutlass.BFloat16(rc[j])
        for j in cutlass.range_constexpr(3):
            c = tid+j*256
            d0 = _add(_add(norm[0,c],norm[4,c]),_add(norm[2,c],norm[6,c]))
            d1 = _add(_add(norm[1,c],norm[5,c]),_add(norm[3,c],norm[7,c]))
            h0 = _add(_add(norm[0,768+c],norm[4,768+c]),_add(norm[2,768+c],norm[6,768+c]))
            h1 = _add(_add(norm[1,768+c],norm[5,768+c]),_add(norm[3,768+c],norm[7,768+c]))
            ds[block,c],dh[block,c] = _add(d0,d1),_add(h0,h1)


_compiled = {}


def native_reader_cute_backward(x,gain,inv,logits,scale,gout,db,pre,up,mult=2.,eps=1e-6):
    """Return DNprefix, DL, GP, DScale, DShift; native GU/GD/GW stay outside."""
    b,t,d = x.shape
    if d!=1536 or t not in (256,288) or b*t%8 or gain.shape!=(2,768) or up.shape!=(1536,24):
        raise ValueError('fixed M8 prototype requires E8 D768/rank24, T256/288')
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)):
        raise ValueError('carrier, norm gain and inverse statistics must be FP32')
    if any(z.dtype!=torch.bfloat16 for z in (logits,scale,gout,db,pre,up)):
        raise ValueError('all projected/cast operands must be BF16')
    x,gain,inv,logits,scale,gout,db,pre,up = (
        z.contiguous() for z in (x,gain,inv,logits,scale,gout,db,pre,up))
    dn = torch.empty_like(x); dl = torch.empty_like(logits); gh = torch.empty_like(pre)
    ds = x.new_empty((b*t//8,768)); dh = torch.empty_like(ds)
    tensors=(x.view(-1,1536),gain,inv.view(-1,2),logits.view(-1,1536),scale,
             gout.view(-1,768),db.view(-1,1536),up,dn.view(-1,1536),
             dl.view(-1,1536),gh.view(-1,24),ds,dh)
    views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key=(b,t,float(mult),float(eps))
    if key not in _compiled:
        _compiled[key]=cute.compile(DirectionGH(),*views,t,mult,eps,stream)
    _compiled[key](*views,stream)
    with torch.autocast('cuda',enabled=False):
        gp=torch.ops.aten.silu_backward.default(gh,pre)/2
    return dn,dl,gp,ds.view(b,t//8,768).sum(1).to(scale.dtype),dh.view(b,t//8,768).sum(1).to(scale.dtype)
