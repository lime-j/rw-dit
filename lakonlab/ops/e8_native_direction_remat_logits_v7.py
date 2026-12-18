"""Private fixed-shape CuTe direction VJP rematerializing native BF16 logits.

Each CTA retains the accepted eight-row modulation partial. Two phases each
process four rows with two warps per row. Native per-lane four accumulators and
six width chunks are split as two accumulators per physical lane; an exact
pair combine restores the four-accumulator sum before the 32-lane reduction.
No shared model/backend imports this experiment.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt


@cute.jit
def _project_logits(hidden,up,saved,debug,mma,tid,first_row,check_logits:cutlass.Constexpr):
    thread_mma=mma.get_slice(tid)
    av=cute.make_tensor(hidden.iterator,cute.make_layout((16,32),stride=(32,1)))
    bv=cute.make_tensor(up.iterator,cute.make_layout((256,32),stride=(32,1)))
    cv=cute.make_tensor(hidden.iterator,cute.make_layout((16,256),stride=(256,1)))
    ra=mma.make_fragment_A(thread_mma.partition_A(av))
    rb=mma.make_fragment_B(thread_mma.partition_B(bv))
    rc=mma.make_fragment_C(thread_mma.partition_C(cv))
    ca=thread_mma.partition_A(cute.make_identity_tensor((16,32)))
    cb=thread_mma.partition_B(cute.make_identity_tensor((256,32)))
    cc=thread_mma.partition_C(cute.make_identity_tensor((16,256)))
    for j in cutlass.range_constexpr(cute.size(ra)):
        r,k=ca[j];ra[j]=cutlass.BFloat16(0.)
        if r<4 and k<24:ra[j]=hidden[first_row+r,k]
    for tile in range(6):
        for j in cutlass.range_constexpr(cute.size(rb)):
            c,k=cb[j];rb[j]=cutlass.BFloat16(0.)
            if k<24:rb[j]=up[tile*256+c,k]
        rc.fill(0.)
        cute.gemm(mma,rc,ra,rb,rc)
        for j in cutlass.range_constexpr(cute.size(rc)):
            r,c=cc[j]
            if r<4:
                value=cutlass.BFloat16(rc[j]);saved[r,tile*256+c]=value
                if cutlass.const_expr(check_logits):debug[first_row+r,tile*256+c]=value


@cute.jit
def _finish_stat(p,statistics,row,stat,lane,halfwarp):
    # Physical even/odd lanes own native accumulators (0,1)/(2,3).
    other0=cute.arch.shuffle_sync(p[0],lane^1)
    other1=cute.arch.shuffle_sync(p[1],lane^1)
    value=_add(_add(_add(p[0],p[1]),other0),other1)
    if lane%2==0:statistics[row,stat,halfwarp*16+lane//2]=value


@cute.jit
def _sum_stat(statistics,row,stat,lane):
    value=statistics[row,stat,lane]
    for offset in cutlass.range_constexpr(5):
        value=_add(value,cute.arch.shuffle_sync(value,(lane+(16>>offset))%32))
    return cute.arch.shuffle_sync(value,0)


class RematDirection:
    @cute.jit
    def __call__(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
                 hidden:cute.Tensor,up:cute.Tensor,scale:cute.Tensor,gout:cute.Tensor,
                 db:cute.Tensor,dn:cute.Tensor,dl:cute.Tensor,ds:cute.Tensor,dh:cute.Tensor,
                 debug:cute.Tensor,tokens:cutlass.Constexpr,mult:cutlass.Constexpr,
                 eps:cutlass.Constexpr,check_logits:cutlass.Constexpr,stream:cuda.CUstream):
        mma=cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(
            cutlass.BFloat16,cutlass.Float32,(16,8,16)),cute.make_layout((1,8,1)))
        self.kernel(x,gain,inv,hidden,up,scale,gout,db,dn,dl,ds,dh,debug,mma,
                    tokens,mult,eps,check_logits).launch(
            grid=(x.shape[0]//8,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
               hidden:cute.Tensor,up:cute.Tensor,scale:cute.Tensor,gout:cute.Tensor,
               db:cute.Tensor,dn:cute.Tensor,dl:cute.Tensor,ds:cute.Tensor,dh:cute.Tensor,
               debug:cute.Tensor,mma:cute.TiledMma,tokens:cutlass.Constexpr,
               mult:cutlass.Constexpr,eps:cutlass.Constexpr,check_logits:cutlass.Constexpr):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx()
        lane=tid%32;local_row=tid//64;halfwarp=(tid//32)%2;sublane=tid%64
        smem=cutlass.utils.SmemAllocator()
        saved=smem.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((4,1536),stride=(1536,1))),16)
        scratch=smem.allocate_tensor(cutlass.Float32,
            cute.make_layout((4,1536),stride=(1536,1)),16)
        first=smem.allocate_tensor(cutlass.Float32,cute.make_layout((2,768),stride=(768,1)),16)
        statistics=smem.allocate_tensor(cutlass.Float32,
            cute.make_layout((4,3,32),stride=(96,32,1)),16)
        n0v=cute.make_rmem_tensor((12,),cutlass.Float32)
        n1v=cute.make_rmem_tensor((12,),cutlass.Float32)
        mixed=cute.make_rmem_tensor((12,),cutlass.Float32)
        reference=cute.make_rmem_tensor((12,),cutlass.Float32)
        pm=cute.make_rmem_tensor((2,),cutlass.Float32)
        pr=cute.make_rmem_tensor((2,),cutlass.Float32)
        pg=cute.make_rmem_tensor((2,),cutlass.Float32)
        for phase in range(2):
            row=block*8+phase*4+local_row
            _project_logits(hidden,up,saved,debug,mma,tid,block*8+phase*4,check_logits)
            cute.arch.sync_threads()
            i0,i1=inv[row,0],inv[row,1]
            for j in cutlass.range_constexpr(12):
                c=sublane*2+j%2+(j//2)*128
                n0=_mul(_mul(x[row,c],i0),gain[0,c])
                n1=_mul(_mul(x[row,768+c],i1),gain[1,c])
                n0v[j],n1v[j]=n0,n1
                l0,l1=cutlass.Float32(saved[local_row,c]),cutlass.Float32(saved[local_row,768+c])
                s0=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l0)))))
                s1=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l1)))))
                a0=cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
                a1=cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
                m=_mul(.5,_add(_mul(a0,n0),_mul(a1,n1)))
                r=_mul(.5,_add(n0,n1))
                factor=cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
                g=_mul(cutlass.Float32(gout[row,c]),factor)
                mixed[j],reference[j]=m,r
                if cutlass.const_expr(j<2):pm[j],pr[j],pg[j]=_mul(m,m),_mul(r,r),_mul(g,m)
                else:
                    pm[j%2]=_add(pm[j%2],_mul(m,m))
                    pr[j%2]=_add(pr[j%2],_mul(r,r))
                    pg[j%2]=_add(pg[j%2],_mul(g,m))
            _finish_stat(pm,statistics,local_row,0,lane,halfwarp)
            _finish_stat(pr,statistics,local_row,1,lane,halfwarp)
            _finish_stat(pg,statistics,local_row,2,lane,halfwarp)
            cute.arch.sync_threads()
            mm=_mul(_sum_stat(statistics,local_row,0,lane),1./768)
            rr=_mul(_sum_stat(statistics,local_row,1,lane),1./768)
            dot=_sum_stat(statistics,local_row,2,lane)
            am=_sqrt(cute.arch.fmax(mm,eps*eps));ar=_sqrt(cute.arch.fmax(rr,eps*eps))
            denom=cute.arch.fmax(am,eps);ratio=_div(ar,denom)
            gam=_mul(-dot,_div(ratio,denom))
            if am<eps:gam=cutlass.Float32(0.)
            gar=_div(dot,denom)
            grr=_div(gar,_mul(ar,2.));gmm=_div(gam,_mul(am,2.))
            if rr<eps*eps:grr=cutlass.Float32(0.)
            if mm<eps*eps:gmm=cutlass.Float32(0.)
            for j in cutlass.range_constexpr(12):
                c=sublane*2+j%2+(j//2)*128
                m,r=mixed[j],reference[j];n0,n1=n0v[j],n1v[j]
                l0,l1=cutlass.Float32(saved[local_row,c]),cutlass.Float32(saved[local_row,768+c])
                s0=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l0)))))
                s1=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l1)))))
                a0=cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
                a1=cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
                original_g=cutlass.Float32(gout[row,c])
                factor=cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
                g=_mul(original_g,factor)
                gr=_mul(_mul(grr,1./768),_mul(r,2.))
                gm=_add(_mul(g,ratio),_mul(_mul(gmm,1./768),_mul(m,2.)))
                ghm,ghr=_mul(gm,.5),_mul(gr,.5)
                dn[row,c]=_add(_add(cutlass.Float32(db[row,c]),ghr),_mul(ghm,a0))
                dn[row,768+c]=_add(_add(cutlass.Float32(db[row,768+c]),ghr),_mul(ghm,a1))
                for branch in cutlass.range_constexpr(2):
                    n=n0 if cutlass.const_expr(branch==0) else n1
                    s=s0 if cutlass.const_expr(branch==0) else s1
                    ga=cutlass.Float32(cutlass.BFloat16(_mul(ghm,n)))
                    ga=cutlass.Float32(cutlass.BFloat16(_mul(ga,mult)))
                    om=cutlass.Float32(cutlass.BFloat16(_add(1.,-s)))
                    ga=cutlass.Float32(cutlass.BFloat16(_mul(ga,om)))
                    dl[row,branch*768+c]=cutlass.BFloat16(_mul(ga,s))
                scratch[local_row,c]=_mul(original_g,_mul(m,ratio))
                scratch[local_row,768+c]=original_g
            cute.arch.sync_threads()
            for j in cutlass.range_constexpr(3):
                c=tid+j*256
                dval=cutlass.Float32(0.);hval=cutlass.Float32(0.)
                if phase!=0:dval,hval=first[0,c],first[1,c]
                for r in cutlass.range_constexpr(4):
                    dval=_add(dval,scratch[r,c]);hval=_add(hval,scratch[r,768+c])
                if phase==0:first[0,c],first[1,c]=dval,hval
                else:ds[block,c],dh[block,c]=dval,hval
            cute.arch.sync_threads()


_compiled={}


def native_direction_remat_logits(x,gain,inv,hidden,up,scale,gout,db,mult=2.,eps=1e-6):
    """Return DNprefix, DL, DScale, DShift; all outside GEMMs remain native."""
    return _run(x,gain,inv,hidden,up,scale,gout,db,mult,eps,False)[0]


def check_rematerialized_logits(x,gain,inv,hidden,up,scale,gout,db,mult=2.,eps=1e-6):
    """Diagnostic specialization stores the otherwise-private shared logits."""
    return _run(x,gain,inv,hidden,up,scale,gout,db,mult,eps,True)


def _run(x,gain,inv,hidden,up,scale,gout,db,mult,eps,check_logits):
    b,t,d=x.shape;n=b*t
    if b!=128 or t not in (256,288) or d!=1536 or gain.shape!=(2,768) or up.shape!=(1536,24) or hidden.numel()!=n*24:
        raise ValueError('requires B128 T256/288 D1536 rank24')
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)):
        raise ValueError('carrier, gain, inverse RMS must remain FP32')
    if any(z.dtype!=torch.bfloat16 for z in (hidden,up,scale,gout,db)):
        raise ValueError('hidden, up, scale, gout, DB must retain native BF16 dtype')
    x,gain,inv,hidden,up,scale,gout,db=(z.contiguous() for z in (x,gain,inv,hidden,up,scale,gout,db))
    dn=torch.empty_like(x);dl=torch.empty_like(db)
    ds=x.new_empty((n//8,768));dh=torch.empty_like(ds)
    debug=torch.empty_like(db) if check_logits else db
    tensors=(x.view(n,1536),gain,inv.view(n,2),hidden.view(n,24),up,scale,
             gout.view(n,768),db.view(n,1536),dn.view(n,1536),dl.view(n,1536),ds,dh,debug.view(n,1536))
    views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key=(b,t,float(mult),float(eps),check_logits)
    if key not in _compiled:
        _compiled[key]=cute.compile(RematDirection(),*views,t,mult,eps,check_logits,stream)
    _compiled[key](*views,stream)
    out=(dn,dl,ds.view(b,t//8,768).sum(1).to(scale.dtype),dh.view(b,t//8,768).sum(1).to(scale.dtype))
    return out,(debug if check_logits else None)
