"""Fixed M8/eight-warp CuTe DA GEMM + native norm/writer VJP experiment.

DA retains its native BF16 MMA rounding in 24 KiB shared storage. A second
24 KiB scratch buffer is reused for norm-gain products, native BF16 writer
logit reduction and gate products. No shared model/backend imports this file.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul,_add
from .e8_native_reader_cute_backward_v5 import _div,_native_warp_sum


@cute.jit
def _project_da(gp,wd,saved,mma,tid,block):
    thread_mma=mma.get_slice(tid)
    av=cute.make_tensor(gp.iterator,cute.make_layout((16,32),stride=(32,1)))
    bv=cute.make_tensor(wd.iterator,cute.make_layout((256,32),stride=(32,1)))
    cv=cute.make_tensor(gp.iterator,cute.make_layout((16,256),stride=(256,1)))
    ra=mma.make_fragment_A(thread_mma.partition_A(av))
    rb=mma.make_fragment_B(thread_mma.partition_B(bv))
    rc=mma.make_fragment_C(thread_mma.partition_C(cv))
    ca=thread_mma.partition_A(cute.make_identity_tensor((16,32)))
    cb=thread_mma.partition_B(cute.make_identity_tensor((256,32)))
    cc=thread_mma.partition_C(cute.make_identity_tensor((16,256)))
    for j in cutlass.range_constexpr(cute.size(ra)):
        r,k=ca[j];ra[j]=cutlass.BFloat16(0.)
        if r<8 and k<24:ra[j]=gp[block*8+r,k]
    for tile in range(6):
        for j in cutlass.range_constexpr(cute.size(rb)):
            c,k=cb[j];rb[j]=cutlass.BFloat16(0.)
            if k<24:rb[j]=wd[k,tile*256+c]
        rc.fill(0.)
        cute.gemm(mma,rc,ra,rb,rc)
        for j in cutlass.range_constexpr(cute.size(rc)):
            r,c=cc[j]
            if r<8:saved[r,tile*256+c]=cutlass.BFloat16(rc[j])


@cute.jit
def _sum_scratch_bf16(scratch,warp,lane):
    p=cute.make_rmem_tensor((8,),cutlass.Float32)
    for j in cutlass.range_constexpr(24):
        c=lane*8+j%8+(j//8)*256
        if cutlass.const_expr(j<8):p[j]=scratch[warp,c]
        else:p[j%8]=_add(p[j%8],scratch[warp,c])
    result=p[0]
    for j in cutlass.range_constexpr(1,8):result=_add(result,p[j])
    for offset in cutlass.range_constexpr(5):
        result=_add(result,cute.arch.shuffle_sync(result,(lane+(16>>offset))%32))
    return cute.arch.shuffle_sync(result,0)


class ProjectionOnly:
    @cute.jit
    def __call__(self,gp:cute.Tensor,wd:cute.Tensor,da:cute.Tensor,stream:cuda.CUstream):
        mma=cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(
            cutlass.BFloat16,cutlass.Float32,(16,8,16)),cute.make_layout((1,8,1)))
        self.kernel(gp,wd,da,mma).launch(grid=(gp.shape[0]//8,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,gp:cute.Tensor,wd:cute.Tensor,da:cute.Tensor,mma:cute.TiledMma):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx()
        smem=cutlass.utils.SmemAllocator()
        saved=smem.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((8,1536),stride=(1536,1))),16)
        _project_da(gp,wd,saved,mma,tid,block)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(48):
            off=tid+j*256
            da[block*8+off//1536,off%1536]=saved[off//1536,off%1536]


class ProjectionNormWriter:
    @cute.jit
    def __call__(self,h:cute.Tensor,value:cute.Tensor,gate:cute.Tensor,
                 logits:cute.Tensor,delta:cute.Tensor,y:cute.Tensor,gain:cute.Tensor,
                 inv:cute.Tensor,prefix:cute.Tensor,gp:cute.Tensor,wd:cute.Tensor,
                 carrier:cute.Tensor,stats:cute.Tensor,dh:cute.Tensor,dv:cute.Tensor,dl:cute.Tensor,
                 dg:cute.Tensor,dt:cute.Tensor,dw:cute.Tensor,
                 tokens:cutlass.Constexpr,with_carrier:cutlass.Constexpr,
                 use_stats:cutlass.Constexpr,stream:cuda.CUstream):
        mma=cute.make_tiled_mma(cute.nvgpu.warp.MmaF16BF16Op(
            cutlass.BFloat16,cutlass.Float32,(16,8,16)),cute.make_layout((1,8,1)))
        self.kernel(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,carrier,stats,
                    dh,dv,dl,dg,dt,dw,mma,tokens,with_carrier,use_stats).launch(
            grid=(h.shape[0]//8,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,h:cute.Tensor,value:cute.Tensor,gate:cute.Tensor,
               logits:cute.Tensor,delta:cute.Tensor,y:cute.Tensor,gain:cute.Tensor,
               inv:cute.Tensor,prefix:cute.Tensor,gp:cute.Tensor,wd:cute.Tensor,
               carrier:cute.Tensor,stats:cute.Tensor,dh:cute.Tensor,dv:cute.Tensor,dl:cute.Tensor,
               dg:cute.Tensor,dt:cute.Tensor,dw:cute.Tensor,mma:cute.TiledMma,
               tokens:cutlass.Constexpr,with_carrier:cutlass.Constexpr,use_stats:cutlass.Constexpr):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx()
        lane,warp=tid%32,tid//32;row=block*8+warp
        smem=cutlass.utils.SmemAllocator()
        saved=smem.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((8,1536),stride=(1536,1))),16)
        scratch=smem.allocate_tensor(cutlass.Float32,
            cute.make_layout((8,768),stride=(768,1)),16)
        _project_da(gp,wd,saved,mma,tid,block)
        cute.arch.sync_threads()
        u=cute.make_rmem_tensor((24,),cutlass.Float32)
        du=cute.make_rmem_tensor((24,),cutlass.Float32)
        yv=cute.make_rmem_tensor((24,),cutlass.Float32)
        gwv=cute.make_rmem_tensor((24,),cutlass.Float32)
        gv=cute.make_rmem_tensor((24,),cutlass.Float32)
        hv=cute.make_rmem_tensor((24,),cutlass.Float32)
        pn=cute.make_rmem_tensor((4,),cutlass.Float32)
        ph=cute.make_rmem_tensor((4,),cutlass.Float32)
        pv=cute.make_rmem_tensor((4,),cutlass.Float32)
        pr=cute.make_rmem_tensor((4,),cutlass.Float32)
        pd=cute.make_rmem_tensor((4,),cutlass.Float32)
        for j in cutlass.range_constexpr(24):
            c=lane*4+j%4+(j//4)*128
            u[j]=cutlass.Float32(cutlass.BFloat16(_mul(cutlass.Float32(value[row,c]),cutlass.Float32(gate[row//tokens,c]))))
            du[j]=cutlass.Float32(0.)
        delta_sum=cutlass.Float32(0.)
        coefficient=cutlass.Float32(delta[row//tokens,0])
        for branch in cutlass.range_constexpr(2):
            inverse=inv[row,branch]
            for j in cutlass.range_constexpr(24):
                c=lane*4+j%4+(j//4)*128
                yy=y[row,branch*768+c]
                gn=_add(prefix[row,branch*768+c],cutlass.Float32(saved[warp,branch*768+c]))
                yv[j],gwv[j]=yy,_mul(gn,gain[branch,c])
                scratch[warp,c]=_mul(gn,_mul(yy,inverse))
                product=_mul(gwv[j],yy)
                if cutlass.const_expr(j<4):pn[j]=product
                else:pn[j%4]=_add(pn[j%4],product)
            dot=_native_warp_sum(pn,lane)
            inv3=_mul(_mul(inverse,inverse),inverse)
            normscale=_mul(_mul(_mul(dot,-.5),inv3),1./768)
            for j in cutlass.range_constexpr(24):
                c=lane*4+j%4+(j//4)*128
                g=_add(_mul(gwv[j],inverse),_mul(normscale,_mul(yv[j],2.)))
                if cutlass.const_expr(with_carrier):g=_add(g,carrier[row,branch*768+c])
                gv[j]=g
            cute.arch.sync_threads()
            # Same eight-row left-associated FP32 partial as the frozen R8 path.
            for j in cutlass.range_constexpr(3):
                c=tid+j*256;total=scratch[0,c]
                for r in cutlass.range_constexpr(1,8):total=_add(total,scratch[r,c])
                dw[block,branch*768+c]=total
            cute.arch.sync_threads()
            l=cutlass.Float32(logits[row,branch])
            sigmoid=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l)))))
            alpha=cutlass.Float32(cutlass.BFloat16(_mul(2.,sigmoid)))
            for j in cutlass.range_constexpr(24):
                c=lane*4+j%4+(j//4)*128
                hh=h[row,branch*768+c];hv[j]=hh
                v=cutlass.Float32(cutlass.BFloat16(_mul(u[j],alpha)))
                gi=cutlass.Float32(cutlass.BFloat16(gv[j]))
                gpart=_mul(gi,coefficient)
                p2=_mul(-gpart,hh)
                if cutlass.const_expr(j<4):pr[j]=p2
                else:pr[j%4]=_add(pr[j%4],p2)
                if cutlass.const_expr(not use_stats):
                    p0,p1=_mul(hh,hh),_mul(hh,v)
                    if cutlass.const_expr(j<4):ph[j],pv[j]=p0,p1
                    else:
                        ph[j%4]=_add(ph[j%4],p0);pv[j%4]=_add(pv[j%4],p1)
            if cutlass.const_expr(use_stats):
                hh=stats[0,row*2+branch];denom=cute.arch.fmax(hh,1.e-12)
                ratio=stats[1,row*2+branch]
            else:
                hh=_native_warp_sum(ph,lane);denom=cute.arch.fmax(hh,1.e-12)
                ratio=_div(_native_warp_sum(pv,lane),denom)
            gratio=_native_warp_sum(pr,lane)
            gdot=_div(gratio,denom)
            gdenom=_mul(-gratio,_div(ratio,denom))
            if hh<1.e-12:gdenom=cutlass.Float32(0.)
            for j in cutlass.range_constexpr(24):
                c=lane*4+j%4+(j//4)*128
                v=cutlass.Float32(cutlass.BFloat16(_mul(u[j],alpha)))
                gi=cutlass.Float32(cutlass.BFloat16(gv[j]));gpart=_mul(gi,coefficient)
                gh_square=_mul(gdenom,_mul(2.,hv[j]))
                gh_radial=_mul(-gpart,ratio);gh_dot=_mul(gdot,v)
                dh[row,branch*768+c]=_add(_add(_add(gv[j],gh_radial),gh_square),gh_dot)
                grad_v=cutlass.Float32(cutlass.BFloat16(_add(_add(gi,gpart),_mul(gdot,hv[j]))))
                du[j]=_add(du[j],cutlass.Float32(cutlass.BFloat16(_mul(alpha,grad_v))))
                scratch[warp,c]=cutlass.Float32(cutlass.BFloat16(_mul(grad_v,u[j])))
                product=_mul(gi,_add(v,-_mul(hv[j],ratio)))
                if cutlass.const_expr(j<4):pd[j]=product
                else:pd[j%4]=_add(pd[j%4],product)
            cute.arch.sync_warp()
            gl=cutlass.Float32(cutlass.BFloat16(_sum_scratch_bf16(scratch,warp,lane)))
            gl=cutlass.Float32(cutlass.BFloat16(_mul(2.,gl)))
            om=cutlass.Float32(cutlass.BFloat16(_add(1.,-sigmoid)))
            gl=cutlass.Float32(cutlass.BFloat16(_mul(gl,om)))
            if lane==0:dl[row,branch]=cutlass.BFloat16(_mul(gl,sigmoid))
            delta_sum=_add(delta_sum,_native_warp_sum(pd,lane))
        if lane==0:dt[row//tokens,row%tokens]=delta_sum
        for j in cutlass.range_constexpr(24):
            c=lane*4+j%4+(j//4)*128
            grad_u=cutlass.Float32(cutlass.BFloat16(du[j]))
            dv[row,c]=cutlass.BFloat16(_mul(grad_u,cutlass.Float32(gate[row//tokens,c])))
            scratch[warp,c]=cutlass.Float32(cutlass.BFloat16(_mul(grad_u,cutlass.Float32(value[row,c]))))
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(3):
            c=tid+j*256;total=scratch[0,c]
            for r in cutlass.range_constexpr(1,8):total=_add(total,scratch[r,c])
            dg[block,c]=total


_compiled={}
_projection_compiled={}


def projection_da_cute(gp,wd):
    """Isolated DA bitwise oracle; the fused path does not allocate this output."""
    n=gp.numel()//24
    if n not in (32768,36864) or wd.shape!=(24,1536) or gp.dtype!=torch.bfloat16 or wd.dtype!=torch.bfloat16:
        raise ValueError('only actual B128 T256/288 BF16 rank24 shapes are supported')
    gp,wd=gp.contiguous(),wd.contiguous();da=gp.new_empty((n,1536))
    views=[from_dlpack(z.detach(),assumed_align=16) for z in (gp.view(n,24),wd,da)]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    if n not in _projection_compiled:_projection_compiled[n]=cute.compile(ProjectionOnly(),*views,stream)
    _projection_compiled[n](*views,stream)
    return da


def native_projection_norm_writer_cute(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,carrier=None):
    """Return DH,Dvalue,Dgate,Dlogits,Ddelta,Dgain; fixed BF16 rank24 prototype."""
    return _run(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,carrier,None)


def native_projection_norm_writer_cute_cached(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,stats,carrier=None):
    """Same fixed layout, reusing native forward unclamped HH and tangent ratio."""
    if stats.dtype!=torch.float32 or stats.shape!=(2,h.numel()//768):
        raise ValueError('expected FP32 writer stats[2,B*T*2]')
    return _run(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,carrier,stats.contiguous())


def _run(h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd,carrier,stats):
    b,t,kd=h.shape;n=b*t
    if b!=128 or t not in (256,288) or kd!=1536 or wd.shape!=(24,1536) or gp.numel()!=n*24:
        raise ValueError('requires B128 T256/288, D768, rank24')
    if any(z.dtype!=torch.float32 for z in (h,y,gain,inv,prefix)):
        raise ValueError('carrier, statistics and normalized-prefix gradient must be FP32')
    if any(z.dtype!=torch.bfloat16 for z in (value,gate,logits,delta,gp,wd)):
        raise ValueError('native cast/projected operands must be BF16')
    if carrier is not None and carrier.dtype!=torch.float32:raise ValueError('carrier gradient must be FP32')
    h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd=(z.contiguous() for z in (h,value,gate,logits,delta,y,gain,inv,prefix,gp,wd))
    if carrier is not None:carrier=carrier.contiguous()
    dh=torch.empty_like(h);dv=torch.empty_like(value);dl=torch.empty_like(logits)
    dg=h.new_empty((n//8,768));dt=h.new_empty((b,t));dw=h.new_empty((n//8,1536))
    tensors=(h.view(n,1536),value.view(n,768),gate,logits.view(n,2),delta,y.view(n,1536),gain,
             inv.view(n,2),prefix.view(n,1536),gp.view(n,24),wd,(h if carrier is None else carrier).view(n,1536),
             inv.view(n,2) if stats is None else stats,
             dh.view(n,1536),dv.view(n,768),dl.view(n,2),dg,dt,dw)
    views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream);key=(b,t,carrier is not None,stats is not None)
    if key not in _compiled:_compiled[key]=cute.compile(ProjectionNormWriter(),*views,t,carrier is not None,stats is not None,stream)
    _compiled[key](*views,stream)
    return dh,dv,dg.view(b,t//8,768).sum(1).to(gate.dtype),dl,dt.sum(1,keepdim=True).to(delta.dtype),dw.sum(0).reshape_as(gain)
