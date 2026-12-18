"""D768 exact native RMS VJP without materialized gain-gradient products.

The cross-row reduction reproduces CUDA ATen Reduce.cuh: four independent
thread accumulators, four reduction warps, the device-dependent CTA split,
then ordered four-way accumulation of CTA partials. Only small CTA partials
are stored. FP32 GN must already follow the original autograd graph order.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_norm_backward_v4 import native_norm_backward


@torch.compiler.assume_constant_result
def native_reduce_config(rows,device=0):
    """ATen contiguous FP32 sum([rows,1536], dim=0), CUDA vt0=4."""
    prop=torch.cuda.get_device_properties(device)
    # output vector size=4, block=(32,4), 12 output CTAs for width1536.
    target=prop.multi_processor_count*(prop.max_threads_per_multi_processor//128)
    values=triton.cdiv(rows,4)
    ctas=max(min(triton.cdiv(target,12),triton.cdiv(values,16)),triton.cdiv(values,256))
    return {'ctas':ctas,'step':4*ctas,'sm_count':prop.multi_processor_count,
            'max_threads_per_sm':prop.max_threads_per_multi_processor,
            'block_x':32,'block_y':4,'output_vec_size':4}


@triton.jit
def _dx(X,W,I,G,A,CARRIER,DX,N:tl.constexpr,D:tl.constexpr,
        ADD_DOWN:tl.constexpr,ADD_CARRIER:tl.constexpr,C:tl.constexpr):
    rb=tl.program_id(0);branch=rb%2;c=tl.arange(0,C)
    x=tl.load(X+rb*D+c,c<D,0).to(tl.float32)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    g=tl.load(G+rb*D+c,c<D,0).to(tl.float32)
    if ADD_DOWN:
        a=tl.load(A+rb*D+c,c<D,0).to(tl.float32)
        g=libdevice.add_rn(g,a)
    inv=tl.load(I+rb).to(tl.float32)
    gw=libdevice.mul_rn(g,w)
    dot=_native_sum(libdevice.mul_rn(gw,x),D,N)
    direct=libdevice.mul_rn(gw,inv)
    inv3=libdevice.mul_rn(libdevice.mul_rn(inv,inv),inv)
    scale=libdevice.mul_rn(libdevice.mul_rn(libdevice.mul_rn(dot,-.5),inv3),1./D)
    radial=libdevice.mul_rn(scale,libdevice.mul_rn(x,2.))
    dx=libdevice.add_rn(direct,radial)
    if ADD_CARRIER:
        carrier=tl.load(CARRIER+rb*D+c,c<D,0).to(tl.float32)
        dx=libdevice.add_rn(dx,carrier)
    tl.store(DX+rb*D+c,dx,c<D)


@triton.jit
def _gain_product(X,I,G,A,r,c,N:tl.constexpr,ADD_DOWN:tl.constexpr):
    off=r[:,None]*1536+c[None,:]
    mask=(r[:,None]<N)&(c[None,:]<1536)
    x=tl.load(X+off,mask,0).to(tl.float32)
    g=tl.load(G+off,mask,0).to(tl.float32)
    if ADD_DOWN:
        a=tl.load(A+off,mask,0).to(tl.float32)
        g=libdevice.add_rn(g,a)
    inv=tl.load(I+r[:,None]*2+c[None,:]//768,mask,0).to(tl.float32)
    return libdevice.mul_rn(g,libdevice.mul_rn(x,inv))


@triton.jit
def _gain_partials(X,I,G,A,P,N:tl.constexpr,CTAS:tl.constexpr,
                   ADD_DOWN:tl.constexpr,C:tl.constexpr):
    block=tl.program_id(0);split=tl.program_id(1)
    c=block*C+tl.arange(0,C)
    row=split*4+tl.arange(0,4)
    step:tl.constexpr=4*CTAS
    p0=tl.full((4,C),0.,tl.float32);p1=tl.full((4,C),0.,tl.float32)
    p2=tl.full((4,C),0.,tl.float32);p3=tl.full((4,C),0.,tl.float32)
    for i in tl.range(0,triton.cdiv(N,step*4),loop_unroll_factor=1):
        base=row+i*(step*4)
        v0=_gain_product(X,I,G,A,base,c,N,ADD_DOWN)
        v1=_gain_product(X,I,G,A,base+step,c,N,ADD_DOWN)
        v2=_gain_product(X,I,G,A,base+2*step,c,N,ADD_DOWN)
        v3=_gain_product(X,I,G,A,base+3*step,c,N,ADD_DOWN)
        p0=libdevice.add_rn(p0,v0);p1=libdevice.add_rn(p1,v1)
        p2=libdevice.add_rn(p2,v2);p3=libdevice.add_rn(p3,v3)
    p=libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(p0,p1),p2),p3)
    total=tl.sum(p,0)
    tl.store(P+split*1536+c,total,c<1536)


@triton.jit
def _gain_finish(P,DW,CTAS:tl.constexpr,C:tl.constexpr):
    c=tl.program_id(0)*C+tl.arange(0,C)
    row=tl.arange(0,4)
    val=tl.full((4,C),0.,tl.float32)
    for i in tl.range(0,triton.cdiv(CTAS,4),loop_unroll_factor=1):
        r=row+4*i
        p=tl.load(P+r[:,None]*1536+c[None,:],(r[:,None]<CTAS)&(c[None,:]<1536),0)
        val=libdevice.add_rn(val,p)
    total=tl.sum(val,0)
    tl.store(DW+c,total,c<1536)


@torch.library.triton_op('lakonlab::e8_native_norm_backward_fast_v4',mutates_args={})
def native_norm_backward_fast(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                              gn:torch.Tensor,carrier:torch.Tensor|None=None,
                              da:torch.Tensor|None=None,columns:int=128
                              )->tuple[torch.Tensor,torch.Tensor]:
    """Exact DX/Dgain; GN may be precombined when separately rounded DA is given."""
    if not x.is_cuda or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires CUDA carrier [...,1536], gain[2,768]')
    if any(v.dtype!=torch.float32 for v in (x,gain,inv,gn)):
        raise ValueError('carrier, gain, inverse RMS and GN must remain FP32')
    if gn.shape!=x.shape or inv.numel()!=x.numel()//768:
        raise ValueError('GN/inverse RMS shape mismatch')
    if carrier is not None and (carrier.shape!=x.shape or carrier.dtype!=torch.float32):
        raise ValueError('optional carrier adjoint must match FP32 x')
    if da is not None and (da.shape!=x.shape or da.dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('separately rounded DA must match x shape')
    if columns not in (128,256):raise ValueError('only bounded layouts 128/256 are supported')
    rows=x.numel()//1536
    if rows not in (32768,36864):
        return native_norm_backward(x,gain,inv,gn if da is None else gn+da.float(),carrier)
    x,gain,inv,gn=(v.contiguous() for v in (x,gain,inv,gn))
    if carrier is not None:carrier=carrier.contiguous()
    if da is not None:da=da.contiguous()
    config=native_reduce_config(rows,x.device.index)
    ctas=config['ctas']
    dx=torch.empty_like(x);dw=torch.empty_like(gain)
    partial=x.new_empty((ctas,1536))
    torch.library.wrap_triton(_dx)[(rows*2,)](
        x,gain,inv,gn,da if da is not None else x,
        carrier if carrier is not None else x,dx,rows*2,768,
        da is not None,carrier is not None,1024,num_warps=4,enable_fp_fusion=False)
    torch.library.wrap_triton(_gain_partials)[(triton.cdiv(1536,columns),ctas)](
        x,inv,gn,da if da is not None else x,partial,rows,ctas,
        da is not None,columns,num_warps=4,enable_fp_fusion=False)
    torch.library.wrap_triton(_gain_finish)[(12,)](
        partial,dw,ctas,128,num_warps=4,enable_fp_fusion=False)
    return dx,dw
