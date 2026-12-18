"""Experimental native-order gated E8 writer VJP, isolated from production.

The complete backward is opaque. Native Torch reductions of the materialized
parameter-gradient products preserve the original BF16 reduction/cast boundary.
This first correctness candidate deliberately prioritizes exactness over memory.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _native_bf16_sum(v):
    # ATen's BF16 reduction vectorizes eight inputs per lane, versus four
    # for FP32. Casting a native FP32 sum afterward changes midpoint cases.
    k=tl.arange(0,256)
    p=tl.gather(v,k,0)
    p=p+tl.gather(v,k+256,0)
    p=p+tl.gather(v,k+512,0)
    p=tl.reshape(p,(32,8));j=tl.arange(0,8)
    total=tl.sum(tl.where(j[None,:]==0,p,0),1)
    for i in tl.static_range(1,8):
        total=total+tl.sum(tl.where(j[None,:]==i,p,0),1)
    return tl.sum(total,0)


@triton.jit
def _backward(H,V,Q,L,A,G,DH,DV,DQ,DL,DA,
              D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,C:tl.constexpr,
              MUL:tl.constexpr,UPD:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,C)
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*D+c,c<D,0).to(tl.float32)
    u=libdevice.mul_rn(value,gate).to(MUL).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    for branch in tl.static_range(2):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
        g=tl.load(G+rb*D+c,c<D,0).to(tl.float32)
        gi=g.to(UPD).to(tl.float32)
        l=tl.load(L+rb)
        s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
        alpha=libdevice.mul_rn(2.,s).to(l.dtype).to(tl.float32)
        v=libdevice.mul_rn(u,alpha).to(UPD).to(tl.float32)
        delta=tl.load(A+row//T).to(tl.float32)
        hh=_native_sum(libdevice.mul_rn(h,h),D,N*2)
        denom=tl.maximum(hh,1.e-12)
        dot=_native_sum(libdevice.mul_rn(h,v),D,N*2)
        ratio=tl.div_rn(dot,denom)
        radial=libdevice.mul_rn(h,ratio)
        part=libdevice.sub_rn(v,radial)
        gpart=libdevice.mul_rn(gi,delta)
        gradial=-gpart
        gratio=_native_sum(libdevice.mul_rn(gradial,h),D,N*2)
        gdot=tl.div_rn(gratio,denom)
        gdenom=libdevice.mul_rn(-gratio,tl.div_rn(ratio,denom))
        gh_square=libdevice.mul_rn(tl.where(hh>=1.e-12,gdenom,0.),libdevice.mul_rn(2.,h))
        gh_radial=libdevice.mul_rn(gradial,ratio)
        gh_dot=libdevice.mul_rn(gdot,v)
        gh=libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(g,gh_radial),gh_square),gh_dot)
        gv=libdevice.add_rn(libdevice.add_rn(gi,gpart),libdevice.mul_rn(gdot,h)).to(UPD).to(tl.float32)
        du_branch=libdevice.mul_rn(alpha,gv).to(MUL).to(tl.float32)
        du=libdevice.add_rn(du,du_branch)
        alpha_product=libdevice.mul_rn(gv,u).to(UPD).to(tl.float32)
        if UPD==tl.bfloat16:
            gl=_native_bf16_sum(alpha_product).to(l.dtype).to(tl.float32)
        else:
            gl=_native_sum(alpha_product,D,N*2).to(l.dtype).to(tl.float32)
        gl=libdevice.mul_rn(2.,gl).to(l.dtype).to(tl.float32)
        om=libdevice.sub_rn(1.,s).to(l.dtype).to(tl.float32)
        gl=libdevice.mul_rn(gl,om).to(l.dtype).to(tl.float32)
        gl=libdevice.mul_rn(gl,s)
        tl.store(DH+rb*D+c,gh,c<D)
        tl.store(DL+rb,gl)
        tl.store(DA+rb*D+c,libdevice.mul_rn(gi,part),c<D)
    du=du.to(MUL).to(tl.float32)
    tl.store(DV+row*D+c,libdevice.mul_rn(du,gate),c<D)
    tl.store(DQ+row*D+c,libdevice.mul_rn(du,value),c<D)


@torch.library.custom_op('lakonlab::e8_native_gated_writer_backward_v4',mutates_args=())
def native_gated_writer_backward(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,g:torch.Tensor,row_tile:int=8
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Return gradients of h/value/gate/logits/delta; D768 FP32 carrier only."""
    if h.ndim!=3 or h.shape[-1]!=1536 or value.shape!=(*h.shape[:-1],768):
        raise ValueError('requires h[B,T,1536], value[B,T,768]')
    if h.dtype!=torch.float32 or not h.is_cuda:
        raise ValueError('requires CUDA FP32 carrier')
    h,value,gate,logits,delta,g=(x.contiguous() for x in (h,value,gate,logits,delta,g))
    d=value.shape[-1];n=value.numel()//d
    dh,dv,dl=torch.empty_like(h),torch.empty_like(value),torch.empty_like(logits)
    mul=torch.promote_types(value.dtype,gate.dtype);upd=torch.promote_types(mul,logits.dtype)
    gate_product=torch.empty_like(value,dtype=mul)
    delta_product=torch.empty_like(h)
    types={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    _backward[(n,)](h,value,gate,logits,delta,g,dh,dv,gate_product,dl,delta_product,
                    d,value.shape[-2],n,1024,types[mul],types[upd],
                    num_warps=4,enable_fp_fusion=False)
    dg=gate_product.sum(1).to(gate.dtype)
    da=delta_product.flatten(1).sum(1,keepdim=True).to(delta.dtype)
    return dh,dv,dg,dl,da


@native_gated_writer_backward.register_fake
def _fake(h,value,gate,logits,delta,g,row_tile=8):
    return tuple(x.new_empty(x.shape) for x in (h,value,gate,logits,delta))
