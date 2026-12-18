"""Fused native RMS VJP and exact-core gated E8 writer VJP experiment.

The RMS carrier adjoint stays in registers. State/value/logit gradients retain
native arithmetic; norm gain, AdaLN gate and delta use FP32 partial reductions
under the established numerical gates. Forward HH and ratio eliminate their repeated reductions. Not integrated.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_writer_backward_v4 import _native_bf16_sum


@triton.jit
def _row(H,V,Q,L,A,Y,W,I,P,DOWN,CARRIER,STATS,DH,DV,DL,row,c,ADD_CARRIER:tl.constexpr,
              D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,C:tl.constexpr,
              MUL:tl.constexpr,UPD:tl.constexpr):
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*D+c,c<D,0).to(tl.float32)
    u=libdevice.mul_rn(value,gate).to(MUL).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    delta_sum=tl.full((),0.,tl.float32)
    for branch in tl.static_range(2):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
        y=tl.load(Y+rb*D+c,c<D,0).to(tl.float32)
        gain=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
        inv=tl.load(I+rb).to(tl.float32)
        prefix=tl.load(P+rb*D+c,c<D,0).to(tl.float32)
        down=tl.load(DOWN+rb*D+c,c<D,0).to(tl.float32)
        gn=libdevice.add_rn(prefix,down)
        gain_product=libdevice.mul_rn(gn,libdevice.mul_rn(y,inv))
        if branch==0:norm_gain0=gain_product
        else:norm_gain1=gain_product
        gw=libdevice.mul_rn(gn,gain)
        norm_dot=_native_sum(libdevice.mul_rn(gw,y),D,N*2)
        direct=libdevice.mul_rn(gw,inv)
        inv3=libdevice.mul_rn(libdevice.mul_rn(inv,inv),inv)
        scale=libdevice.mul_rn(libdevice.mul_rn(libdevice.mul_rn(norm_dot,-.5),inv3),1./D)
        radial_grad=libdevice.mul_rn(scale,libdevice.mul_rn(y,2.))
        g=libdevice.add_rn(direct,radial_grad)
        if ADD_CARRIER:
            g=libdevice.add_rn(g,tl.load(CARRIER+rb*D+c,c<D,0).to(tl.float32))
        gi=g.to(UPD).to(tl.float32)
        l=tl.load(L+rb)
        s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
        alpha=libdevice.mul_rn(2.,s).to(l.dtype).to(tl.float32)
        v=libdevice.mul_rn(u,alpha).to(UPD).to(tl.float32)
        delta=tl.load(A+row//T).to(tl.float32)
        hh=tl.load(STATS+rb)
        denom=tl.maximum(hh,1.e-12)
        ratio=tl.load(STATS+N*2+rb)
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
        delta_sum=libdevice.add_rn(delta_sum,tl.sum(libdevice.mul_rn(gi,part),0))
    du=du.to(MUL).to(tl.float32)
    tl.store(DV+row*D+c,libdevice.mul_rn(du,gate),c<D)
    return libdevice.mul_rn(du,value).to(MUL).to(tl.float32),delta_sum,norm_gain0,norm_gain1


@triton.jit
def _partial(H,V,Q,L,A,Y,W,I,P,DOWN,CARRIER,STATS,DH,DV,DL,DG,DA,DW,
             T:tl.constexpr,N:tl.constexpr,R:tl.constexpr,MUL:tl.constexpr,
             UPD:tl.constexpr,C:tl.constexpr,ADD_CARRIER:tl.constexpr):
    group=tl.program_id(0);batch=tl.program_id(1);c=tl.arange(0,C)
    gate_sum=tl.full((C,),0.,tl.float32)
    gain0=tl.full((C,),0.,tl.float32);gain1=tl.full((C,),0.,tl.float32)
    for i in tl.range(0,R,loop_unroll_factor=1):
        row=batch*T+group*R+i
        dg,da,dw0,dw1=_row(H,V,Q,L,A,Y,W,I,P,DOWN,CARRIER,STATS,DH,DV,DL,row,c,
                           ADD_CARRIER,768,T,N,C,MUL,UPD)
        gate_sum=libdevice.add_rn(gate_sum,dg)
        gain0=libdevice.add_rn(gain0,dw0);gain1=libdevice.add_rn(gain1,dw1)
        tl.store(DA+row,da)
    off=(batch*(T//R)+group)*768
    tl.store(DG+off+c,gate_sum,c<768)
    tl.store(DW+off*2+c,gain0,c<768)
    tl.store(DW+off*2+768+c,gain1,c<768)


@torch.library.custom_op('lakonlab::e8_native_norm_writer_backward_cached_v5',mutates_args=())
def native_norm_writer_backward_cached(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,y:torch.Tensor,gain:torch.Tensor,
        inv:torch.Tensor,prefix:torch.Tensor,da:torch.Tensor,
        stats:torch.Tensor,carrier:torch.Tensor|None=None,row_tile:int=8,warps:int=4
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Use native forward HH and tangent ratio; all VJP arithmetic is retained."""
    if stats.dtype!=torch.float32 or stats.shape!=(2,h.numel()//768):
        raise ValueError("expected FP32 stats[2,B*T*2] from native cached forward")
    if h.ndim!=3 or h.shape[-1]!=1536 or h.shape[1] not in (256,288):
        raise ValueError('requires h[B,256/288,1536]')
    if row_tile not in (4,8):raise ValueError('bounded row tiles are 4 and 8')
    if warps not in (2,4,8):raise ValueError('bounded warp counts are 2,4,8')
    if any(v.dtype!=torch.float32 for v in (h,y,gain,inv,prefix)):
        raise ValueError('state, norm statistics and reader prefix must remain FP32')
    h,value,gate,logits,delta,y,gain,inv,prefix,da=(v.contiguous() for v in (h,value,gate,logits,delta,y,gain,inv,prefix,da))
    if carrier is not None:carrier=carrier.contiguous()
    b,t,d=value.shape;n=b*t
    dh,dv,dl=torch.empty_like(h),torch.empty_like(value),torch.empty_like(logits)
    partial_gate=h.new_empty((b,t//row_tile,d));partial_delta=h.new_empty((b,t))
    partial_gain=h.new_empty((b*(t//row_tile),2*d))
    mul=torch.promote_types(value.dtype,gate.dtype);upd=torch.promote_types(mul,logits.dtype)
    types={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    _partial[(t//row_tile,b)](h,value,gate,logits,delta,y,gain,inv,prefix,da,
                             carrier if carrier is not None else h,stats,
                             dh,dv,dl,partial_gate,partial_delta,partial_gain,
                             t,n,row_tile,types[mul],types[upd],1024,carrier is not None,
                             num_warps=warps,enable_fp_fusion=False)
    dg=partial_gate.sum(1).to(gate.dtype)
    dt=partial_delta.sum(1,keepdim=True).to(delta.dtype)
    dw=partial_gain.sum(0).reshape_as(gain)
    return dh,dv,dg,dl,dt,dw


@native_norm_writer_backward_cached.register_fake
def _fake(h,value,gate,logits,delta,y,gain,inv,prefix,da,stats,carrier=None,row_tile=8,warps=4):
    return tuple(v.new_empty(v.shape) for v in (h,value,gate,logits,delta,gain))
