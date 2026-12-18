"""Private stride-only E8 standalone writer VJP candidate.

Only G and gate batch indexing differ from frozen partial v4; original R8, RN
arithmetic, BF16 boundaries and reduction ordering are retained. No dispatch.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_writer_backward_v4 import _native_bf16_sum


@triton.jit
def _row(H,V,Q,L,A,G,DH,DV,DL,row,c,
              D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,C:tl.constexpr,
              MUL:tl.constexpr,UPD:tl.constexpr,GS:tl.constexpr,QS:tl.constexpr):
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*QS+c,c<D,0).to(tl.float32)
    u=libdevice.mul_rn(value,gate).to(MUL).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    delta_sum=tl.full((),0.,tl.float32)
    for branch in tl.static_range(2):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
        g=tl.load(G+(row//T)*GS+((row%T)*2+branch)*D+c,c<D,0).to(tl.float32)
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
        delta_sum=libdevice.add_rn(delta_sum,tl.sum(libdevice.mul_rn(gi,part),0))
    du=du.to(MUL).to(tl.float32)
    tl.store(DV+row*D+c,libdevice.mul_rn(du,gate),c<D)
    return libdevice.mul_rn(du,value).to(MUL).to(tl.float32),delta_sum


@triton.jit
def _partial(H,V,Q,L,A,G,DH,DV,DL,DG,DA,T:tl.constexpr,N:tl.constexpr,
             R:tl.constexpr,MUL:tl.constexpr,UPD:tl.constexpr,C:tl.constexpr,GS:tl.constexpr,QS:tl.constexpr):
    group=tl.program_id(0);batch=tl.program_id(1);c=tl.arange(0,C)
    gate_sum=tl.full((C,),0.,tl.float32)
    for i in tl.range(0,R,loop_unroll_factor=1):
        row=batch*T+group*R+i
        dg,da=_row(H,V,Q,L,A,G,DH,DV,DL,row,c,768,T,N,C,MUL,UPD,GS,QS)
        gate_sum=libdevice.add_rn(gate_sum,dg)
        tl.store(DA+row,da)
    tl.store(DG+(batch*(T//R)+group)*768+c,gate_sum,c<768)


@torch.library.custom_op('lakonlab::e8_native_gated_writer_backward_strided_v41',mutates_args=())
def native_gated_writer_backward_strided(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,g:torch.Tensor,row_tile:int=8
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    if h.ndim!=3 or h.shape[-1]!=1536 or h.shape[1] not in (256,288):
        raise ValueError('requires h[B,256/288,1536]')
    if row_tile != 8: raise ValueError('fixed R8 only')
    b,t,_=h.shape
    if b != 128 or value.shape != (b,t,768) or gate.shape != (b,768) or logits.shape != (b,t,2) or delta.shape != (b,1) or g.shape != h.shape:
        raise ValueError('private B128 T256/288 shape contract')
    if not h.is_cuda or any(v.device != h.device for v in (value,gate,logits,delta,g)):
        raise ValueError('requires one CUDA device')
    if h.dtype != torch.float32 or g.dtype != torch.float32 or any(v.dtype != torch.bfloat16 for v in (value,gate,logits,delta)):
        raise ValueError('requires FP32 H/G and BF16 value/gate/logits/delta')
    if gate.stride(1) != 1 or gate.stride(0) not in (768,4608):
        raise ValueError('supports contiguous or six-chunk AdaLN gate row stride')
    if g.stride(1) != 1536 or g.stride(2) != 1 or g.stride(0) not in (t*1536,288*1536):
        raise ValueError('supports contiguous G or T256 view within T288 batch')
    h,value,logits,delta=(v.contiguous() for v in (h,value,logits,delta))
    b,t,d=value.shape;n=b*t
    dh,dv,dl=torch.empty_like(h),torch.empty_like(value),torch.empty_like(logits)
    partial_gate=h.new_empty((b,t//row_tile,d));partial_delta=h.new_empty((b,t))
    mul=torch.promote_types(value.dtype,gate.dtype);upd=torch.promote_types(mul,logits.dtype)
    types={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    _partial[(t//row_tile,b)](h,value,gate,logits,delta,g,dh,dv,dl,partial_gate,partial_delta,
                             t,n,row_tile,types[mul],types[upd],1024,g.stride(0),gate.stride(0),
                             num_warps=4,enable_fp_fusion=False)
    dg=partial_gate.sum(1).to(gate.dtype)
    da=partial_delta.sum(1,keepdim=True).to(delta.dtype)
    return dh,dv,dg,dl,da


@native_gated_writer_backward_strided.register_fake
def _fake(h,value,gate,logits,delta,g,row_tile=8):
    return tuple(v.new_empty(v.shape) for v in (h,value,gate,logits,delta))
