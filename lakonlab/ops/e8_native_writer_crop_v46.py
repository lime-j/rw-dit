"""Private exact native E8 last-writer + existing context-crop boundary.

The unchanged final reader consumes the compact FP32 output. Backward preserves
all 288 writer rows, their R8 partial groups, and native rounding/reductions.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum
from .e8_native_writer_backward_v4 import _native_bf16_sum


@triton.jit
def _forward_crop(H,U,G,L,A,W,Y,Z,I,D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,
             EPS:tl.constexpr,C:tl.constexpr,MUL:tl.constexpr,UPD:tl.constexpr,
             GATED:tl.constexpr,NORM:tl.constexpr,CROP:tl.constexpr,OUT_T:tl.constexpr):
    rb=tl.program_id(0);orow=rb//2;branch=rb%2;c=tl.arange(0,C)
    row=(orow//OUT_T)*T+orow%OUT_T+CROP
    src_rb=row*2+branch
    h=tl.load(H+src_rb*D+c,c<D,0).to(tl.float32)
    u=tl.load(U+row*D+c,c<D,0).to(tl.float32)
    if GATED:
        gate=tl.load(G+(row//T)*D+c,c<D,0).to(tl.float32)
        u=libdevice.mul_rn(u,gate).to(MUL).to(tl.float32)
    l=tl.load(L+src_rb)
    s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
    alpha=libdevice.mul_rn(2.,s).to(l.dtype).to(tl.float32)
    v=libdevice.mul_rn(u,alpha).to(UPD).to(tl.float32)
    delta=tl.load(A+row//T).to(tl.float32)
    denom=tl.maximum(_native_sum(libdevice.mul_rn(h,h),D,N*2),1.e-12)
    dot=_native_sum(libdevice.mul_rn(h,v),D,N*2)
    radial=libdevice.mul_rn(h,tl.div_rn(dot,denom))
    part=libdevice.sub_rn(v,radial)
    update=libdevice.add_rn(v,libdevice.mul_rn(delta,part)).to(UPD).to(tl.float32)
    y=libdevice.add_rn(h,update)
    tl.store(Y+rb*D+c,y,c<D)
    if NORM:
        mean=libdevice.mul_rn(_native_sum(libdevice.mul_rn(y,y),D,N*2),1./D)
        inv=tl.rsqrt(libdevice.add_rn(mean,EPS))
        gain=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
        nc=libdevice.mul_rn(libdevice.mul_rn(y,inv),gain)
        tl.store(Z+rb*D+c,nc,c<D)
        tl.store(I+rb,inv)


@triton.jit
def _row_crop(H,V,Q,L,A,G,DH,DV,DL,row,c,
              D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,C:tl.constexpr,
              MUL:tl.constexpr,UPD:tl.constexpr,CROP:tl.constexpr,OUT_T:tl.constexpr):
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*D+c,c<D,0).to(tl.float32)
    u=libdevice.mul_rn(value,gate).to(MUL).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    delta_sum=tl.full((),0.,tl.float32)
    for branch in tl.static_range(2):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
        compact_rb=((row//T)*OUT_T+row%T-CROP)*2+branch
        g=tl.load(G+compact_rb*D+c,(c<D)&(row%T>=CROP),0).to(tl.float32)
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
def _partial_crop(H,V,Q,L,A,G,DH,DV,DL,DG,DA,T:tl.constexpr,N:tl.constexpr,
             R:tl.constexpr,MUL:tl.constexpr,UPD:tl.constexpr,C:tl.constexpr,CROP:tl.constexpr,OUT_T:tl.constexpr):
    group=tl.program_id(0);batch=tl.program_id(1);c=tl.arange(0,C)
    gate_sum=tl.full((C,),0.,tl.float32)
    for i in tl.range(0,R,loop_unroll_factor=1):
        row=batch*T+group*R+i
        dg,da=_row_crop(H,V,Q,L,A,G,DH,DV,DL,row,c,768,T,N,C,MUL,UPD,CROP,OUT_T)
        gate_sum=libdevice.add_rn(gate_sum,dg)
        tl.store(DA+row,da)
    tl.store(DG+(batch*(T//R)+group)*768+c,gate_sum,c<768)



def _validate(h,value,gate,logits,delta,crop,row_tile):
    if h.shape != (128,288,1536) or value.shape != (128,288,768) or gate.shape != (128,768) or logits.shape != (128,288,2) or delta.shape != (128,1):
        raise ValueError('private B128/T288/D1536 writer shape contract')
    if crop != 32 or row_tile != 8:
        raise ValueError('private crop32/R8 contract')
    if not h.is_cuda or any(v.device != h.device for v in (value,gate,logits,delta)):
        raise ValueError('one CUDA device required')
    if h.dtype != torch.float32 or any(v.dtype != torch.bfloat16 for v in (value,gate,logits,delta)):
        raise ValueError('FP32 H and BF16 value/gate/logits/delta required')


@torch.library.custom_op('lakonlab::e8_native_gated_write_crop_v46',mutates_args=())
def native_gated_write_crop(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,crop:int=32,row_tile:int=8)->torch.Tensor:
    _validate(h,value,gate,logits,delta,crop,row_tile)
    with torch.cuda.device(h.device):
        h,value,gate,logits,delta=(v.contiguous() for v in (h,value,gate,logits,delta))
        b,t,_=h.shape;out_t=t-crop
        y=h.new_empty((b,out_t,1536))
        _forward_crop[(b*out_t*2,)](h,value,gate,logits,delta,h,y,y,y,
            768,t,b*t,0.,1024,tl.bfloat16,tl.bfloat16,True,False,crop,out_t,
            num_warps=4,enable_fp_fusion=False)
        return y


@native_gated_write_crop.register_fake
def _forward_fake(h,value,gate,logits,delta,crop=32,row_tile=8):
    return h.new_empty((h.shape[0],h.shape[1]-crop,h.shape[2]))


@torch.library.custom_op('lakonlab::e8_native_gated_write_crop_backward_v46',mutates_args=())
def native_gated_write_crop_backward(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,g:torch.Tensor,crop:int=32,row_tile:int=8
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    _validate(h,value,gate,logits,delta,crop,row_tile)
    if g.shape != (128,256,1536) or g.dtype != torch.float32 or g.device != h.device:
        raise ValueError('requires compact CUDA FP32 G[B128,T256,D1536]')
    with torch.cuda.device(h.device):
        h,value,gate,logits,delta,g=(v.contiguous() for v in (h,value,gate,logits,delta,g))
        b,t,d=value.shape
        dh,dv,dl=torch.empty_like(h),torch.empty_like(value),torch.empty_like(logits)
        partial_gate=h.new_empty((b,t//row_tile,d));partial_delta=h.new_empty((b,t))
        _partial_crop[(t//row_tile,b)](h,value,gate,logits,delta,g,dh,dv,dl,partial_gate,partial_delta,
            t,b*t,row_tile,tl.bfloat16,tl.bfloat16,1024,crop,t-crop,
            num_warps=4,enable_fp_fusion=False)
        dg=partial_gate.sum(1).to(gate.dtype)
        da=partial_delta.sum(1,keepdim=True).to(delta.dtype)
        return dh,dv,dg,dl,da


@native_gated_write_crop_backward.register_fake
def _backward_fake(h,value,gate,logits,delta,g,crop=32,row_tile=8):
    return tuple(v.new_empty(v.shape) for v in (h,value,gate,logits,delta))


def _setup(ctx,inputs,output):
    h,value,gate,logits,delta,ctx.crop,ctx.row_tile=inputs
    ctx.save_for_backward(h,value,gate,logits,delta)
    ctx.set_materialize_grads(False)


def _vjp(ctx,g):
    if g is None:return (None,)*7
    return (*native_gated_write_crop_backward(*ctx.saved_tensors,g,ctx.crop,ctx.row_tile),None,None)


native_gated_write_crop.register_autograd(_vjp,setup_context=_setup)
