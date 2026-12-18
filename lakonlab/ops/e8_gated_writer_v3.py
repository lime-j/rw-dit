"""Opt-in AdaLN gate + E8 tangent writer, preserving native cast boundaries.

The shared attention/MLP output is an input; only the residual mechanism and
its existing elementwise AdaLN gate are fused. First-order autograd only.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _forward(H,V,Q,L,A,Y,D:tl.constexpr,T:tl.constexpr,C:tl.constexpr,
             MUL:tl.constexpr,UPD:tl.constexpr):
    rb=tl.program_id(0);row=rb//2;c=tl.arange(0,C)
    h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*D+c,c<D,0).to(tl.float32)
    # This round is the original, separately materialized AdaLN multiply.
    u=(value*gate).to(MUL).to(tl.float32)
    l=tl.load(L+rb)
    s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
    alpha=(2*s).to(l.dtype).to(tl.float32)
    update=(u*alpha).to(UPD).to(tl.float32)
    delta=tl.load(A+row//T).to(tl.float32)
    denom=tl.maximum(tl.sum(h*h,0),1.e-12)
    radial=h*(tl.sum(h*update,0)/denom)
    y=h+(update+delta*(update-radial)).to(UPD).to(tl.float32)
    tl.store(Y+rb*D+c,y,c<D)


@triton.jit
def _backward(H,V,Q,L,A,G,DH,DV,DQ,DL,DA,D:tl.constexpr,T:tl.constexpr,
              P:tl.constexpr,R:tl.constexpr,C:tl.constexpr,
              MUL:tl.constexpr,UPD:tl.constexpr):
    block=tl.program_id(0);batch=tl.program_id(1)
    token=block*R+tl.arange(0,R)
    row=(batch*T+token)[:,None];c=tl.arange(0,C)[None,:]
    mask=(token[:,None]<T)&(c<D)
    value=tl.load(V+row*D+c,mask,0).to(tl.float32)
    gate=tl.load(Q+batch*D+c,c<D,0).to(tl.float32)
    u=(value*gate).to(MUL).to(tl.float32)
    du=tl.full((R,C),0,tl.float32)
    da=tl.full((R,1),0,tl.float32)
    for branch in tl.range(0,2,loop_unroll_factor=1):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,mask,0).to(tl.float32)
        g=tl.load(G+rb*D+c,mask,0).to(tl.float32)
        l=tl.load(L+rb,token[:,None]<T,0)
        s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
        alpha=(2*s).to(l.dtype).to(tl.float32)
        update=(u*alpha).to(UPD).to(tl.float32)
        gi=g.to(UPD).to(tl.float32)
        delta=tl.load(A+batch).to(tl.float32)
        hh=tl.sum(h*h,1)[:,None]
        denom=tl.maximum(hh,1.e-12)
        hv=tl.sum(h*update,1)[:,None]/denom
        gh_dot=tl.sum(gi*h,1)[:,None]/denom
        k=-delta;scale=1+delta
        gh=g+k*(hv*gi+gh_dot*update-tl.where(hh>=1.e-12,2*h*hv*gh_dot,0))
        gv=(scale*gi+k*h*gh_dot).to(UPD).to(tl.float32)
        da+=tl.sum(gi*(update-h*hv),1)[:,None]
        du+=(alpha*gv).to(UPD).to(tl.float32)
        dl=tl.sum((gv*u).to(UPD).to(tl.float32),1)[:,None].to(l.dtype).to(tl.float32)
        dl=(2*dl).to(l.dtype).to(tl.float32)
        one_minus_s=(1-s).to(l.dtype).to(tl.float32)
        dl=(dl*one_minus_s).to(l.dtype).to(tl.float32)*s
        tl.store(DH+rb*D+c,gh,mask)
        tl.store(DL+rb,dl,token[:,None]<T)
    # Writer's DU store would round only after summing its two branch VJPs.
    du=du.to(MUL).to(tl.float32)
    tl.store(DV+row*D+c,du*gate,mask)
    # Native MulBackward forms a MUL-typed product before sum_to_size;
    # accumulate that rounded product in FP32 and cast once after all tokens.
    gate_product=(du*value).to(MUL).to(tl.float32)
    partial=tl.sum(tl.where(mask,gate_product,0),0)
    dc=tl.arange(0,C)
    tl.store(DQ+(batch*P+block)*D+dc,partial,dc<D)
    tl.store(DA+row,da,token[:,None]<T)


def _types(value,gate,logits):
    dtypes={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}
    mul=torch.promote_types(value.dtype,gate.dtype)
    return dtypes[mul],dtypes[torch.promote_types(mul,logits.dtype)]


@torch.library.triton_op('lakonlab::e8_gated_write_v3',mutates_args={})
def _gated_write(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
                 logits:torch.Tensor,delta:torch.Tensor,row_tile:int,native_math:bool=False,
                 strided_backward:bool=False)->torch.Tensor:
    if native_math:
        from .e8_native_writer_math_v4 import native_gated_write
        return native_gated_write(h,value,gate,logits,delta)
    h,value,gate,logits,delta=(x.contiguous() for x in (h,value,gate,logits,delta))
    d=value.shape[-1];mul,upd=_types(value,gate,logits)
    out=torch.empty_like(h)
    torch.library.wrap_triton(_forward)[(value.numel()//d*2,)](
        h,value,gate,logits,delta,out,d,value.shape[-2],triton.next_power_of_2(d),
        mul,upd,num_warps=4,enable_fp_fusion=False)
    return out


@torch.library.triton_op('lakonlab::e8_gated_write_v3_backward',mutates_args={})
def _gated_backward(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
                    logits:torch.Tensor,delta:torch.Tensor,g:torch.Tensor,
                    row_tile:int)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    h,value,gate,logits,delta,g=(x.contiguous() for x in (h,value,gate,logits,delta,g))
    b,t,d=value.shape;parts=triton.cdiv(t,row_tile)
    dh,dv,dl=torch.empty_like(h),torch.empty_like(value),torch.empty_like(logits)
    partial_gate=torch.empty((b,parts,d),device=h.device,dtype=torch.float32)
    partial_delta=torch.empty((b,t),device=h.device,dtype=torch.float32)
    mul,upd=_types(value,gate,logits)
    torch.library.wrap_triton(_backward)[(parts,b)](
        h,value,gate,logits,delta,g,dh,dv,partial_gate,dl,partial_delta,
        d,t,parts,row_tile,triton.next_power_of_2(d),mul,upd,
        num_warps=8,enable_fp_fusion=False)
    return dh,dv,partial_gate.sum(1).to(gate.dtype),dl,partial_delta.sum(1,keepdim=True).to(delta.dtype)


def _setup(ctx,inputs,output):
    h,value,gate,logits,delta,ctx.row_tile,ctx.native_math,ctx.strided_backward=inputs
    ctx.save_for_backward(h,value,gate,logits,delta)


def _vjp(ctx,g):
    if ctx.native_math:
        from .e8_native_writer_backward_partial_v4 import native_gated_writer_backward_partial
        if ctx.strided_backward:
            from .e8_native_writer_strided_policy_v41 import native_gated_writer_backward_selective as native_gated_writer_backward_partial
        # Preserve the saved gate and incoming G strides for the selective
        # policy; its fixed-shape guard owns packing/fallback decisions.
        return (*native_gated_writer_backward_partial(*ctx.saved_tensors,g,ctx.row_tile),None,None,None)
    return (*_gated_backward(*ctx.saved_tensors,g,ctx.row_tile),None,None,None)


_gated_write.register_autograd(_vjp,setup_context=_setup)


def e8_gated_write(h,branch_output,ada_gate,writer_logits,delta,*,row_tile=4,native_math=False,strided_backward=False):
    """Equivalent to ``e8_write(h, branch_output*ada_gate[:,None], ..., 2)``.

    Shapes are [B,T,2D], [B,T,D], [B,D], [B,T,2], and [B,1]. The
    optional row tile only selects a broadcast-gradient reduction schedule.
    """
    if not h.is_cuda or h.dtype!=torch.float32:
        raise ValueError('requires a CUDA FP32 residual carrier')
    if branch_output.ndim!=3 or h.shape!=(*branch_output.shape[:-1],2*branch_output.shape[-1]):
        raise ValueError('expected h[B,T,2D] and branch_output[B,T,D]')
    b,t,d=branch_output.shape
    if ada_gate.shape!=(b,d) or writer_logits.shape!=(b,t,2) or delta.shape!=(b,1):
        raise ValueError('expected ada_gate[B,D], writer_logits[B,T,2], delta[B,1]')
    if row_tile not in (4,8):
        raise ValueError('row_tile must be 4 or 8')
    if any(x.dtype not in (torch.float32,torch.bfloat16) for x in (branch_output,ada_gate,writer_logits,delta)):
        raise ValueError('only FP32 and BF16 gate/update/control tensors are supported')
    return _gated_write(h,branch_output,ada_gate,writer_logits,delta,row_tile,native_math,strided_backward)
