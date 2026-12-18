"""Opaque, first-order E8 final reader with native RMS/cast boundaries.

Unlike a traceable Triton-op wrapper, the complete forward and backward are
custom ops. An enclosing torch.compile cannot reassociate the native branch
RMS statistics or remove BF16 intermediate casts. No writer control is built.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .e8_reader import _reader_forward, _reader_backward


@triton.jit
def _norm_no_db(X,W,I,G,A,DX,P,N:tl.constexpr,D:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    group=tl.program_id(0);branch=tl.program_id(1)
    row=group*R+tl.arange(0,R);c=tl.arange(0,C)
    off=(row[:,None]*2+branch)*D+c[None,:]
    mask=(row[:,None]<N)&(c[None,:]<D)
    x=tl.load(X+off,mask,0).to(tl.float32)
    g=tl.load(G+off,mask,0).to(tl.float32)
    g+=tl.load(A+off,mask,0).to(tl.float32)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    inv=tl.load(I+row*2+branch,row<N,0)
    gw=g*w[None,:]
    dot=tl.sum(gw*x,1)/D
    dx=inv[:,None]*(gw-x*(inv*inv*dot)[:,None])
    tl.store(DX+off,dx,mask)
    partial=tl.sum((x*inv[:,None])*g,0)
    tl.store(P+group*2*D+branch*D+c,partial,c<D)


@torch.library.custom_op('lakonlab::e8_final_reader_forward_v3',mutates_args=())
def _forward(x:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
             mult:float,eps:float,low_precision:bool,native_math:bool=False,cute_strategy:str=''
             )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    dtype=torch.bfloat16 if low_precision else torch.float32
    with torch.autocast('cuda',enabled=False):
        wd,wu=down.to(dtype),up.to(dtype)
        if native_math and x.shape[-1]==1536:
            from .e8_native_norm_v4 import native_norm_input
            nc,inv=native_norm_input(x,gain,eps,low_precision)
        else:
            branches=x.unflatten(-1,gain.shape)
            # This exact native reduction is deliberately opaque to Inductor.
            inv=torch.rsqrt(branches.square().mean(-1,keepdim=True)+eps)
            nc=(branches*inv*gain).flatten(-2).to(dtype)
        pre=F.linear(nc,wd)/2
        hidden=F.silu(pre)
        logits=F.linear(hidden,wu)
        inv=inv.flatten()
        if native_math and x.shape[-1]==1536:
            from .e8_native_reader_math_v4 import native_read_forward
            out=native_read_forward(x,gain,inv,logits,mult,eps)
        else:
            out=_reader_forward(x,gain,inv,logits,mult,1,eps)
    return out,inv,nc,pre,hidden,logits


@_forward.register_fake
def _forward_fake(x,gain,down,up,mult,eps,low_precision,native_math=False,cute_strategy=''):
    dtype=torch.bfloat16 if low_precision else torch.float32
    out=x.new_empty((*x.shape[:-1],x.shape[-1]//2))
    inv=x.new_empty((x.numel()//(x.shape[-1]//2),))
    nc=x.new_empty(x.shape,dtype=dtype)
    pre=x.new_empty((*x.shape[:-1],down.shape[0]),dtype=dtype)
    return out,inv,nc,pre,torch.empty_like(pre),x.new_empty(x.shape,dtype=dtype)


@torch.library.custom_op('lakonlab::e8_final_reader_backward_v3',mutates_args=())
def _backward(x:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
              inv:torch.Tensor,nc:torch.Tensor,pre:torch.Tensor,hidden:torch.Tensor,
              logits:torch.Tensor,g:torch.Tensor,mult:float,eps:float,low_precision:bool,native_math:bool=False,cute_strategy:str=''
              )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    dtype=torch.bfloat16 if low_precision else torch.float32
    with torch.autocast('cuda',enabled=False):
        wd,wu=down.to(dtype),up.to(dtype)
        if native_math and x.shape[-1]==1536:
            from .e8_native_autograd_v4 import native_final_reader_vjp
            dx,dg,gd,gu=native_final_reader_vjp(x,gain,wd,wu,inv,nc,pre,hidden,logits,g,mult,eps,cute_strategy)
            return dx,dg,gd.to(down.dtype),gu.to(up.dtype)
        dn,dl=_reader_backward(x,gain,inv,logits,g,mult,1,eps)
        dl=dl.flatten(0,-2)
        dup=dl.T@hidden.flatten(0,-2)
        gh=(dl@wu).reshape_as(pre)
        gp=torch.ops.aten.silu_backward.default(gh,pre)
        gp=(gp/2).flatten(0,-2)
        ddown=gp.T@nc.flatten(0,-2)
        da=(gp@wd).reshape_as(x)
        d=x.shape[-1]//2;n=x.numel()//(2*d);rows=16
        dx=torch.empty_like(x)
        partial=torch.empty((triton.cdiv(n,rows),2*d),device=x.device,dtype=torch.float32)
        _norm_no_db[(triton.cdiv(n,rows),2)](
            x,gain,inv,dn,da,dx,partial,n,d,rows,triton.next_power_of_2(d),
            num_warps=8,enable_fp_fusion=False)
        dgain=partial.sum(0).reshape_as(gain)
    return dx,dgain,ddown.to(down.dtype),dup.to(up.dtype)


@_backward.register_fake
def _backward_fake(x,gain,down,up,inv,nc,pre,hidden,logits,g,mult,eps,low_precision,native_math=False,cute_strategy=''):
    # GEMM gradients are row-major even when an input weight is a transpose.
    return torch.empty_like(x),torch.empty_like(gain),down.new_empty(down.shape),up.new_empty(up.shape)


def _setup(ctx,inputs,output):
    x,gain,down,up,ctx.mult,ctx.eps,ctx.low_precision,ctx.native_math,ctx.cute_strategy=inputs
    _,inv,nc,pre,hidden,logits=output
    ctx.save_for_backward(x,gain,down,up,inv,nc,pre,hidden,logits)
    ctx.mark_non_differentiable(inv,nc,pre,hidden,logits)
    ctx.set_materialize_grads(False)


def _vjp(ctx,g,*unused):
    if g is None:return (None,)*9
    return (*_backward(*ctx.saved_tensors,g.contiguous(),ctx.mult,ctx.eps,ctx.low_precision,ctx.native_math,ctx.cute_strategy),None,None,None,None,None)


_forward.register_autograd(_vjp,setup_context=_setup)


def final_read(x,gain,down,up,mult=2.,eps=1e-6,native_math=False,cute_strategy=''):
    """Return the FP32 calibrated read from two FP32 residual streams.

    Input shape is [...,2D], gain [2,D], down [rank,2D], up [2D,rank].
    Projection dtype follows the caller's existing BF16 autocast context.
    """
    if not x.is_cuda or x.dtype!=torch.float32 or gain.dtype!=torch.float32:
        raise ValueError('requires CUDA FP32 residual and norm gain')
    if x.ndim<2 or gain.shape!=(2,x.shape[-1]//2) or x.shape[-1]%2:
        raise ValueError('requires two residual streams and gain[2,D]')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
    if dtype not in (torch.float32,torch.bfloat16):raise ValueError('FP32 or BF16 autocast required')
    return _forward(x.contiguous(),gain.contiguous(),down,up,float(mult),float(eps),dtype==torch.bfloat16,native_math,cute_strategy)[0]
