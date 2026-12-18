"""Bandwidth-oriented GR backward: GEMM logits and row-local epilogues."""
import torch
import triton
import triton.language as tl


@triton.jit
def _read(X,W,I,L,G,DN,DL,D:tl.constexpr,MULT:tl.constexpr,
          MODE:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr,IS_SIG:tl.constexpr=False):
    row=tl.program_id(0)
    c=tl.arange(0,C)
    off=row*2*D+c
    n0=tl.load(X+off,c<D,0).to(tl.float32)*tl.load(I+row*2)
    n1=tl.load(X+off+D,c<D,0).to(tl.float32)*tl.load(I+row*2+1)
    n0*=tl.load(W+c,c<D,0).to(tl.float32)
    n1*=tl.load(W+D+c,c<D,0).to(tl.float32)
    l0=tl.load(L+off,c<D,0)
    l1=tl.load(L+off+D,c<D,0)
    if IS_SIG:
        s0=l0.to(tl.float32)
        s1=l1.to(tl.float32)
    else:
        s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
        s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=(MULT*s0).to(l0.dtype).to(tl.float32)
    a1=(MULT*s1).to(l1.dtype).to(tl.float32)
    m=.5*(a0*n0+a1*n1)
    r=.5*(n0+n1)
    g=tl.load(G+row*D+c,c<D,0).to(tl.float32)
    gm=g
    gr=tl.full((C,),0,tl.float32)
    if MODE != 0:
        mm=tl.sum(m*m,0)/D
        rr=tl.sum(r*r,0)/D
        am=tl.sqrt(tl.maximum(mm,EPS*EPS))
        ar=tl.sqrt(tl.maximum(rr,EPS*EPS))
        if MODE == 1:
            dot=tl.sum(g*m,0)/D
            gm=(ar/am)*(g-tl.where(mm>=EPS*EPS,m*dot/(am*am),0))
            gr=tl.where(rr>=EPS*EPS,r*dot/(am*ar),0)
        else:
            dot=tl.sum(g*r,0)/D
            gr=(am/ar)*(g-tl.where(rr>=EPS*EPS,r*dot/(ar*ar),0))
            gm=tl.where(mm>=EPS*EPS,m*dot/(am*ar),0)
    tl.store(DN+off,.5*(gm*a0+gr),c<D)
    tl.store(DN+off+D,.5*(gm*a1+gr),c<D)
    ds0=(.5*gm*n0).to(l0.dtype).to(tl.float32)
    ds1=(.5*gm*n1).to(l1.dtype).to(tl.float32)
    ds0=(MULT*ds0).to(l0.dtype).to(tl.float32)
    ds1=(MULT*ds1).to(l1.dtype).to(tl.float32)
    tl.store(DL+off,ds0*s0*(1-s0),c<D)
    tl.store(DL+off+D,ds1*s1*(1-s1),c<D)


@torch.library.triton_op('lakonlab::gr_fast_read_backward',mutates_args={})
def fast_read_backward(x:torch.Tensor,w:torch.Tensor,inv:torch.Tensor,
                       logits:torch.Tensor,g:torch.Tensor,mult:float,mode:int,eps:float,is_sig:bool=False)->tuple[torch.Tensor,torch.Tensor]:
    g=g.contiguous()
    d=x.shape[-1]//2
    dn,dl=torch.empty_like(x),torch.empty_like(logits)
    torch.library.wrap_triton(_read)[(x.numel()//(2*d),)](
        x,w,inv,logits,g,dn,dl,d,mult,mode,eps,triton.next_power_of_2(d),
        IS_SIG=is_sig,num_warps=4,enable_fp_fusion=False)
    return dn,dl


@triton.jit
def _norm(X,W,I,G,A,B,DX,P,ROWS:tl.constexpr,D:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    group=tl.program_id(0)
    branch=tl.program_id(1)
    rows=group*R+tl.arange(0,R)
    c=tl.arange(0,C)
    off=(rows[:,None]*2+branch)*D+c[None,:]
    mask=(rows[:,None]<ROWS)&(c[None,:]<D)
    x=tl.load(X+off,mask,0).to(tl.float32)
    g=tl.load(G+off,mask,0).to(tl.float32)
    g+=tl.load(A+off,mask,0).to(tl.float32)
    g+=tl.load(B+off,mask,0).to(tl.float32)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    inv=tl.load(I+rows*2+branch,rows<ROWS,0)
    gw=g*w[None,:]
    dot=tl.sum(gw*x,1)/D
    dx=inv[:,None]*(gw-x*(inv*inv*dot)[:,None])
    tl.store(DX+off,dx,mask)
    partial=tl.sum(x*inv[:,None]*g,0)
    tl.store(P+group*2*D+branch*D+c,partial,c<D)


@torch.library.triton_op('lakonlab::gr_fast_norm_backward',mutates_args={})
def fast_norm_backward(x:torch.Tensor,w:torch.Tensor,inv:torch.Tensor,
                       g:torch.Tensor,a:torch.Tensor,b:torch.Tensor,rows_per_block:int=16)->tuple[torch.Tensor,torch.Tensor]:
    d=x.shape[-1]//2
    rows=x.numel()//(2*d)
    out=torch.empty_like(x)
    partial=torch.empty((triton.cdiv(rows,rows_per_block),2*d),device=x.device,dtype=torch.float32)
    torch.library.wrap_triton(_norm)[(triton.cdiv(rows,rows_per_block),2)](
        x,w,inv,g,a,b,out,partial,rows,d,rows_per_block,triton.next_power_of_2(d),
        num_warps=8,enable_fp_fusion=False)
    return out,partial.sum(0).reshape_as(w).to(w.dtype)
