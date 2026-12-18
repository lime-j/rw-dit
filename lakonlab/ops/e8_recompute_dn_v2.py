"""Experimental E8 backward that rematerializes FP32 direct reader gradients.

Stage 1 emits only BF16/FP32 logit gradients for the low-rank projections.
After projection gradients exist, stage 2 reconstructs the FP32 direction
reader gradient in registers and applies RMS backward. No FP32 gradient is
quantized or approximated. Native FP32 RMS statistics are supplied unchanged.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _direction_state(X,W,I,L,G,row,c,ROWS:tl.constexpr,D:tl.constexpr,
                     MULT:tl.constexpr,EPS:tl.constexpr):
    mask=(row[:,None]<ROWS)&(c[None,:]<D)
    off=row[:,None]*2*D+c[None,:]
    h0=tl.load(X+off,mask,0).to(tl.float32)
    h1=tl.load(X+off+D,mask,0).to(tl.float32)
    i0=tl.load(I+row*2,row<ROWS,0)
    i1=tl.load(I+row*2+1,row<ROWS,0)
    n0=h0*i0[:,None]*tl.load(W+c,c<D,0).to(tl.float32)[None,:]
    n1=h1*i1[:,None]*tl.load(W+D+c,c<D,0).to(tl.float32)[None,:]
    l0=tl.load(L+off,mask,0)
    l1=tl.load(L+off+D,mask,0)
    s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
    s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=(MULT*s0).to(l0.dtype).to(tl.float32)
    a1=(MULT*s1).to(l1.dtype).to(tl.float32)
    m=.5*(a0*n0+a1*n1)
    r=.5*(n0+n1)
    mm=tl.sum(m*m,1)/D
    rr=tl.sum(r*r,1)/D
    am=tl.sqrt(tl.maximum(mm,EPS*EPS))
    ar=tl.sqrt(tl.maximum(rr,EPS*EPS))
    g=tl.load(G+row[:,None]*D+c[None,:],mask,0).to(tl.float32)
    dot=tl.sum(g*m,1)/D
    gm=(ar/am)[:,None]*(g-tl.where((mm>=EPS*EPS)[:,None],m*dot[:,None]/(am*am)[:,None],0))
    gr=tl.where((rr>=EPS*EPS)[:,None],r*dot[:,None]/(am*ar)[:,None],0)
    return h0,h1,i0,i1,n0,n1,s0,s1,a0,a1,gm,gr


@triton.jit
def _read_dl(X,W,I,L,G,DL,ROWS:tl.constexpr,D:tl.constexpr,MULT:tl.constexpr,
             EPS:tl.constexpr,C:tl.constexpr,R:tl.constexpr):
    row=tl.program_id(0)*R+tl.arange(0,R)
    c=tl.arange(0,C)
    h0,h1,i0,i1,n0,n1,s0,s1,a0,a1,gm,gr=_direction_state(X,W,I,L,G,row,c,ROWS,D,MULT,EPS)
    dtype=L.dtype.element_ty
    ds0=(.5*gm*n0).to(dtype).to(tl.float32)
    ds1=(.5*gm*n1).to(dtype).to(tl.float32)
    ds0=(MULT*ds0).to(dtype).to(tl.float32)
    ds1=(MULT*ds1).to(dtype).to(tl.float32)
    ds0=(ds0*(1-s0).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)*s0
    ds1=(ds1*(1-s1).to(dtype).to(tl.float32)).to(dtype).to(tl.float32)*s1
    off=row[:,None]*2*D+c[None,:]
    mask=(row[:,None]<ROWS)&(c[None,:]<D)
    tl.store(DL+off,ds0,mask)
    tl.store(DL+off+D,ds1,mask)


@triton.jit
def _read_norm(X,W,I,L,G,A,B,DX,P,ROWS:tl.constexpr,D:tl.constexpr,
               MULT:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr,
               TOTAL:tl.constexpr,CHUNK:tl.constexpr):
    group=tl.program_id(0)
    c=tl.arange(0,C)
    w0=tl.load(W+c,c<D,0).to(tl.float32)
    w1=tl.load(W+D+c,c<D,0).to(tl.float32)
    p0=tl.full((C,),0,tl.float32)
    p1=tl.full((C,),0,tl.float32)
    for chunk in tl.range(0,tl.cdiv(TOTAL,CHUNK),loop_unroll_factor=1):
        row=group*TOTAL+chunk*CHUNK+tl.arange(0,CHUNK)
        h0,h1,i0,i1,n0,n1,s0,s1,a0,a1,gm,gr=_direction_state(X,W,I,L,G,row,c,ROWS,D,MULT,EPS)
        off=row[:,None]*2*D+c[None,:]
        mask=(row[:,None]<ROWS)&(c[None,:]<D)
        g0=.5*(gm*a0+gr)
        g0+=tl.load(A+off,mask,0).to(tl.float32)
        g0+=tl.load(B+off,mask,0).to(tl.float32)
        gw0=g0*w0[None,:]
        dot0=tl.sum(gw0*h0,1)/D
        dx0=i0[:,None]*(gw0-h0*(i0*i0*dot0)[:,None])
        tl.store(DX+off,dx0,mask)
        p0+=tl.sum(h0*i0[:,None]*g0,0)
        g1=.5*(gm*a1+gr)
        g1+=tl.load(A+off+D,mask,0).to(tl.float32)
        g1+=tl.load(B+off+D,mask,0).to(tl.float32)
        gw1=g1*w1[None,:]
        dot1=tl.sum(gw1*h1,1)/D
        dx1=i1[:,None]*(gw1-h1*(i1*i1*dot1)[:,None])
        tl.store(DX+off+D,dx1,mask)
        p1+=tl.sum(h1*i1[:,None]*g1,0)
    tl.store(P+group*2*D+c,p0,c<D)
    tl.store(P+group*2*D+D+c,p1,c<D)


@torch.library.triton_op('lakonlab::e8_read_dl_v2',mutates_args={})
def read_logit_backward_v2(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                           logits:torch.Tensor,g:torch.Tensor,mult:float=2.,eps:float=1e-6,
                           rows_per_block:int=1,warps:int=4)->torch.Tensor:
    x,gain,inv,logits,g=(v.contiguous() for v in (x,gain,inv,logits,g))
    d=x.shape[-1]//2;rows=x.numel()//(2*d)
    dl=torch.empty_like(logits)
    torch.library.wrap_triton(_read_dl)[(triton.cdiv(rows,rows_per_block),)](
        x,gain,inv,logits,g,dl,rows,d,mult,eps,triton.next_power_of_2(d),rows_per_block,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return dl


@torch.library.triton_op('lakonlab::e8_read_norm_backward_v2',mutates_args={})
def read_norm_backward_v2(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                          logits:torch.Tensor,g:torch.Tensor,a:torch.Tensor,b:torch.Tensor,
                          mult:float=2.,eps:float=1e-6,total_rows:int=16,
                          chunk_rows:int=1,warps:int=8)->tuple[torch.Tensor,torch.Tensor]:
    x,gain,inv,logits,g,a,b=(v.contiguous() for v in (x,gain,inv,logits,g,a,b))
    d=x.shape[-1]//2;rows=x.numel()//(2*d)
    dx=torch.empty_like(x)
    partial=torch.empty((triton.cdiv(rows,total_rows),2*d),device=x.device,dtype=torch.float32)
    torch.library.wrap_triton(_read_norm)[(triton.cdiv(rows,total_rows),)](
        x,gain,inv,logits,g,a,b,dx,partial,rows,d,mult,eps,triton.next_power_of_2(d),total_rows,chunk_rows,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return dx,partial.sum(0).reshape_as(gain).to(gain.dtype)
