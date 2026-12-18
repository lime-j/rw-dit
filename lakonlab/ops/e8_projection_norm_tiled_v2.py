"""Bounded two-pass, 256-column experiment for E8 projection/RMS backward."""
from typing import Optional
import torch
import triton
import triton.language as tl


@triton.jit
def _tile(X, W, DN, GP, GC, WD, WW, row, col, ROWS:tl.constexpr,
          D:tl.constexpr,R:tl.constexpr,BRANCH):
    rank=tl.arange(0,32)
    gp=tl.load(GP+row[:,None]*R+rank[None,:],
               (row[:,None]<ROWS)&(rank[None,:]<R),0)
    wd=tl.load(WD+rank[:,None]*2*D+BRANCH*D+col[None,:],
               (rank[:,None]<R)&(col[None,:]<D),0)
    da=tl.dot(gp,wd,input_precision='ieee').to(GP.dtype.element_ty).to(tl.float32)
    gc0=tl.load(GC+row*2,row<ROWS,0).to(tl.float32)
    gc1=tl.load(GC+row*2+1,row<ROWS,0).to(tl.float32)
    ww0=tl.load(WW+BRANCH*D+col,col<D,0).to(tl.float32)
    ww1=tl.load(WW+2*D+BRANCH*D+col,col<D,0).to(tl.float32)
    db=(gc0[:,None]*ww0[None,:]+gc1[:,None]*ww1[None,:]).to(GC.dtype.element_ty).to(tl.float32)
    off=(row[:,None]*2+BRANCH)*D+col[None,:]
    mask=(row[:,None]<ROWS)&(col[None,:]<D)
    g=tl.load(DN+off,mask,0).to(tl.float32)+da
    g=g+db
    x=tl.load(X+off,mask,0).to(tl.float32)
    gain=tl.load(W+BRANCH*D+col,col<D,0).to(tl.float32)
    return x,g,g*gain[None,:]


@triton.jit
def _norm_tiled(X,W,I,DN,GP,GC,WD,WW,EXTRA,DX,P,ROWS:tl.constexpr,
                D:tl.constexpr,R:tl.constexpr,BM:tl.constexpr,BC:tl.constexpr,
                ADD_EXTRA:tl.constexpr):
    group=tl.program_id(0)
    branch=tl.program_id(1)
    row=group*BM+tl.arange(0,BM)
    inv=tl.load(I+row*2+branch,row<ROWS,0)
    total=tl.full((BM,),0,tl.float32)
    for tile in tl.range(0,tl.cdiv(D,BC),loop_unroll_factor=1):
        col=tile*BC+tl.arange(0,BC)
        x,g,gw=_tile(X,W,DN,GP,GC,WD,WW,row,col,ROWS,D,R,branch)
        total=total+tl.sum(gw*x,1)
        partial=tl.sum(x*inv[:,None]*g,0)
        tl.store(P+group*2*D+branch*D+col,partial,col<D)
    dot=total/D
    for tile in tl.range(0,tl.cdiv(D,BC),loop_unroll_factor=1):
        col=tile*BC+tl.arange(0,BC)
        x,g,gw=_tile(X,W,DN,GP,GC,WD,WW,row,col,ROWS,D,R,branch)
        dx=inv[:,None]*(gw-x*(inv*inv*dot)[:,None])
        off=(row[:,None]*2+branch)*D+col[None,:]
        mask=(row[:,None]<ROWS)&(col[None,:]<D)
        if ADD_EXTRA:
            dx=dx+tl.load(EXTRA+off,mask,0).to(tl.float32)
        tl.store(DX+off,dx,mask)


@torch.library.triton_op('lakonlab::e8_projection_norm_tiled_v2',mutates_args={})
def projection_norm_tiled(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                          dn:torch.Tensor,gp:torch.Tensor,gc:torch.Tensor,
                          down:torch.Tensor,write:torch.Tensor,
                          gcarrier:Optional[torch.Tensor]=None,
                          warps:int=4)->tuple[torch.Tensor,torch.Tensor]:
    d=x.shape[-1]//2
    rows=x.numel()//(2*d)
    rank=gp.shape[-1]
    dx=torch.empty_like(x)
    partial=torch.empty((triton.cdiv(rows,16),2*d),device=x.device,dtype=torch.float32)
    torch.library.wrap_triton(_norm_tiled)[(triton.cdiv(rows,16),2)](
        x,gain,inv,dn,gp,gc,down,write,x if gcarrier is None else gcarrier,
        dx,partial,rows,d,rank,16,256,gcarrier is not None,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return dx,partial.sum(0).reshape_as(gain)
