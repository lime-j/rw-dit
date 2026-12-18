"""Experimental direction/modulation VJP following native ATen operation order.

Only a backward primitive; no model dispatch. The saved inverse RMS is an
input, and DN is the adjoint of the normalized two-stream carrier.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice


@triton.jit
def _sum768(v, R: tl.constexpr):
    k=tl.arange(0,128)
    p=tl.gather(v,tl.broadcast_to(k[None,:],(R,128)),1)
    for chunk in tl.static_range(1,6):
        p=libdevice.add_rn(p,tl.gather(v,tl.broadcast_to((k+chunk*128)[None,:],(R,128)),1))
    p=tl.reshape(p,(R,32,4));j=tl.arange(0,4)
    p0=tl.sum(tl.where(j[None,None,:]==0,p,0),2)
    p1=tl.sum(tl.where(j[None,None,:]==1,p,0),2)
    p2=tl.sum(tl.where(j[None,None,:]==2,p,0),2)
    p3=tl.sum(tl.where(j[None,None,:]==3,p,0),2)
    p=libdevice.add_rn(libdevice.add_rn(libdevice.add_rn(p0,p1),p2),p3)
    # tl.sum may choose a different tree for a two-dimensional tile even
    # when R==1. ATen's CUDA warp reduction uses offsets 16,8,4,2,1.
    lane=tl.arange(0,32)
    for offset in tl.static_range(5):
        step=16>>offset
        other=tl.gather(p,tl.broadcast_to(((lane+step)%32)[None,:],(R,32)),1)
        p=libdevice.add_rn(p,other)
    return tl.sum(tl.where(lane[None,:]==0,p,0.),1)[:,None]


@triton.jit
def _kernel(X,W,I,L,S,G,DB,DN,DL,DS,DH,DEBUG_W,T:tl.constexpr,P:tl.constexpr,
            R:tl.constexpr,MULT:tl.constexpr,EPS:tl.constexpr,DEBUG:tl.constexpr,
            WITH_MODULATION:tl.constexpr,WITH_DB:tl.constexpr):
    block=tl.program_id(0);batch=tl.program_id(1)
    token=block*R+tl.arange(0,R);row=(batch*T+token)[:,None]
    c=tl.arange(0,1024)[None,:];mask=(token[:,None]<T)&(c<768)
    off=row*1536+c
    n0=libdevice.mul_rn(libdevice.mul_rn(tl.load(X+off,mask,0),tl.load(I+row*2,token[:,None]<T,0)),tl.load(W+c,c<768,0))
    n1=libdevice.mul_rn(libdevice.mul_rn(tl.load(X+off+768,mask,0),tl.load(I+row*2+1,token[:,None]<T,0)),tl.load(W+768+c,c<768,0))
    l0=tl.load(L+off,mask,0);l1=tl.load(L+off+768,mask,0)
    if l0.dtype == tl.float32:
        s0=tl.div_rn(1.,libdevice.add_rn(1.,libdevice.exp(-l0)))
        s1=tl.div_rn(1.,libdevice.add_rn(1.,libdevice.exp(-l1)))
    else:
        s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
        s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=libdevice.mul_rn(MULT,s0).to(l0.dtype).to(tl.float32)
    a1=libdevice.mul_rn(MULT,s1).to(l1.dtype).to(tl.float32)
    m=libdevice.mul_rn(.5,libdevice.add_rn(libdevice.mul_rn(a0,n0),libdevice.mul_rn(a1,n1)))
    r=libdevice.mul_rn(.5,libdevice.add_rn(n0,n1))
    mm=libdevice.mul_rn(_sum768(libdevice.mul_rn(m,m),R),1./768)
    rr=libdevice.mul_rn(_sum768(libdevice.mul_rn(r,r),R),1./768)
    am=libdevice.sqrt_rn(tl.maximum(mm,EPS*EPS));ar=libdevice.sqrt_rn(tl.maximum(rr,EPS*EPS))
    denom=tl.maximum(am,EPS);ratio=tl.div_rn(ar,denom)
    original_g=tl.load(G+row*768+c,mask,0).to(tl.float32)
    if WITH_MODULATION:
        scale=tl.load(S+batch*768+c,c<768,0)
        factor=libdevice.add_rn(1.,scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
        g=libdevice.mul_rn(original_g,factor)
    else:
        g=original_g
    dot=_sum768(libdevice.mul_rn(g,m),R)
    gm_direct=libdevice.mul_rn(g,ratio)
    grad_am=libdevice.mul_rn(-dot,tl.div_rn(ratio,denom))
    grad_am=tl.where(am>=EPS,grad_am,0.)
    grad_ar=tl.div_rn(dot,denom)
    grad_rr=tl.div_rn(grad_ar,libdevice.mul_rn(ar,2.))
    grad_mm=tl.div_rn(grad_am,libdevice.mul_rn(am,2.))
    grad_rr=tl.where(rr>=EPS*EPS,grad_rr,0.)
    grad_mm=tl.where(mm>=EPS*EPS,grad_mm,0.)
    gr=libdevice.mul_rn(libdevice.mul_rn(grad_rr,1./768),libdevice.mul_rn(r,2.))
    gm=libdevice.add_rn(gm_direct,libdevice.mul_rn(libdevice.mul_rn(grad_mm,1./768),libdevice.mul_rn(m,2.)))
    gm_half=libdevice.mul_rn(gm,.5);gr_half=libdevice.mul_rn(gr,.5)
    if WITH_DB:
        # Native autograd accumulates ((DB + DR) + DM) + DA. Preserve the
        # first two additions here; the norm/projection stage supplies DA.
        dr0=libdevice.add_rn(tl.load(DB+off,mask,0).to(tl.float32),gr_half)
        dr1=libdevice.add_rn(tl.load(DB+off+768,mask,0).to(tl.float32),gr_half)
    else:
        dr0=gr_half;dr1=gr_half
    dn0=libdevice.add_rn(dr0,libdevice.mul_rn(gm_half,a0))
    dn1=libdevice.add_rn(dr1,libdevice.mul_rn(gm_half,a1))
    tl.store(DN+off,dn0,mask);tl.store(DN+off+768,dn1,mask)
    ds0=libdevice.mul_rn(gm_half,n0).to(l0.dtype).to(tl.float32)
    ds1=libdevice.mul_rn(gm_half,n1).to(l1.dtype).to(tl.float32)
    ds0=libdevice.mul_rn(ds0,MULT).to(l0.dtype).to(tl.float32)
    ds1=libdevice.mul_rn(ds1,MULT).to(l1.dtype).to(tl.float32)
    om0=libdevice.sub_rn(1.,s0).to(l0.dtype).to(tl.float32)
    om1=libdevice.sub_rn(1.,s1).to(l1.dtype).to(tl.float32)
    dl0=libdevice.mul_rn(libdevice.mul_rn(ds0,om0).to(l0.dtype).to(tl.float32),s0)
    dl1=libdevice.mul_rn(libdevice.mul_rn(ds1,om1).to(l1.dtype).to(tl.float32),s1)
    tl.store(DL+off,dl0,mask);tl.store(DL+off+768,dl1,mask)
    if WITH_MODULATION:
        read=libdevice.mul_rn(m,ratio)
        dc=tl.arange(0,1024);partial=(batch*P+block)*768+dc
        tl.store(DS+partial,tl.sum(libdevice.mul_rn(original_g,read),0),dc<768)
        tl.store(DH+partial,tl.sum(original_g,0),dc<768)
    if DEBUG:
        tl.store(DEBUG_W+(row*14+0)*768+c,n0,mask)
        tl.store(DEBUG_W+(row*14+1)*768+c,n1,mask)
        tl.store(DEBUG_W+(row*14+2)*768+c,m,mask)
        tl.store(DEBUG_W+(row*14+3)*768+c,r,mask)
        tl.store(DEBUG_W+(row*14+4)*768+c,g,mask)
        tl.store(DEBUG_W+(row*14+5)*768+c,gm_direct,mask)
        tl.store(DEBUG_W+(row*14+6)*768+c,gr,mask)
        tl.store(DEBUG_W+(row*14+7)*768+c,gm,mask)
        tl.store(DEBUG_W+(row*14+8)*768+c,gm_half,mask)
        tl.store(DEBUG_W+(row*14+9)*768+c,gr_half,mask)
        tl.store(DEBUG_W+(row*14+10)*768+c,s0,mask)
        tl.store(DEBUG_W+(row*14+11)*768+c,s1,mask)
        tl.store(DEBUG_W+(row*14+12)*768+c,a0,mask)
        tl.store(DEBUG_W+(row*14+13)*768+c,a1,mask)


@torch.library.triton_op('lakonlab::e8_native_direction_backward_v4',mutates_args={})
def native_direction_backward(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,scale:torch.Tensor,g:torch.Tensor,
        mult:float=2.,eps:float=1e-6,rows:int=4)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """DN/DL follow native ATen; rows=1 also preserves exact modulation sums.

    rows=4 retains the smaller partial buffers; dscale/dshift then have the
    documented FP32 token-reduction rounding differences.
    """
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires two D768 streams')
    x,gain,inv,logits,scale,g=(z.contiguous() for z in (x,gain,inv,logits,scale,g))
    if rows not in (1,4):raise ValueError('rows must be 1 or 4')
    b,t,_=x.shape;parts=triton.cdiv(t,rows)
    dn=torch.empty_like(x);dl=torch.empty_like(logits)
    ds=x.new_empty((b,parts,768));dh=torch.empty_like(ds)
    torch.library.wrap_triton(_kernel)[(parts,b)](
        x,gain,inv,logits,scale,g,x,dn,dl,ds,dh,x,t,parts,rows,mult,eps,False,True,False,
        num_warps=8,enable_fp_fusion=False)
    return dn,dl,ds.sum(1).to(scale.dtype),dh.sum(1).to(scale.dtype)


@torch.library.triton_op('lakonlab::e8_native_direction_backward_prefix_v4',mutates_args={})
def native_direction_backward_prefix(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,scale:torch.Tensor,g:torch.Tensor,db:torch.Tensor,
        mult:float=2.,eps:float=1e-6,rows:int=4)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Return DNpre=(DB+DR)+DM; caller must add only DA before native RMS VJP.

    DB is the separately rounded native rank-two input projection VJP.
    No full-width DR or DM intermediate is materialized.
    """
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768) or db.shape!=x.shape:
        raise ValueError('requires two D768 streams and matching DB')
    if db.dtype!=logits.dtype or db.dtype not in (torch.bfloat16,torch.float32) or rows not in (1,4):
        raise ValueError('DB must match FP32/BF16 logits dtype; rows must be 1 or 4')
    x,gain,inv,logits,scale,g,db=(z.contiguous() for z in (x,gain,inv,logits,scale,g,db))
    b,t,_=x.shape;parts=triton.cdiv(t,rows)
    dn=torch.empty_like(x);dl=torch.empty_like(logits)
    ds=x.new_empty((b,parts,768));dh=torch.empty_like(ds)
    torch.library.wrap_triton(_kernel)[(parts,b)](
        x,gain,inv,logits,scale,g,db,dn,dl,ds,dh,x,t,parts,rows,mult,eps,False,True,True,
        num_warps=8,enable_fp_fusion=False)
    return dn,dl,ds.sum(1).to(scale.dtype),dh.sum(1).to(scale.dtype)


def native_direction_backward_db(x,gain,inv,logits,scale,g,control_grad,write_weight,
                                 mult=2.,eps=1e-6,rows=4):
    """Compute native DB then fuse its addition into the direction VJP.

    control_grad is the gradient *after* the writer projection's division by
    two, with shape [B,T,2]; write_weight is its [2,1536] weight. Both retain
    the original FP32/BF16 projection dtype.
    """
    if control_grad.dtype!=logits.dtype or write_weight.dtype!=logits.dtype or logits.dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('rank-two gradient and weight must retain the original GEMM dtype')
    if control_grad.shape!=(*x.shape[:-1],2) or write_weight.shape!=(2,1536):
        raise ValueError('expected control_grad[B,T,2], write_weight[2,1536]')
    with torch.autocast('cuda',enabled=False):
        db=torch.mm(control_grad.reshape(-1,2),write_weight).reshape_as(x)
        return native_direction_backward_prefix(x,gain,inv,logits,scale,g,db,mult,eps,rows)


@torch.library.triton_op('lakonlab::e8_native_read_direction_backward_v4',mutates_args={})
def native_read_direction_backward(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,g:torch.Tensor,mult:float=2.,eps:float=1e-6
        )->tuple[torch.Tensor,torch.Tensor]:
    """Final readonly reader VJP: FP32 upstream, no modulation/temp DS or DH."""
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768) or g.dtype!=torch.float32:
        raise ValueError('requires two D768 streams and FP32 read gradient')
    x,gain,inv,logits,g=(z.contiguous() for z in (x,gain,inv,logits,g))
    b,t,_=x.shape;rows=4;parts=triton.cdiv(t,rows)
    dn=torch.empty_like(x);dl=torch.empty_like(logits)
    torch.library.wrap_triton(_kernel)[(parts,b)](
        x,gain,inv,logits,x,g,x,dn,dl,x,x,x,t,parts,rows,mult,eps,False,False,False,
        num_warps=8,enable_fp_fusion=False)
    return dn,dl


def native_direction_debug(x,gain,inv,logits,scale,g,mult=2.,eps=1e-6,rows=4):
    """Standalone diagnostics; additional saved stages are not a production ABI."""
    b,t,_=x.shape;parts=triton.cdiv(t,rows)
    dn=torch.empty_like(x);dl=torch.empty_like(logits)
    ds=x.new_empty((b,parts,768));dh=torch.empty_like(ds)
    wide=x.new_empty((b,t,14,768))
    _kernel[(parts,b)](x,gain,inv,logits,scale,g,x,dn,dl,ds,dh,wide,t,parts,
                     rows,mult,eps,True,True,False,num_warps=8,enable_fp_fusion=False)
    names_w=('n0','n1','m','r','g','gm_direct','gr','gm','gm_half','gr_half','s0','s1','a0','a1')
    stages={k:wide[...,i,:] for i,k in enumerate(names_w)}
    stages.update(dn=dn,dl=dl,dscale=ds.sum(1).to(scale.dtype),dshift=dh.sum(1).to(scale.dtype))
    return stages
