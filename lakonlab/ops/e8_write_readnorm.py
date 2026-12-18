"""Experimental E8 tangent write + subsequent two-stream RMS normalization.

The two FP32 outputs may be consumed independently. Backward combines the
normalization contribution with the direct carrier gradient before the writer
VJP, avoiding a materialized intermediate wide carrier gradient. Native BF16
update and sigmoid derivative round boundaries are retained. First order only.
"""
import torch
import triton
import triton.language as tl
@triton.jit
def _norm_dw(X,I,G,P,ROWS:tl.constexpr,D:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    group=tl.program_id(0)
    branch=tl.program_id(1)
    rows=group*R+tl.arange(0,R)
    c=tl.program_id(2)*C+tl.arange(0,C)
    off=(rows[:,None]*2+branch)*D+c[None,:]
    mask=(rows[:,None]<ROWS)&(c[None,:]<D)
    x=tl.load(X+off,mask,0).to(tl.float32)
    g=tl.load(G+off,mask,0).to(tl.float32)
    inv=tl.load(I+rows*2+branch,rows<ROWS,0)
    dw=tl.sum(x*inv[:,None]*g,0)
    tl.store(P+group*2*D+branch*D+c,dw,c<D)


@triton.jit
def _native_sum(v, D:tl.constexpr, N:tl.constexpr):
    if D == 768 and N >= 16:
        # ATen Reduce.cuh: 32 lanes, four vector accumulators, six iterations,
        # left-associated combine of the four accumulators, then warp sum.
        # Preserve this order: near-antipodal readers amplify RMS scale ulps.
        k=tl.arange(0,128)
        p=tl.gather(v,k,0)
        for chunk in tl.static_range(1,6):
            p=p+tl.gather(v,k+chunk*128,0)
        p=tl.reshape(p,(32,4))
        j=tl.arange(0,4)
        p0=tl.sum(tl.where(j[None,:]==0,p,0),1)
        p1=tl.sum(tl.where(j[None,:]==1,p,0),1)
        p2=tl.sum(tl.where(j[None,:]==2,p,0),1)
        p3=tl.sum(tl.where(j[None,:]==3,p,0),1)
        return tl.sum(((p0+p1)+p2)+p3,0)
    else:
        return tl.sum(v,0)


@triton.jit
def _forward(H,U,L,A,W,Y,Z,I,D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,
             EPS:tl.constexpr,C:tl.constexpr,UPD:tl.constexpr):
    rb=tl.program_id(0)
    row=rb//2
    branch=rb%2
    c=tl.arange(0,C)
    h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
    u=tl.load(U+row*D+c,c<D,0).to(tl.float32)
    l=tl.load(L+rb)
    s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
    a=(2*s).to(l.dtype).to(tl.float32)
    v=(u*a).to(UPD).to(tl.float32)
    delta=tl.load(A+row//T).to(tl.float32)
    q=tl.maximum(_native_sum(h*h,D,N*2),1.e-12)
    radial=h*tl.div_rn(_native_sum(h*v,D,N*2),q)
    y=h+(v+delta*(v-radial)).to(UPD).to(tl.float32)
    inv=tl.rsqrt(_native_sum(y*y,D,N*2)*(1./D)+EPS)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    z=(y*inv)*w
    tl.store(Y+rb*D+c,y,c<D)
    tl.store(Z+rb*D+c,z,c<D)
    tl.store(I+rb,inv)


@triton.jit
def _backward(H,U,L,A,W,Y,I,GY,GZ,DH,DU,DL,DA,
              D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,C:tl.constexpr,UPD:tl.constexpr,
              HAS_GY:tl.constexpr,HAS_GZ:tl.constexpr):
    row=tl.program_id(0)
    c=tl.arange(0,C)
    u=tl.load(U+row*D+c,c<D,0).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    da=tl.full((),0,tl.float32)
    for branch in tl.range(0,2,loop_unroll_factor=1):
        rb=row*2+branch
        h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
        g=tl.full((C,),0,tl.float32)
        if HAS_GY:
            g=tl.load(GY+rb*D+c,c<D,0).to(tl.float32)
        if HAS_GZ:
            y=tl.load(Y+rb*D+c,c<D,0).to(tl.float32)
            gz=tl.load(GZ+rb*D+c,c<D,0).to(tl.float32)
            w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
            inv=tl.load(I+rb)
            gw=gz*w
            dot=_native_sum(gw*y,D,N*2)
            g=g+gw*inv
            scale=((dot*(-.5))*((inv*inv)*inv))*(1./D)
            g=g+scale*(2*y)
        l=tl.load(L+rb)
        s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
        a=(2*s).to(l.dtype).to(tl.float32)
        v=(u*a).to(UPD).to(tl.float32)
        gi=g.to(UPD).to(tl.float32)
        delta=tl.load(A+row//T).to(tl.float32)
        hh=_native_sum(h*h,D,N*2)
        q=tl.maximum(hh,1.e-12)
        hv=tl.div_rn(_native_sum(h*v,D,N*2),q)
        neg=-(gi*delta)
        dot=_native_sum(neg*h,D,N*2)
        ds=tl.div_rn(dot,q)
        dq=(-dot)*tl.div_rn(hv,q)
        dh=((g+neg*hv)+ds*v)+tl.where(hh>=1.e-12,dq,0)*(2*h)
        dv=((gi+gi*delta)+ds*h).to(UPD).to(tl.float32)
        da+=tl.sum(gi*(v-h*hv),0)
        du+=(a*dv).to(UPD).to(tl.float32)
        dl=tl.sum((dv*u).to(UPD).to(tl.float32),0).to(l.dtype).to(tl.float32)
        dl=(2*dl).to(l.dtype).to(tl.float32)
        om=(1-s).to(l.dtype).to(tl.float32)
        dl=(dl*om).to(l.dtype).to(tl.float32)*s
        tl.store(DH+rb*D+c,dh,c<D)
        tl.store(DL+rb,dl)
    tl.store(DU+row*D+c,du,c<D)
    tl.store(DA+row,da)


@torch.library.triton_op('lakonlab::e8_write_and_norm',mutates_args={})
def _write_and_norm(h:torch.Tensor,u:torch.Tensor,logits:torch.Tensor,
                    delta:torch.Tensor,gain:torch.Tensor,eps:float
                    )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    h,u,logits,delta,gain=(x.contiguous() for x in (h,u,logits,delta,gain))
    d=u.shape[-1]
    rows=u.numel()//d
    y,z=torch.empty_like(h),torch.empty_like(h)
    inv=torch.empty(h.numel()//d,device=h.device,dtype=torch.float32)
    upd={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}[torch.promote_types(u.dtype,logits.dtype)]
    torch.library.wrap_triton(_forward)[(rows*2,)](
        h,u,logits,delta,gain,y,z,inv,d,u.shape[-2],rows,eps,
        triton.next_power_of_2(d),upd,num_warps=4,enable_fp_fusion=False)
    return y,z,inv


@torch.library.triton_op('lakonlab::e8_write_and_norm_backward',mutates_args={})
def _write_and_norm_backward(h:torch.Tensor,u:torch.Tensor,logits:torch.Tensor,
                             delta:torch.Tensor,gain:torch.Tensor,y:torch.Tensor,
                             inv:torch.Tensor,gy:torch.Tensor,gz:torch.Tensor,
                             has_gy:bool,has_gz:bool
                             )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    h,u,logits,delta,gain,y,gy,gz=(x.contiguous() for x in (h,u,logits,delta,gain,y,gy,gz))
    d=u.shape[-1]
    rows=u.numel()//d
    dh,du,dl=torch.empty_like(h),torch.empty_like(u),torch.empty_like(logits)
    da=torch.empty(u.shape[:-1],device=h.device,dtype=torch.float32)
    upd={torch.float32:tl.float32,torch.bfloat16:tl.bfloat16}[torch.promote_types(u.dtype,logits.dtype)]
    torch.library.wrap_triton(_backward)[(rows,)](
        h,u,logits,delta,gain,y,inv,gy,gz,dh,du,dl,da,
        d,u.shape[-2],rows,triton.next_power_of_2(d),upd,has_gy,has_gz,
        num_warps=4,enable_fp_fusion=False)
    if has_gz:
        partial=torch.empty((triton.cdiv(rows,32),2*d),device=h.device,dtype=torch.float32)
        torch.library.wrap_triton(_norm_dw)[(triton.cdiv(rows,32),2,triton.cdiv(d,128))](
            y,inv,gz,partial,rows,d,32,128,enable_fp_fusion=False)
        dw=partial.sum(0).reshape_as(gain)
    else:
        dw=torch.zeros_like(gain)
    return dh,du,dl,da.sum(-1,keepdim=True).to(delta.dtype),dw


def _setup(ctx,inputs,output):
    h,u,logits,delta,gain,eps=inputs
    ctx.save_for_backward(h,u,logits,delta,gain,output[0],output[2])
    ctx.mark_non_differentiable(output[2])
    ctx.set_materialize_grads(False)


def _grad(ctx,gy,gz,unused_inv):
    h,u,l,a,w,y,inv=ctx.saved_tensors
    gradients=_write_and_norm_backward(h,u,l,a,w,y,inv,y if gy is None else gy,
                                      y if gz is None else gz,gy is not None,gz is not None)
    return (*gradients[:4],None if gz is None else gradients[4],None)


_write_and_norm.register_autograd(_grad,setup_context=_setup)


def write_and_norm(h,u,logits,delta,gain,eps=1e-6):
    """Return FP32 ``(new_h, normalized)``; preserve both consumer gradients."""
    if h.dtype!=torch.float32 or gain.dtype!=torch.float32 or not h.is_cuda:
        raise ValueError('FP32 CUDA carrier and FP32 gain are required')
    if h.ndim!=3 or u.ndim!=3 or h.shape!=(*u.shape[:-1],2*u.shape[-1]):
        raise ValueError('expected h[B,T,2D], u[B,T,D]')
    if logits.shape!=(*u.shape[:-1],2) or delta.shape!=(u.shape[0],1) or gain.shape!=(2,u.shape[-1]):
        raise ValueError('expected logits[B,T,2], delta[B,1], gain[2,D]')
    if any(x.dtype not in (torch.float32,torch.bfloat16) for x in (u,logits,delta)):
        raise ValueError('only FP32/BF16 update, logits and delta are supported')
    y,z,_=_write_and_norm(h,u,logits,delta,gain,eps)
    return y,z
