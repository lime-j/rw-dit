"""Opt-in D768 E8 primitives for K=4/6/8, with native BF16 boundaries.

Port of the v46 native-reduction/LUT math, not its K2-only CuTe pipeline.
GEMMs remain PyTorch. No parameters or mutable training state are cached.
Opaque first-order VJPs prevent Inductor from removing BF16 round boundaries.
"""
import threading
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as lib
from .e8_write_readnorm import _native_sum
from .e8_native_writer_backward_v4 import _native_bf16_sum

_TABLES = {}
_LOCK = threading.Lock()


def _table(device):
    device = torch.device(device)
    with torch.cuda.device(device), _LOCK:
        index = torch.cuda.current_device()
        if index not in _TABLES:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Initialize E8 sigmoid table before CUDA graph capture')
            bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
            _TABLES[index] = bits.view(torch.bfloat16).sigmoid()
            torch.cuda.current_stream().synchronize()
        return _TABLES[index]


@triton.jit
def _sigmoid(l, LUT):
    if l.dtype == tl.bfloat16:
        return tl.load(LUT+l.to(tl.uint16, bitcast=True).to(tl.int32)).to(tl.float32)
    return lib.div_rn(1., 1.+lib.exp(-l.to(tl.float32)))


@triton.jit
def _norm(X,W,Y,I,G,DX,P,K:tl.constexpr,D:tl.constexpr,N:tl.constexpr,
          EPS:tl.constexpr,BACK:tl.constexpr,C:tl.constexpr):
    rb=tl.program_id(0); c=tl.arange(0,C)
    x=tl.load(X+rb*D+c,c<D,0); w=tl.load(W+(rb%K)*D+c,c<D,0)
    if not BACK:
        inv=tl.rsqrt(lib.add_rn(lib.mul_rn(_native_sum(lib.mul_rn(x,x),D,N*K),1./D),EPS))
        tl.store(Y+rb*D+c,lib.mul_rn(lib.mul_rn(x,inv),w),c<D);tl.store(I+rb,inv)
    else:
        inv=tl.load(I+rb); g=tl.load(G+rb*D+c,c<D,0); gw=lib.mul_rn(g,w)
        dot=_native_sum(lib.mul_rn(gw,x),D,N*K)
        factor=lib.mul_rn(lib.mul_rn(lib.mul_rn(dot,-.5),lib.mul_rn(lib.mul_rn(inv,inv),inv)),1./D)
        tl.store(DX+rb*D+c,lib.add_rn(lib.mul_rn(gw,inv),lib.mul_rn(factor,lib.mul_rn(2.,x))),c<D)


@triton.jit
def _norm_dw(X,I,G,P,N:tl.constexpr,K:tl.constexpr,D:tl.constexpr,R:tl.constexpr,C:tl.constexpr):
    group=tl.program_id(0); branch=tl.program_id(1)
    r=group*R+tl.arange(0,R); c=tl.program_id(2)*C+tl.arange(0,C)
    off=(r[:,None]*K+branch)*D+c[None,:];mask=(r[:,None]<N)&(c[None,:]<D)
    x=tl.load(X+off,mask,0);g=tl.load(G+off,mask,0);inv=tl.load(I+r*K+branch,r<N,0)
    dw=tl.sum((x*inv[:,None])*g,0)
    tl.store(P+(group*K+branch)*D+c,dw,c<D)


def _check(x,k):
    if not x.is_cuda or x.dtype!=torch.float32 or x.ndim!=3 or x.shape[-1]!=k*768 or k not in (2,4,6,8):
        raise ValueError('multistream v47 requires CUDA FP32 x[B,T,K*768], K=2/4/6/8')


@torch.library.custom_op('lakonlab::e8_multi_norm_v47', mutates_args=())
def multi_norm(x:torch.Tensor,w:torch.Tensor,eps:float)->tuple[torch.Tensor,torch.Tensor]:
    k,d=w.shape;_check(x,k);x,w=x.contiguous(),w.contiguous();n=x.numel()//(k*d)
    y=torch.empty_like(x);inv=x.new_empty(n*k)
    with torch.cuda.device(x.device):
        _norm[(n*k,)](x,w,y,inv,y,y,y,k,d,n,eps,False,1024,enable_fp_fusion=False)
    return y,inv

@multi_norm.register_fake
def _(x,w,eps):return torch.empty_like(x),x.new_empty(x.numel()//w.shape[1])

@torch.library.custom_op('lakonlab::e8_multi_norm_bwd_v47', mutates_args=())
def _norm_bwd(x:torch.Tensor,w:torch.Tensor,inv:torch.Tensor,g:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    k,d=w.shape;n=x.numel()//(k*d);x,w,g=x.contiguous(),w.contiguous(),g.contiguous()
    dx=torch.empty_like(x);p=x.new_empty((triton.cdiv(n,32),k,d))
    with torch.cuda.device(x.device):
        _norm[(n*k,)](x,w,dx,inv,g,dx,p,k,d,n,0.,True,1024,enable_fp_fusion=False)
        _norm_dw[(triton.cdiv(n,32),k,triton.cdiv(d,128))](x,inv,g,p,n,k,d,32,128,enable_fp_fusion=False)
        dw=p.sum(0)
    return dx,dw

@_norm_bwd.register_fake
def _(x,w,inv,g):return torch.empty_like(x),torch.empty_like(w)

def _norm_setup(ctx,inputs,output):
    ctx.save_for_backward(inputs[0],inputs[1],output[1]);ctx.mark_non_differentiable(output[1])
def _norm_grad(ctx,g,unused):return (*_norm_bwd(*ctx.saved_tensors,g),None)
multi_norm.register_autograd(_norm_grad,setup_context=_norm_setup)


@triton.jit
def _load_normalized(N,W,I,row,b,c,K:tl.constexpr,D:tl.constexpr,REBUILD:tl.constexpr):
    off=(row*K+b)*D+c
    value=tl.load(N+off,c<D,0)
    if REBUILD:
        inv=tl.load(I+row*K+b);gain=tl.load(W+b*D+c,c<D,0)
        value=lib.mul_rn(lib.mul_rn(value,inv),gain)
    return value


@triton.jit
def _read(N,L,LUT,O,G,DN,DL,K:tl.constexpr,D:tl.constexpr,ROWS:tl.constexpr,
          MULT:tl.constexpr,EPS:tl.constexpr,BACK:tl.constexpr,C:tl.constexpr,DB=None,HAS_DB:tl.constexpr=False,W=None,I=None,REBUILD:tl.constexpr=False,S=None,H=None,DS=None,T:tl.constexpr=0,MOD:tl.constexpr=False):
    row=tl.program_id(0);c=tl.arange(0,C)
    m=tl.full((C,),0,tl.float32);r=tl.full((C,),0,tl.float32)
    # ATen's strided branch reduction uses four interleaved accumulators.
    for lane in tl.static_range(4):
        pm=tl.full((C,),0,tl.float32);pr=tl.full((C,),0,tl.float32)
        for b in tl.static_range(lane,K,4):
            off=(row*K+b)*D+c;n=_load_normalized(N,W,I,row,b,c,K,D,REBUILD);l=tl.load(L+off,c<D,0)
            s=_sigmoid(l,LUT);a=lib.mul_rn(MULT,s).to(l.dtype).to(tl.float32)
            pm=lib.add_rn(pm,lib.mul_rn(a,n));pr=lib.add_rn(pr,n)
        m=lib.add_rn(m,pm);r=lib.add_rn(r,pr)
    m=lib.mul_rn(m,1./K);r=lib.mul_rn(r,1./K)
    mm=lib.mul_rn(_native_sum(lib.mul_rn(m,m),D,ROWS),1./D);rr=lib.mul_rn(_native_sum(lib.mul_rn(r,r),D,ROWS),1./D)
    am=lib.sqrt_rn(tl.maximum(mm,EPS*EPS));ar=lib.sqrt_rn(tl.maximum(rr,EPS*EPS))
    denom=tl.maximum(am,EPS);ratio=lib.div_rn(ar,denom)
    value=lib.mul_rn(m,ratio)
    if MOD:
        scale=tl.load(S+(row//T)*D+c,c<D,0)
        factor=lib.add_rn(1.,scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    if not BACK:
        if MOD:
            shift=tl.load(H+(row//T)*D+c,c<D,0).to(tl.float32)
            value=lib.add_rn(lib.mul_rn(value,factor),shift)
        tl.store(O+row*D+c,value,c<D)
    else:
        g=tl.load(G+row*D+c,c<D,0).to(tl.float32)
        if MOD:
            tl.store(DS+row*D+c,lib.mul_rn(g,value),c<D)
            g=lib.mul_rn(g,factor)
        dot=_native_sum(lib.mul_rn(g,m),D,ROWS)
        gam=tl.where(am>=EPS,lib.mul_rn(-dot,lib.div_rn(ratio,denom)),0.)
        gar=lib.div_rn(dot,denom)
        gmm=tl.where(mm>=EPS*EPS,lib.div_rn(gam,lib.mul_rn(am,2.)),0.)
        grr=tl.where(rr>=EPS*EPS,lib.div_rn(gar,lib.mul_rn(ar,2.)),0.)
        dm=lib.mul_rn(lib.add_rn(lib.mul_rn(g,ratio),lib.mul_rn(lib.mul_rn(gmm,1./D),lib.mul_rn(m,2.))),1./K)
        dr=lib.mul_rn(lib.mul_rn(lib.mul_rn(grr,1./D),lib.mul_rn(r,2.)),1./K)
        for b in tl.static_range(K):
            off=(row*K+b)*D+c;n=_load_normalized(N,W,I,row,b,c,K,D,REBUILD);l=tl.load(L+off,c<D,0)
            s=_sigmoid(l,LUT);a=lib.mul_rn(MULT,s).to(l.dtype).to(tl.float32)
            ds=lib.mul_rn(dm,n).to(l.dtype).to(tl.float32)
            ds=lib.mul_rn(MULT,ds).to(l.dtype).to(tl.float32)
            om=lib.sub_rn(1.,s).to(l.dtype).to(tl.float32)
            dl=lib.mul_rn(lib.mul_rn(ds,om).to(l.dtype).to(tl.float32),s)
            dn=dr
            if HAS_DB:dn=lib.add_rn(tl.load(DB+off,c<D,0).to(tl.float32),dn)
            dn=lib.add_rn(dn,lib.mul_rn(dm,a))
            tl.store(DN+off,dn,c<D);tl.store(DL+off,dl,c<D)

@torch.library.custom_op('lakonlab::e8_multi_read_v47',mutates_args=())
def multi_read(n:torch.Tensor,l:torch.Tensor,k:int,mult:float,eps:float)->torch.Tensor:
    _check(n,k);n,l=n.contiguous(),l.contiguous();d=768;rows=n.numel()//(k*d)
    out=n.new_empty((*n.shape[:-1],d))
    with torch.cuda.device(n.device):
        _read[(rows,)](n,l,_table(n.device),out,out,n,l,k,d,rows,mult,eps,False,1024,enable_fp_fusion=False)
    return out

@multi_read.register_fake
def _(n,l,k,mult,eps):return n.new_empty((*n.shape[:-1],n.shape[-1]//k))

@torch.library.custom_op('lakonlab::e8_multi_read_bwd_v47',mutates_args=())
def _read_bwd(n:torch.Tensor,l:torch.Tensor,g:torch.Tensor,k:int,mult:float,eps:float)->tuple[torch.Tensor,torch.Tensor]:
    n,l,g=n.contiguous(),l.contiguous(),g.contiguous();rows=g.numel()//768;dn=torch.empty_like(n);dl=torch.empty_like(l)
    with torch.cuda.device(n.device):
        _read[(rows,)](n,l,_table(n.device),g,g,dn,dl,k,768,rows,mult,eps,True,1024,enable_fp_fusion=False)
    return dn,dl

@_read_bwd.register_fake
def _(n,l,g,k,mult,eps):return torch.empty_like(n),torch.empty_like(l)
def _read_setup(ctx,inputs,output):ctx.save_for_backward(*inputs[:2]);ctx.opts=inputs[2:]
def _read_grad(ctx,g):return (*_read_bwd(*ctx.saved_tensors,g,*ctx.opts),None,None,None)
multi_read.register_autograd(_read_grad,setup_context=_read_setup)


@triton.jit
def _writer(H,U,L,A,LUT,O,G,DH,DU,DL,DA,K:tl.constexpr,D:tl.constexpr,T:tl.constexpr,
            ROWS:tl.constexpr,UPD:tl.constexpr,BACK:tl.constexpr,C:tl.constexpr,PARALLEL:tl.constexpr=False):
    pid=tl.program_id(0)
    row=pid if BACK or not PARALLEL else pid//K
    c=tl.arange(0,C)
    u=tl.load(U+row*D+c,c<D,0).to(tl.float32);delta=tl.load(A+row//T).to(tl.float32)
    du=tl.full((C,),0,tl.float32)
    da=tl.full((C,),0,tl.float32)
    for branch in tl.static_range(K if BACK or not PARALLEL else 1):
        b=branch if BACK or not PARALLEL else pid%K
        rb=row*K+b;off=rb*D+c
        h=tl.load(H+off,c<D,0);l=tl.load(L+rb);s=_sigmoid(l,LUT)
        a=lib.mul_rn(2.,s).to(l.dtype).to(tl.float32);v=lib.mul_rn(u,a).to(UPD).to(tl.float32)
        hh=_native_sum(lib.mul_rn(h,h),D,ROWS*K);denom=tl.maximum(hh,1.e-12)
        ratio=lib.div_rn(_native_sum(lib.mul_rn(h,v),D,ROWS*K),denom)
        radial=lib.mul_rn(h,ratio);part=lib.sub_rn(v,radial)
        if not BACK:tl.store(O+off,lib.add_rn(h,lib.add_rn(v,lib.mul_rn(delta,part)).to(UPD).to(tl.float32)),c<D)
        else:
            g=tl.load(G+off,c<D,0);gi=g.to(UPD).to(tl.float32)
            gpart=lib.mul_rn(gi,delta);gradial=-gpart;gratio=_native_sum(lib.mul_rn(gradial,h),D,ROWS*K)
            gdot=lib.div_rn(gratio,denom);gdenom=lib.mul_rn(-gratio,lib.div_rn(ratio,denom))
            gh=lib.add_rn(lib.add_rn(lib.add_rn(g,lib.mul_rn(gradial,ratio)),lib.mul_rn(tl.where(hh>=1.e-12,gdenom,0.),lib.mul_rn(2.,h))),lib.mul_rn(gdot,v))
            gv=lib.add_rn(lib.add_rn(gi,gpart),lib.mul_rn(gdot,h)).to(UPD).to(tl.float32)
            du=lib.add_rn(du,lib.mul_rn(a,gv).to(U.dtype.element_ty).to(tl.float32))
            prod=lib.mul_rn(gv,u).to(UPD).to(tl.float32)
            if UPD==tl.bfloat16:gl=_native_bf16_sum(prod).to(l.dtype).to(tl.float32)
            else:gl=_native_sum(prod,D,ROWS*K).to(l.dtype).to(tl.float32)
            gl=lib.mul_rn(2.,gl).to(l.dtype).to(tl.float32);om=lib.sub_rn(1.,s).to(l.dtype).to(tl.float32)
            gl=lib.mul_rn(lib.mul_rn(gl,om).to(l.dtype).to(tl.float32),s)
            tl.store(DH+off,gh,c<D);tl.store(DL+rb,gl)
            da=lib.add_rn(da,lib.mul_rn(gi,part))
    if BACK:
        tl.store(DU+row*D+c,du,c<D);tl.store(DA+row*D+c,da,c<D)

@torch.library.custom_op('lakonlab::e8_multi_write_v47',mutates_args=())
def multi_write(h:torch.Tensor,u:torch.Tensor,l:torch.Tensor,a:torch.Tensor)->torch.Tensor:
    k=l.shape[-1];_check(h,k);h,u,l,a=[z.contiguous() for z in (h,u,l,a)]
    out=torch.empty_like(h);rows=u.numel()//768;typ=tl.bfloat16 if torch.promote_types(u.dtype,l.dtype)==torch.bfloat16 else tl.float32
    with torch.cuda.device(h.device):
        _writer[(rows*k,)](h,u,l,a,_table(h.device),out,out,out,u,l,u,k,768,h.shape[1],rows,typ,False,1024,True,enable_fp_fusion=False)
    return out

@multi_write.register_fake
def _(h,u,l,a):return torch.empty_like(h)

@torch.library.custom_op('lakonlab::e8_multi_write_bwd_v47',mutates_args=())
def _write_bwd(h:torch.Tensor,u:torch.Tensor,l:torch.Tensor,a:torch.Tensor,g:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    h,u,l,a,g=[z.contiguous() for z in (h,u,l,a,g)];k=l.shape[-1];rows=u.numel()//768
    dh,du,dl=[torch.empty_like(z) for z in (h,u,l)];da=torch.empty_like(u,dtype=torch.float32)
    typ=tl.bfloat16 if torch.promote_types(u.dtype,l.dtype)==torch.bfloat16 else tl.float32
    with torch.cuda.device(h.device):
        _writer[(rows,)](h,u,l,a,_table(h.device),g,g,dh,du,dl,da,k,768,h.shape[1],rows,typ,True,1024,enable_fp_fusion=False)
        delta_grad=da.sum((1,2)).view_as(a).to(a.dtype)
    return dh,du,dl,delta_grad

@_write_bwd.register_fake
def _(h,u,l,a,g):return tuple(torch.empty_like(z) for z in (h,u,l,a))
def _write_setup(ctx,inputs,output):ctx.save_for_backward(*inputs)
def _write_grad(ctx,g):return _write_bwd(*ctx.saved_tensors,g)
multi_write.register_autograd(_write_grad,setup_context=_write_setup)



@torch.library.custom_op('lakonlab::e8_multi_project_read_fwd_fused_mod_v47',mutates_args=())
def _project_fwd(x:torch.Tensor,w:torch.Tensor,wd:torch.Tensor,wu:torch.Tensor,ww:torch.Tensor,
                 scale:torch.Tensor,shift:torch.Tensor,low:bool,mult:float,eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    k=w.shape[0]
    with torch.cuda.device(x.device),torch.autocast('cuda',enabled=False):
        _check(x,k)
        x,w=x.contiguous(),w.contiguous()
        dtype=torch.bfloat16 if low else torch.float32
        nc=torch.empty_like(x,dtype=dtype);inv=x.new_empty(x.numel()//768)
        rows=x.shape[0]*x.shape[1]
        _norm[(rows*k,)](x,w,nc,inv,x,x,x,k,768,rows,eps,False,1024,enable_fp_fusion=False)
        pre=torch.nn.functional.linear(nc,wd.to(dtype))/k
        hidden=torch.nn.functional.silu(pre);logits=torch.nn.functional.linear(hidden,wu.to(dtype))
        out=x.new_empty((*x.shape[:2],768))
        scale,shift=scale.contiguous(),shift.contiguous()
        _read[(rows,)](x,logits,_table(x.device),out,out,x,logits,k,768,rows,mult,eps,False,1024,
                       x,False,w,inv,True,scale,shift,out,x.shape[1],scale.numel()!=0,enable_fp_fusion=False)
        control=torch.nn.functional.linear(nc,ww.to(dtype))/k if ww.numel() else x.new_empty((*x.shape[:2],0),dtype=dtype)
    # Reconstruct FP32 normalization in reader registers; retain only the
    # GEMM input cast and row statistics, not a K*D FP32 activation cache.
    return out,control,x.new_empty(0),inv,pre,hidden,logits,nc

@_project_fwd.register_fake
def _(x,w,wd,wu,ww,scale,shift,low,mult,eps):
    b,t,_=x.shape;k,d=w.shape;dtype=torch.bfloat16 if low else x.dtype
    return (x.new_empty((b,t,d)),x.new_empty((b,t,ww.shape[0]),dtype=dtype),x.new_empty(0),x.new_empty(b*t*k),
            x.new_empty((b,t,wd.shape[0]),dtype=dtype),x.new_empty((b,t,wd.shape[0]),dtype=dtype),
            torch.empty_like(x,dtype=dtype),torch.empty_like(x,dtype=dtype))

@torch.library.custom_op('lakonlab::e8_multi_project_read_bwd_fused_mod_v47',mutates_args=())
def _project_bwd(x:torch.Tensor,w:torch.Tensor,wd:torch.Tensor,wu:torch.Tensor,ww:torch.Tensor,
                 scale:torch.Tensor,shift:torch.Tensor,raw:torch.Tensor,inv:torch.Tensor,pre:torch.Tensor,hidden:torch.Tensor,l:torch.Tensor,nc:torch.Tensor,
                 g:torch.Tensor,gc:torch.Tensor,mult:float,eps:float)->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    x,w=x.contiguous(),w.contiguous()
    k,d=w.shape;rows=x.shape[0]*x.shape[1];dtype=l.dtype
    with torch.cuda.device(x.device),torch.autocast('cuda',enabled=False):
        g=g.contiguous();has_writer=ww.numel()!=0
        scale,shift=scale.contiguous(),shift.contiguous()
        ds=torch.empty_like(g) if scale.numel() else g
        if has_writer:
            gc=(gc/k).reshape(rows,k)
            db=(gc@ww.to(dtype)).view_as(x)
        else:db=x
        prefix=torch.empty_like(x);dl=torch.empty_like(l)
        _read[(rows,)](x,l,_table(x.device),g,g,prefix,dl,k,d,rows,mult,eps,True,1024,db,has_writer,w,inv,True,
                       scale,shift,ds,x.shape[1],scale.numel()!=0,enable_fp_fusion=False)
        if scale.numel():gs=ds.sum(1).to(scale.dtype);gshift=g.sum(1).to(shift.dtype)
        else:gs=torch.empty_like(scale);gshift=torch.empty_like(shift)
        dl=dl.reshape(rows,k*d);hn=hidden.reshape(rows,-1);pn=pre.reshape(rows,-1);cn=nc.reshape(rows,k*d)
        gup=dl.T@hn
        gh=(dl@wu.to(dtype)).view_as(pre)
        gp=(torch.ops.aten.silu_backward(gh,pre)/k).reshape(rows,-1)
        gdown=gp.T@cn
        da=(gp@wd.to(dtype)).view_as(x)
        gn=prefix+da
        dx,dw=_norm_bwd(x,w,inv,gn)
        gwriter=(gc.T@cn).to(ww.dtype) if has_writer else torch.empty_like(ww)
    return dx,dw,gdown.to(wd.dtype),gup.to(wu.dtype),gwriter,gs,gshift

@_project_bwd.register_fake
def _(x,w,wd,wu,ww,scale,shift,raw,inv,pre,hidden,l,nc,g,gc,mult,eps):return tuple(torch.empty_like(z) for z in (x,w,wd,wu,ww,scale,shift))

def _project_setup(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:7],*output[2:]);ctx.mult,ctx.eps=inputs[-2:]
    ctx.mark_non_differentiable(*output[2:])

def _project_grad(ctx,g,gc,*unused):
    return (*_project_bwd(*ctx.saved_tensors,g,gc,ctx.mult,ctx.eps),None,None,None)
_project_fwd.register_autograd(_project_grad,setup_context=_project_setup)


def read(reader,x,scale=None,shift=None):
    """Shared native-order read/control VJP, including original sum ordering."""
    low=torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda')==torch.bfloat16
    ww=reader.block_inject_weight.weight if reader.use_combine else x.new_empty((0,x.shape[-1]))
    if scale is None:scale=x.new_empty(0);shift=x.new_empty(0)
    out,control,*_= _project_fwd(x,reader.norm_weight,reader.input_mix_weight_down.weight,
                                reader.input_mix_weight_up.weight,ww,scale,shift,low,reader.read_multiplier,reader.eps)
    return out,(x,control)


def write(reader,u,cache,time):
    x,control=cache
    low=torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda')==torch.bfloat16
    geometry=reader.update_geometry
    delta=_coefficient(time,geometry.control*getattr(geometry,'logit_scale',1.0),geometry.bias,low)
    return multi_write(x,u,control,delta)

@triton.jit
def _time_norm_dx(X,G,DX,D:tl.constexpr,B:tl.constexpr,C:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,C)
    x=tl.load(X+row*D+c,c<D,0).to(tl.float32)
    g=tl.load(G+row*D+c,c<D,0).to(tl.float32)
    inv=tl.rsqrt(lib.add_rn(lib.mul_rn(_native_sum(lib.mul_rn(x,x),D,B),1./D),1.1920928955078125e-7))
    dot=_native_sum(lib.mul_rn(g,x),D,B)
    factor=lib.mul_rn(lib.mul_rn(lib.mul_rn(dot,-.5),lib.mul_rn(lib.mul_rn(inv,inv),inv)),1./D)
    dx=lib.add_rn(lib.mul_rn(g,inv),lib.mul_rn(factor,lib.mul_rn(x,2.)))
    tl.store(DX+row*D+c,dx,c<D)


@torch.library.custom_op('lakonlab::e8_multi_coefficient_cached_v47',mutates_args=())
def _coefficient_cached(time:torch.Tensor,weight:torch.Tensor,bias:torch.Tensor,low:bool)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    with torch.cuda.device(time.device),torch.autocast('cuda',enabled=low,dtype=torch.bfloat16):
        normalized=torch.nn.functional.rms_norm(time.float(),(time.shape[-1],))
        z=torch.nn.functional.linear(normalized,weight.float(),bias.float()).tanh()
        return .25*z,normalized.to(z.dtype),z

@_coefficient_cached.register_fake
def _(time,weight,bias,low):
    dtype=torch.bfloat16 if low else torch.float32
    out=time.new_empty((*time.shape[:-1],1),dtype=dtype)
    return out,torch.empty_like(time,dtype=dtype),torch.empty_like(out)

@torch.library.custom_op('lakonlab::e8_multi_coefficient_cached_bwd_v47',mutates_args=())
def _coefficient_bwd(time:torch.Tensor,weight:torch.Tensor,bias:torch.Tensor,nc:torch.Tensor,z:torch.Tensor,g:torch.Tensor)->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    with torch.cuda.device(time.device),torch.autocast('cuda',enabled=False):
        gp=torch.ops.aten.tanh_backward(g*.25,z)
        gw=(gp.T@nc).to(weight.dtype);gb=gp.sum(0).to(bias.dtype)
        gn=gp@weight.to(z.dtype)
        gx=torch.empty_like(time)
        _time_norm_dx[(time.shape[0],)](time.contiguous(),gn,gx,768,time.shape[0],1024,enable_fp_fusion=False)
    return gx,gw,gb

@_coefficient_bwd.register_fake
def _(time,weight,bias,nc,z,g):return tuple(torch.empty_like(v) for v in (time,weight,bias))
def _coefficient_setup(ctx,inputs,output):
    ctx.save_for_backward(*inputs[:3],*output[1:]);ctx.mark_non_differentiable(*output[1:])
def _coefficient_grad(ctx,g,*unused):return (*_coefficient_bwd(*ctx.saved_tensors,g),None)
_coefficient_cached.register_autograd(_coefficient_grad,setup_context=_coefficient_setup)

def _coefficient(time,weight,bias,low):
    return _coefficient_cached(time,weight,bias,low)[0]
