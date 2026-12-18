"""Forward-only E8 experiment preserving the native D768 reduction order.

No production dispatch or autograd is registered. Diagnostics optionally expose
the FP32 calibrated read/modulation and their row statistics before BF16 cast.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _native_mod_output_kernel(X,W,I,L,S,H,O,N:tl.constexpr,T:tl.constexpr,D:tl.constexpr,
                              MULT:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr):
    """Production-shaped entry: one output pointer, no debug/empty outputs."""
    row=tl.program_id(0);c=tl.arange(0,C);off=row*2*D+c
    n0=libdevice.mul_rn(libdevice.mul_rn(
        tl.load(X+off,c<D,0).to(tl.float32),tl.load(I+row*2)),
        tl.load(W+c,c<D,0).to(tl.float32))
    n1=libdevice.mul_rn(libdevice.mul_rn(
        tl.load(X+off+D,c<D,0).to(tl.float32),tl.load(I+row*2+1)),
        tl.load(W+D+c,c<D,0).to(tl.float32))
    l0=tl.load(L+off,c<D,0);l1=tl.load(L+off+D,c<D,0)
    s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
    s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=(MULT*s0).to(l0.dtype).to(tl.float32)
    a1=(MULT*s1).to(l1.dtype).to(tl.float32)
    mixed=libdevice.mul_rn(.5,libdevice.add_rn(libdevice.mul_rn(a0,n0),libdevice.mul_rn(a1,n1)))
    base=libdevice.mul_rn(.5,libdevice.add_rn(n0,n1))
    mm=libdevice.mul_rn(_native_sum(libdevice.mul_rn(mixed,mixed),D,N),1./D)
    rr=libdevice.mul_rn(_native_sum(libdevice.mul_rn(base,base),D,N),1./D)
    am=libdevice.sqrt_rn(tl.maximum(mm,EPS*EPS));ar=libdevice.sqrt_rn(tl.maximum(rr,EPS*EPS))
    read=libdevice.mul_rn(mixed,tl.div_rn(ar,tl.maximum(am,EPS)))
    scale=tl.load(S+(row//T)*D+c,c<D,0)
    shift=tl.load(H+(row//T)*D+c,c<D,0).to(tl.float32)
    factor=(1+scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    out=libdevice.add_rn(libdevice.mul_rn(read,factor),shift)
    tl.store(O+row*D+c,out,c<D)


@torch.library.triton_op('lakonlab::e8_native_modulated_output_v4',mutates_args={})
def native_modulated_output(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
        mult:float=2.,eps:float=1e-6)->torch.Tensor:
    """Single BF16/FP32 output ABI for enclosing production autograd graphs."""
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires x[B,T,1536], gain[2,768]')
    b,t,_=x.shape
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)) or logits.shape!=x.shape:
        raise ValueError('requires FP32 carrier/gain/inv and same-shape logits')
    x,gain,inv,logits,scale,shift=(v.contiguous() for v in (x,gain,inv,logits,scale,shift))
    out=torch.empty((b,t,768),device=x.device,dtype=logits.dtype)
    torch.library.wrap_triton(_native_mod_output_kernel)[(b*t,)](
        x,gain,inv,logits,scale,shift,out,b*t,t,768,mult,eps,1024,
        num_warps=4,enable_fp_fusion=False)
    return out


@triton.jit
def _native_mod_forward(X,W,I,L,S,H,O,READ,RAW,STATS,MIXED,BASE,
                        N:tl.constexpr,T:tl.constexpr,D:tl.constexpr,MULT:tl.constexpr,
                        EPS:tl.constexpr,C:tl.constexpr,VARIANT:tl.constexpr,DEBUG:tl.constexpr,
                        WITH_MODULATION:tl.constexpr):
    row=tl.program_id(0);c=tl.arange(0,C);off=row*2*D+c
    n0=tl.load(X+off,c<D,0).to(tl.float32)*tl.load(I+row*2)
    n1=tl.load(X+off+D,c<D,0).to(tl.float32)*tl.load(I+row*2+1)
    n0=n0*tl.load(W+c,c<D,0).to(tl.float32)
    n1=n1*tl.load(W+D+c,c<D,0).to(tl.float32)
    l0=tl.load(L+off,c<D,0);l1=tl.load(L+off+D,c<D,0)
    s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
    s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=(MULT*s0).to(l0.dtype).to(tl.float32)
    a1=(MULT*s1).to(l1.dtype).to(tl.float32)
    mixed=.5*(a0*n0+a1*n1);reference=.5*(n0+n1)
    if VARIANT>=3:
        n0=libdevice.mul_rn(libdevice.mul_rn(
            tl.load(X+off,c<D,0).to(tl.float32),tl.load(I+row*2)),
            tl.load(W+c,c<D,0).to(tl.float32))
        n1=libdevice.mul_rn(libdevice.mul_rn(
            tl.load(X+off+D,c<D,0).to(tl.float32),tl.load(I+row*2+1)),
            tl.load(W+D+c,c<D,0).to(tl.float32))
        mixed=libdevice.mul_rn(.5,libdevice.add_rn(libdevice.mul_rn(a0,n0),libdevice.mul_rn(a1,n1)))
        reference=libdevice.mul_rn(.5,libdevice.add_rn(n0,n1))
    if VARIANT>=3:
        mm=libdevice.mul_rn(_native_sum(libdevice.mul_rn(mixed,mixed),D,N),1./D)
        rr=libdevice.mul_rn(_native_sum(libdevice.mul_rn(reference,reference),D,N),1./D)
    elif VARIANT==0:
        mm=tl.sum(mixed*mixed,0)*(1./D)
        rr=tl.sum(reference*reference,0)*(1./D)
    else:
        mm=_native_sum(mixed*mixed,D,N)*(1./D)
        rr=_native_sum(reference*reference,D,N)*(1./D)
    if VARIANT>=2:
        am=libdevice.sqrt_rn(tl.maximum(mm,EPS*EPS))
        ar=libdevice.sqrt_rn(tl.maximum(rr,EPS*EPS))
        ratio=tl.div_rn(ar,tl.maximum(am,EPS))
    else:
        am=tl.sqrt(tl.maximum(mm,EPS*EPS))
        ar=tl.sqrt(tl.maximum(rr,EPS*EPS))
        ratio=ar/tl.maximum(am,EPS)
    read=mixed*ratio
    if VARIANT>=3:read=libdevice.mul_rn(mixed,ratio)
    raw=read
    if WITH_MODULATION:
        scale=tl.load(S+(row//T)*D+c,c<D,0)
        shift=tl.load(H+(row//T)*D+c,c<D,0).to(tl.float32)
        factor=(1+scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
        raw=read*factor+shift
        if VARIANT>=3:raw=libdevice.add_rn(libdevice.mul_rn(read,factor),shift)
    tl.store(O+row*D+c,raw,c<D)
    if DEBUG:
        tl.store(MIXED+row*D+c,mixed,c<D)
        tl.store(BASE+row*D+c,reference,c<D)
        tl.store(READ+row*D+c,read,c<D)
        tl.store(RAW+row*D+c,raw,c<D)
        tl.store(STATS+row*5,mm);tl.store(STATS+row*5+1,rr)
        tl.store(STATS+row*5+2,am);tl.store(STATS+row*5+3,ar)
        tl.store(STATS+row*5+4,ratio)


@torch.library.triton_op('lakonlab::e8_native_modulated_forward_v4',mutates_args={})
def native_modulated_forward(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
        mult:float=2.,eps:float=1e-6,variant:int=2,debug:bool=False
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    if x.ndim!=3 or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('standalone experiment requires x[B,T,1536], gain[2,768]')
    b,t,_=x.shape;d=768
    if x.dtype!=torch.float32 or gain.dtype!=torch.float32 or inv.dtype!=torch.float32:
        raise ValueError('FP32 carrier/gain/inverse RMS are required')
    if logits.shape!=x.shape or scale.shape!=(b,d) or shift.shape!=(b,d):
        raise ValueError('invalid logits or modulation shape')
    x,gain,inv,logits,scale,shift=(v.contiguous() for v in (x,gain,inv,logits,scale,shift))
    if not debug and variant==3:
        out=native_modulated_output(x,gain,inv,logits,scale,shift,mult,eps)
        return out,*(x.new_empty((0,)) for _ in range(5))
    out=torch.empty((b,t,d),device=x.device,dtype=logits.dtype)
    read=torch.empty_like(out,dtype=torch.float32) if debug else x.new_empty((0,))
    raw=torch.empty_like(read)
    mixed=torch.empty_like(read);base=torch.empty_like(read)
    stats=x.new_empty((b*t,5)) if debug else x.new_empty((0,))
    torch.library.wrap_triton(_native_mod_forward)[(b*t,)](
        x,gain,inv,logits,scale,shift,out,read,raw,stats,mixed,base,b*t,t,d,mult,eps,1024,variant,debug,True,
        num_warps=4,enable_fp_fusion=False)
    return out,read,raw,stats,mixed,base


@torch.library.triton_op('lakonlab::e8_native_read_forward_v4',mutates_args={})
def native_read_forward(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        logits:torch.Tensor,mult:float=2.,eps:float=1e-6)->torch.Tensor:
    """Return only the FP32 calibrated read, with no modulation/cache outputs."""
    if x.ndim<2 or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires two D768 branches')
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)) or logits.shape!=x.shape:
        raise ValueError('requires FP32 carrier/gain/inv and same-shape logits')
    x,gain,inv,logits=(z.contiguous() for z in (x,gain,inv,logits))
    rows=x.numel()//1536;out=x.new_empty((*x.shape[:-1],768))
    # All unused debug/modulation pointers alias OUT and are compile-time dead.
    torch.library.wrap_triton(_native_mod_forward)[(rows,)](
        x,gain,inv,logits,out,out,out,out,out,out,out,out,
        rows,1,768,mult,eps,1024,3,False,False,
        num_warps=4,enable_fp_fusion=False)
    return out
