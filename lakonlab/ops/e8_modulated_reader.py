"""Experimental fusion of E8 read with its existing AdaLN boundary.

No shared attention/MLP weights or equations change. FP32 residual/statistics,
BF16 projection/cast boundaries, and the original modulation are preserved.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from .gr_fast_backward import fast_norm_backward

@triton.jit
def _mod_forward(X, W, I, L, S, H, O, T: tl.constexpr, D: tl.constexpr, MULT: tl.constexpr,
                  MODE: tl.constexpr, EPS: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    c = tl.arange(0, C)
    off = row * 2 * D + c
    n0 = tl.load(X + off, c < D, 0).to(tl.float32) * tl.load(I + row * 2)
    n1 = tl.load(X + off + D, c < D, 0).to(tl.float32) * tl.load(I + row * 2 + 1)
    n0 *= tl.load(W + c, c < D, 0).to(tl.float32)
    n1 *= tl.load(W + D + c, c < D, 0).to(tl.float32)
    l0 = tl.load(L + off, c < D, 0)
    l1 = tl.load(L + off + D, c < D, 0)
    s0 = tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
    s1 = tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0 = (MULT * s0).to(l0.dtype).to(tl.float32)
    a1 = (MULT * s1).to(l1.dtype).to(tl.float32)
    m = 0.5 * (a0 * n0 + a1 * n1)
    if MODE != 0:
        r = 0.5 * (n0 + n1)
        am = tl.sqrt(tl.maximum(tl.sum(m * m, 0) / D, EPS * EPS))
        ar = tl.sqrt(tl.maximum(tl.sum(r * r, 0) / D, EPS * EPS))
        if MODE == 1:
            m = m * (ar / am)
        else:
            m = r * (am / ar)
    scale = tl.load(S + (row // T) * D + c, c < D, 0)
    shift = tl.load(H + (row // T) * D + c, c < D, 0).to(tl.float32)
    factor = (1 + scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    tl.store(O + row * D + c, m * factor + shift, c < D)


@triton.jit
def _mod_backward(X,W,I,L,S,G,DN,DL,DS,DH,T:tl.constexpr,P:tl.constexpr,R:tl.constexpr,D:tl.constexpr,MULT:tl.constexpr,
          MODE:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr):
    batch=tl.program_id(1)
    block=tl.program_id(0)
    token=block*R+tl.arange(0,R)
    row=(batch*T+token)[:,None]
    c=tl.arange(0,C)[None,:]
    mask=(token[:,None]<T)&(c<D)
    off=row*2*D+c
    n0=tl.load(X+off,mask,0).to(tl.float32)*tl.load(I+row*2,token[:,None]<T,0)
    n1=tl.load(X+off+D,mask,0).to(tl.float32)*tl.load(I+row*2+1,token[:,None]<T,0)
    n0*=tl.load(W+c,c<D,0).to(tl.float32)
    n1*=tl.load(W+D+c,c<D,0).to(tl.float32)
    l0=tl.load(L+off,mask,0)
    l1=tl.load(L+off+D,mask,0)
    s0=tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)
    s1=tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)
    a0=(MULT*s0).to(l0.dtype).to(tl.float32)
    a1=(MULT*s1).to(l1.dtype).to(tl.float32)
    m=.5*(a0*n0+a1*n1)
    r=.5*(n0+n1)
    g=tl.load(G+row*D+c,mask,0).to(tl.float32)
    scale=tl.load(S+batch*D+c,c<D,0)
    factor=(1+scale.to(tl.float32)).to(scale.dtype).to(tl.float32)
    original_g=g
    g=g*factor
    gm=g
    gr=tl.full((R,C),0,tl.float32)
    if MODE != 0:
        mm=tl.sum(m*m,1)[:,None]/D
        rr=tl.sum(r*r,1)[:,None]/D
        am=tl.sqrt(tl.maximum(mm,EPS*EPS))
        ar=tl.sqrt(tl.maximum(rr,EPS*EPS))
        if MODE == 1:
            dot=tl.sum(g*m,1)[:,None]/D
            gm=(ar/am)*(g-tl.where(mm>=EPS*EPS,m*dot/(am*am),0))
            gr=tl.where(rr>=EPS*EPS,r*dot/(am*ar),0)
        else:
            dot=tl.sum(g*r,1)[:,None]/D
            gr=(am/ar)*(g-tl.where(rr>=EPS*EPS,r*dot/(ar*ar),0))
            gm=tl.where(mm>=EPS*EPS,m*dot/(am*ar),0)
    calibrated=m
    if MODE == 1:
        calibrated=m*(ar/am)
    elif MODE == 2:
        calibrated=r*(am/ar)
    dc=tl.arange(0,C)
    partial=(batch*P+block)*D+dc
    tl.store(DS+partial,tl.sum(original_g*calibrated,0),dc<D)
    tl.store(DH+partial,tl.sum(original_g,0),dc<D)
    tl.store(DN+off,.5*(gm*a0+gr),mask)
    tl.store(DN+off+D,.5*(gm*a1+gr),mask)
    ds0=(.5*gm*n0).to(l0.dtype).to(tl.float32)
    ds1=(.5*gm*n1).to(l1.dtype).to(tl.float32)
    ds0=(MULT*ds0).to(l0.dtype).to(tl.float32)
    ds1=(MULT*ds1).to(l1.dtype).to(tl.float32)
    # Native sigmoid backward evaluates scalar_t (BF16) arithmetic at each
    # subtraction/multiply; its internal rounding differs from FP32 opmath.
    om0=(1-s0).to(l0.dtype).to(tl.float32)
    om1=(1-s1).to(l1.dtype).to(tl.float32)
    dl0=(ds0*om0).to(l0.dtype).to(tl.float32)*s0
    dl1=(ds1*om1).to(l1.dtype).to(tl.float32)*s1
    tl.store(DL+off,dl0,mask)
    tl.store(DL+off+D,dl1,mask)



@torch.library.triton_op('lakonlab::e8_modulated_forward', mutates_args={})
def _forward(x: torch.Tensor, gain: torch.Tensor, inv: torch.Tensor,
             logits: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
             mult: float, mode: int, eps: float) -> torch.Tensor:
    b,t,kd=x.shape
    d=kd//2
    out=torch.empty((b,t,d),device=x.device,dtype=logits.dtype)
    torch.library.wrap_triton(_mod_forward)[(b*t,)](
        x,gain,inv,logits,scale,shift,out,t,d,mult,mode,eps,
        triton.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
    return out


@torch.library.triton_op('lakonlab::e8_modulated_backward', mutates_args={})
def _backward(x: torch.Tensor, gain: torch.Tensor, inv: torch.Tensor,
              logits: torch.Tensor, scale: torch.Tensor, g: torch.Tensor,
              mult: float, mode: int, eps: float) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    b,t,kd=x.shape
    d=kd//2
    rows=4
    parts=triton.cdiv(t,rows)
    dn,dl=torch.empty_like(x),torch.empty_like(logits)
    ds=torch.empty((b,parts,d),device=x.device,dtype=torch.float32)
    dh=torch.empty_like(ds)
    torch.library.wrap_triton(_mod_backward)[(parts,b)](
        x,gain,inv,logits,scale,g.contiguous(),dn,dl,ds,dh,t,parts,rows,d,
        mult,mode,eps,triton.next_power_of_2(d),num_warps=8,enable_fp_fusion=False)
    return dn,dl,ds.sum(1).to(scale.dtype),dh.sum(1).to(scale.dtype)

class _E8ModulatedReader(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, down, up, write, scale, shift, mult, mode, eps, dtype, projection, tiled, native_math, recompute_input, no_saved_logits, cute_strategy):
        wd, wu, ww = down.to(dtype), up.to(dtype), write.to(dtype)
        with torch.autocast('cuda', enabled=False):
            # Keep exactly the native reduction and casts of e8_read_control.
            if native_math and x.shape[-1]==1536:
                from .e8_native_norm_v4 import native_norm_input
                nc,inv=native_norm_input(x,gain,eps,dtype==torch.bfloat16)
            else:
                branches = x.unflatten(-1, gain.shape)
                inv = torch.rsqrt(branches.square().mean(-1, keepdim=True) + eps)
                nc = (branches * inv * gain).flatten(-2).to(dtype)
                inv = inv.flatten()
            if projection:
                from .e8_projection_v2 import projection_controls
                pre,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
                pre=pre.reshape(*x.shape[:-1],down.shape[0])
                hidden=hidden.reshape_as(pre)
                control=control.reshape(*x.shape[:-1],2)
            else:
                pre = F.linear(nc, wd) / 2
                hidden = F.silu(pre)
                control = F.linear(nc, ww) / 2
            skip_logits=(no_saved_logits and native_math
                         and mode==1 and x.shape[0]==128 and x.shape[1] in (256,288)
                         and x.shape[-1]==1536 and wu.shape==(1536,24)
                         and dtype==torch.bfloat16 and scale.dtype==torch.bfloat16
                         and shift.dtype==torch.bfloat16)
            if skip_logits:
                from .e8_native_reader_no_logits_v7 import native_reader_no_logits
                logits=None
                out=native_reader_no_logits(x,gain,inv,hidden.flatten(0,-2),wu,scale,shift,mult,eps)
            else:
                logits=F.linear(hidden,wu)
            if not skip_logits and native_math and mode==1 and x.shape[-1]==1536:
                from .e8_native_reader_math_v4 import native_modulated_output
                out=native_modulated_output(x,gain,inv,logits,scale,shift,mult,eps)
            elif not skip_logits:
                out = _forward(x, gain, inv, logits, scale, shift, mult, mode, eps)
        saved_nc=None if recompute_input and native_math and x.shape[-1]==1536 and mode==1 else nc
        ctx.save_for_backward(x, gain, wd, wu, ww, pre, inv, saved_nc, logits, hidden, scale)
        ctx.mult, ctx.mode, ctx.eps = mult, mode, eps
        ctx.weight_dtypes = (down.dtype, up.dtype, write.dtype)
        ctx.projection = projection
        ctx.tiled = tiled
        ctx.native_math = native_math
        ctx.cute_strategy = cute_strategy
        ctx.set_materialize_grads(False)
        return out, control, x

    @staticmethod
    def backward(ctx, gout, gcontrol, gcarrier):
        x, gain, wd, wu, ww, pre, inv, nc, logits, hidden, scale = ctx.saved_tensors
        if gout is None:
            gout=torch.zeros((*x.shape[:-1],gain.shape[-1]),device=x.device,dtype=pre.dtype)
        if gcontrol is None:
            gcontrol=torch.zeros((*x.shape[:-1],2),device=x.device,dtype=pre.dtype)
        if ctx.native_math and x.shape[-1]==1536 and ctx.mode==1:
            from .e8_native_autograd_v4 import native_modulated_reader_vjp
            dx,dg,gd,gu,gw,ds,dh=native_modulated_reader_vjp(
                x,gain,wd,wu,ww,pre,inv,nc,logits,hidden,scale,
                gout,gcontrol,gcarrier,ctx.mult,ctx.eps,ctx.cute_strategy)
            td,tu,tw=ctx.weight_dtypes
            return dx,dg,gd.to(td),gu.to(tu),gw.to(tw),ds,dh,None,None,None,None,None,None,None,None,None,None
        with torch.autocast('cuda', enabled=False):
            dn, dl, ds, dh = _backward(
                x, gain, inv, logits, scale, gout, ctx.mult, ctx.mode, ctx.eps)
            nc, hidden = nc.flatten(0, -2), hidden.flatten(0, -2)
            dl = dl.flatten(0, -2)
            gu = dl.T @ hidden
            gh = (dl @ wu).reshape_as(pre)
            p = pre.float()
            s = p.sigmoid()
            gp = (gh.float() * s * (1 + p * (1 - s))).to(pre.dtype)
            gp = (gp / 2).flatten(0, -2)
            gc = (gcontrol / 2).flatten(0, -2)
            if ctx.projection:
                from .e8_projection_v2 import projection_norm_backward
                # Keep native accumulation for weight gradients: split-K
                # changes the writer gradient beyond the existing BF16 gate.
                gd,gw=gp.T@nc,gc.T@nc
                if ctx.tiled:
                    from .e8_projection_norm_tiled_v2 import projection_norm_tiled
                    dx,dg=projection_norm_tiled(x,gain,inv,dn,gp,gc,wd,ww,gcarrier,warps=8)
                elif gcarrier is None:
                    dx,dg=projection_norm_backward(x,gain,inv,dn,gp,gc,wd,ww)
                else:
                    from .e8_projection_v2 import projection_norm_accum_backward
                    dx,dg=projection_norm_accum_backward(x,gain,inv,dn,gp,gc,wd,ww,gcarrier)
            else:
                gd, gw = gp.T @ nc, gc.T @ nc
                da, db = (gp @ wd).reshape_as(x), (gc @ ww).reshape_as(x)
                dx, dg = fast_norm_backward(x, gain, inv, dn, da, db)
                if gcarrier is not None:
                    dx=dx+gcarrier
        td, tu, tw = ctx.weight_dtypes
        return dx, dg, gd.to(td), gu.to(tu), gw.to(tw), ds, dh, None, None, None, None, None, None, None, None, None, None



def e8_modulated_read_control(x,gain,down,up,write,scale,shift,mult=2.0,mode=1,eps=1e-6,projection=False,carry=False,tiled=False,native_math=False,recompute_input=False,no_saved_logits=False,cute_strategy=''):
    """E8 reader + existing AdaLN arithmetic + input autocast, unchanged math.

    The caller must feed this result directly to the same shared Linear under
    the same autocast context. This only moves that Linear's input conversion.
    """
    if x.dtype != torch.float32 or not x.is_cuda or x.ndim != 3:
        raise ValueError('requires CUDA FP32 [batch,tokens,2*width] streams')
    if gain.shape != (2,x.shape[-1]//2):
        raise ValueError('requires two residual streams')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
    projection=projection and dtype==torch.bfloat16 and x.shape[0]*x.shape[1]>=8192
    result=_E8ModulatedReader.apply(x.contiguous(),gain.contiguous(),down,up,write,
        scale.contiguous(),shift.contiguous(),mult,mode,eps,dtype,projection,tiled,native_math,recompute_input,no_saved_logits,cute_strategy)
    return result if carry else result[:2]
