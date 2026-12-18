"""Opt-in E8 reader/control fusion with locally rematerialized activations.

Only the two-stream GR reader and writer-control projections are changed.
The residual and RMS statistics remain FP32. Projection and sigmoid casts
match BF16 autocast; attention, MLP, and optimizer are unaffected. The explicit
autograd recipe recomputes normalized/logit tensors in backward. AOTAutograd
can override this policy: the measured Torch 2.10 graph retains logits/hidden
but recomputes normalized projection inputs. See reader_cached/COMPILED_MEMORY.md
for compiled buffer behavior.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .gr_fast_backward import fast_norm_backward


@triton.jit
def _read_forward(X, W, I, L, O, D: tl.constexpr, MULT: tl.constexpr,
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
    tl.store(O + row * D + c, m, c < D)


@torch.library.triton_op('lakonlab::e8_reader_forward', mutates_args={})
def _reader_forward(x: torch.Tensor, gain: torch.Tensor, inv: torch.Tensor,
                    logits: torch.Tensor, mult: float, mode: int,
                    eps: float) -> torch.Tensor:
    d = x.shape[-1] // 2
    out = torch.empty((*x.shape[:-1], d), device=x.device, dtype=x.dtype)
    torch.library.wrap_triton(_read_forward)[(x.numel() // (2 * d),)](
        x, gain, inv, logits, out, d, mult, mode, eps,
        triton.next_power_of_2(d), num_warps=4, enable_fp_fusion=False)
    return out


@triton.jit
def _read_backward(X,W,I,L,G,DN,DL,D:tl.constexpr,MULT:tl.constexpr,
          MODE:tl.constexpr,EPS:tl.constexpr,C:tl.constexpr):
    row=tl.program_id(0)
    c=tl.arange(0,C)
    off=row*2*D+c
    n0=tl.load(X+off,c<D,0).to(tl.float32)*tl.load(I+row*2)
    n1=tl.load(X+off+D,c<D,0).to(tl.float32)*tl.load(I+row*2+1)
    n0*=tl.load(W+c,c<D,0).to(tl.float32)
    n1*=tl.load(W+D+c,c<D,0).to(tl.float32)
    l0=tl.load(L+off,c<D,0)
    l1=tl.load(L+off+D,c<D,0)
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
    # Native sigmoid backward evaluates scalar_t (BF16) arithmetic at each
    # subtraction/multiply; its internal rounding differs from FP32 opmath.
    om0=(1-s0).to(l0.dtype).to(tl.float32)
    om1=(1-s1).to(l1.dtype).to(tl.float32)
    dl0=(ds0*om0).to(l0.dtype).to(tl.float32)*s0
    dl1=(ds1*om1).to(l1.dtype).to(tl.float32)*s1
    tl.store(DL+off,dl0,c<D)
    tl.store(DL+off+D,dl1,c<D)


@torch.library.triton_op('lakonlab::e8_reader_backward',mutates_args={})
def _reader_backward(x:torch.Tensor,w:torch.Tensor,inv:torch.Tensor,
                       logits:torch.Tensor,g:torch.Tensor,mult:float,mode:int,eps:float)->tuple[torch.Tensor,torch.Tensor]:
    g=g.contiguous()
    d=x.shape[-1]//2
    dn,dl=torch.empty_like(x),torch.empty_like(logits)
    torch.library.wrap_triton(_read_backward)[(x.numel()//(2*d),)](
        x,w,inv,logits,g,dn,dl,d,mult,mode,eps,triton.next_power_of_2(d),
        num_warps=4,enable_fp_fusion=False)
    return dn,dl


class _E8ReadControl(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gain, down, up, write, mult, mode, eps, dtype):
        wd, wu, ww = down.to(dtype), up.to(dtype), write.to(dtype)
        with torch.autocast('cuda', enabled=False):
            # Match native RMS reduction order. An ulp difference in each
            # branch's scale can become a percent-level gain-gradient error
            # when the ungated branch mean nearly cancels. Inductor remains
            # free to fuse this expression with normalization in compiled mode.
            branches = x.unflatten(-1, gain.shape)
            inv = torch.rsqrt(branches.square().mean(-1, keepdim=True) + eps)
            nc = (branches * inv * gain).flatten(-2).to(dtype)
            inv = inv.flatten()
            pre = F.linear(nc, wd) / 2
            hidden = F.silu(pre)
            control = F.linear(nc, ww) / 2
            logits = F.linear(hidden, wu)
            out = _reader_forward(x, gain, inv, logits, mult, mode, eps)
        ctx.save_for_backward(x, gain, wd, wu, ww, pre, inv)
        ctx.mult, ctx.mode, ctx.eps = mult, mode, eps
        ctx.weight_dtypes = (down.dtype, up.dtype, write.dtype)
        return out, control

    @staticmethod
    def backward(ctx, gout, gcontrol):
        x, gain, wd, wu, ww, pre, inv = ctx.saved_tensors
        with torch.autocast('cuda', enabled=False):
            hidden = F.silu(pre).flatten(0, -2)
            logits = F.linear(hidden, wu).reshape_as(x)
            dn, dl = _reader_backward(
                x, gain, inv, logits, gout, ctx.mult, ctx.mode, ctx.eps)
            branches = x.unflatten(-1, gain.shape)
            nc = (branches * inv.reshape(*x.shape[:-1], 2, 1) * gain).flatten(-2).to(wd.dtype)
            nc = nc.flatten(0, -2)
            dl = dl.flatten(0, -2)
            gu = dl.T @ hidden
            gh = (dl @ wu).reshape_as(pre)
            p = pre.float()
            s = p.sigmoid()
            gp = (gh.float() * s * (1 + p * (1 - s))).to(pre.dtype)
            gp = (gp / 2).flatten(0, -2)
            gc = (gcontrol / 2).flatten(0, -2)
            gd, gw = gp.T @ nc, gc.T @ nc
            da, db = (gp @ wd).reshape_as(x), (gc @ ww).reshape_as(x)
            dx, dg = fast_norm_backward(x, gain, inv, dn, da, db)
        td, tu, tw = ctx.weight_dtypes
        return dx, dg, gd.to(td), gu.to(tu), gw.to(tw), None, None, None, None


def e8_read_control(x, gain, down, up, write, mult=1.0, mode=1, eps=1e-6):
    """Return the calibrated E8 read and two writer logits (explicit opt-in).

    Two FP32 residual streams are required. Call under the existing BF16
    autocast context; parameter names, shapes, and precision are preserved.
    """
    if x.dtype != torch.float32 or not x.is_cuda:
        raise ValueError('e8_read_control requires CUDA FP32 residual streams')
    if gain.shape != (2, x.shape[-1] // 2):
        raise ValueError('e8_read_control requires exactly two residual streams')
    dtype = torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
    return _E8ReadControl.apply(
        x.contiguous(), gain.contiguous(), down, up, write, mult, mode, eps, dtype)
