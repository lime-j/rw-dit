"""Experimental rank-24 E8 projections. No model or parameter changes.

The two input-gradient products are rounded separately before FP32 addition.
This module is opt-in and is not wired into the production E8 backend.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from typing import Optional
from .e8_recompute_dn_v2 import _direction_state


@triton.jit
def _controls(X, WD, WW, P, H, C, N: tl.constexpr, D: tl.constexpr,
              R: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.arange(0, 32)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, 32), 0, tl.float32)
    for start in range(tl.cdiv(D, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * D + k[None, :],
                    (rows[:, None] < N) & (k[None, :] < D), 0)
        wd = tl.load(WD + cols[None, :] * D + k[:, None],
                     (cols[None, :] < R) & (k[:, None] < D), 0)
        ww = tl.load(WW + (cols[None, :] - R) * D + k[:, None],
                     (cols[None, :] >= R) & (cols[None, :] < R + 2) & (k[:, None] < D), 0)
        weight = tl.where(cols[None, :] < R, wd, ww)
        acc = tl.dot(x, weight, acc, input_precision="ieee")
    pre = (acc.to(X.dtype.element_ty).to(tl.float32) * 0.5).to(X.dtype.element_ty)
    hidden = pre.to(tl.float32) * tl.sigmoid(pre.to(tl.float32))
    mask = (rows[:, None] < N) & (cols[None, :] < R)
    tl.store(P + rows[:, None] * R + cols[None, :], pre, mask)
    tl.store(H + rows[:, None] * R + cols[None, :], hidden, mask)
    tl.store(C + rows[:, None] * 2 + cols[None, :] - R, pre,
             (rows[:, None] < N) & (cols[None, :] >= R) & (cols[None, :] < R + 2))


@torch.library.triton_op("lakonlab::e8_projection_controls_v2", mutates_args={})
def projection_controls(n: torch.Tensor, down: torch.Tensor,
                        write: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, d = n.shape
    if rows < 8192:
        # cuBLAS can select reduced-BF16 accumulation for small-M down
        # projections. Keep that existing precision contract outside our
        # targeted large-N training shapes rather than changing global flags.
        pre = F.linear(n, down) / 2
        return pre, F.silu(pre), F.linear(n, write) / 2
    rank = down.shape[0]
    pre = torch.empty((rows, rank), device=n.device, dtype=n.dtype)
    hidden = torch.empty_like(pre)
    control = torch.empty((rows, 2), device=n.device, dtype=n.dtype)
    torch.library.wrap_triton(_controls)[(triton.cdiv(rows, 32),)](
        n, down, write, pre, hidden, control, rows, d, rank, 32, 64,
        num_warps=4, num_stages=3, enable_fp_fusion=False)
    return pre, hidden, control


@triton.jit
def _weight_grad(NORM, GP, GC, PART, ROWS: tl.constexpr, D: tl.constexpr,
                 R: tl.constexpr, SPLIT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    split = tl.program_id(1)
    outputs = tl.arange(0, 32)
    k = tl.arange(0, BK)
    acc = tl.full((32, BN), 0, tl.float32)
    steps = tl.cdiv(ROWS, BK * SPLIT)
    for step in range(steps):
        rows = split * steps * BK + step * BK + k
        gp = tl.load(GP + rows[None, :] * R + outputs[:, None],
                     (rows[None, :] < ROWS) & (outputs[:, None] < R), 0)
        gc = tl.load(GC + rows[None, :] * 2 + outputs[:, None] - R,
                     (rows[None, :] < ROWS) & (outputs[:, None] >= R) & (outputs[:, None] < R + 2), 0)
        grad = tl.where(outputs[:, None] < R, gp, gc)
        norm = tl.load(NORM + rows[:, None] * D + cols[None, :],
                       (rows[:, None] < ROWS) & (cols[None, :] < D), 0)
        acc = tl.dot(grad, norm, acc, input_precision="ieee")
    tl.store(PART + (split * (R + 2) + outputs[:, None]) * D + cols[None, :], acc,
             (outputs[:, None] < R + 2) & (cols[None, :] < D))


@triton.jit
def _weight_reduce(PART, GD, GW, D: tl.constexpr, R: tl.constexpr,
                   SPLIT: tl.constexpr, BS: tl.constexpr, BC: tl.constexpr):
    cols = tl.program_id(0) * BC + tl.arange(0, BC)
    splits = tl.arange(0, BS)
    sums = tl.load(PART + splits[:, None] * (R + 2) * D + cols[None, :],
                   (splits[:, None] < SPLIT) & (cols[None, :] < (R + 2) * D), 0)
    value = tl.sum(sums, 0)
    tl.store(GD + cols, value, cols < R * D)
    tl.store(GW + cols - R * D, value, (cols >= R * D) & (cols < (R + 2) * D))


@torch.library.triton_op("lakonlab::e8_projection_weight_grad_v2", mutates_args={})
def projection_weight_grad(n: torch.Tensor, gp: torch.Tensor, gc: torch.Tensor,
                          split: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    rows, d = n.shape
    rank = gp.shape[1]
    partial = torch.empty((split, rank + 2, d), device=n.device, dtype=torch.float32)
    gd = torch.empty((rank, d), device=n.device, dtype=n.dtype)
    gw = torch.empty((2, d), device=n.device, dtype=n.dtype)
    torch.library.wrap_triton(_weight_grad)[(triton.cdiv(d, 64), split)](
        n, gp, gc, partial, rows, d, rank, split, 64, 64,
        num_warps=4, num_stages=3, enable_fp_fusion=False)
    torch.library.wrap_triton(_weight_reduce)[(triton.cdiv((rank + 2) * d, 256),)](
        partial, gd, gw, d, rank, split, triton.next_power_of_2(split), 256,
        num_warps=4, enable_fp_fusion=False)
    return gd, gw


@triton.jit
def _input_grad(GP, GC, WD, WW, G, ROWS: tl.constexpr, D: tl.constexpr,
                R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    rank = tl.arange(0, 32)
    gp = tl.load(GP + rows[:, None] * R + rank[None, :],
                 (rows[:, None] < ROWS) & (rank[None, :] < R), 0)
    wd = tl.load(WD + rank[:, None] * D + cols[None, :],
                 (rank[:, None] < R) & (cols[None, :] < D), 0)
    # Native cublas accumulation is FP32, then each product rounds to BF16.
    da = tl.dot(gp, wd, input_precision="ieee").to(GP.dtype.element_ty).to(tl.float32)
    gc0 = tl.load(GC + rows * 2, rows < ROWS, 0).to(tl.float32)
    gc1 = tl.load(GC + rows * 2 + 1, rows < ROWS, 0).to(tl.float32)
    ww0 = tl.load(WW + cols, cols < D, 0).to(tl.float32)
    ww1 = tl.load(WW + D + cols, cols < D, 0).to(tl.float32)
    db = (gc0[:, None] * ww0[None, :] + gc1[:, None] * ww1[None, :]).to(GC.dtype.element_ty).to(tl.float32)
    tl.store(G + rows[:, None] * D + cols[None, :], da + db,
             (rows[:, None] < ROWS) & (cols[None, :] < D))


@torch.library.triton_op("lakonlab::e8_projection_input_grad_v2", mutates_args={})
def projection_input_grad(gp: torch.Tensor, gc: torch.Tensor,
                         down: torch.Tensor, write: torch.Tensor) -> torch.Tensor:
    rows, rank = gp.shape
    d = down.shape[1]
    result = torch.empty((rows, d), device=gp.device, dtype=torch.float32)
    torch.library.wrap_triton(_input_grad)[(triton.cdiv(rows, 32), triton.cdiv(d, 128))](
        gp, gc, down, write, result, rows, d, rank, 32, 128,
        num_warps=4, num_stages=1, enable_fp_fusion=False)
    return result


@triton.jit
def _input_norm_grad(X, W, INV, DN, GP, GC, WD, WW, DX, PART,
                     ROWS: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                     BM: tl.constexpr, C: tl.constexpr,
                     GCARRIER=None, ADD_CARRIER: tl.constexpr=False):
    group = tl.program_id(0)
    branch = tl.program_id(1)
    rows = group * BM + tl.arange(0, BM)
    c = tl.arange(0, C)
    rank = tl.arange(0, 32)
    gp = tl.load(GP + rows[:, None] * R + rank[None, :],
                 (rows[:, None] < ROWS) & (rank[None, :] < R), 0)
    wd = tl.load(WD + rank[:, None] * 2 * D + branch * D + c[None, :],
                 (rank[:, None] < R) & (c[None, :] < D), 0)
    da = tl.dot(gp, wd, input_precision="ieee").to(GP.dtype.element_ty).to(tl.float32)
    gc0 = tl.load(GC + rows * 2, rows < ROWS, 0).to(tl.float32)
    gc1 = tl.load(GC + rows * 2 + 1, rows < ROWS, 0).to(tl.float32)
    ww0 = tl.load(WW + branch * D + c, c < D, 0).to(tl.float32)
    ww1 = tl.load(WW + 2 * D + branch * D + c, c < D, 0).to(tl.float32)
    db = (gc0[:, None] * ww0[None, :] + gc1[:, None] * ww1[None, :]).to(GC.dtype.element_ty).to(tl.float32)
    offsets = (rows[:, None] * 2 + branch) * D + c[None, :]
    mask = (rows[:, None] < ROWS) & (c[None, :] < D)
    g = tl.load(DN + offsets, mask, 0).to(tl.float32) + da
    g = g + db
    x = tl.load(X + offsets, mask, 0).to(tl.float32)
    gain = tl.load(W + branch * D + c, c < D, 0).to(tl.float32)
    inv = tl.load(INV + rows * 2 + branch, rows < ROWS, 0)
    gw = g * gain[None, :]
    dot = tl.sum(gw * x, 1) / D
    dx = inv[:, None] * (gw - x * (inv * inv * dot)[:, None])
    if ADD_CARRIER:
        dx = dx + tl.load(GCARRIER + offsets, mask, 0).to(tl.float32)
    tl.store(DX + offsets, dx, mask)
    partial = tl.sum(x * inv[:, None] * g, 0)
    tl.store(PART + group * 2 * D + branch * D + c, partial, c < D)


@torch.library.triton_op("lakonlab::e8_projection_norm_backward_v2", mutates_args={})
def projection_norm_backward(x: torch.Tensor, gain: torch.Tensor, inv: torch.Tensor,
                             dn: torch.Tensor, gp: torch.Tensor, gc: torch.Tensor,
                             down: torch.Tensor, write: torch.Tensor,
                             rows_per_block: int = 16, warps: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    d = x.shape[-1] // 2
    rows = x.numel() // (2 * d)
    rank = gp.shape[-1]
    result = torch.empty_like(x)
    partial = torch.empty((triton.cdiv(rows, rows_per_block), 2 * d), device=x.device, dtype=torch.float32)
    torch.library.wrap_triton(_input_norm_grad)[(triton.cdiv(rows, rows_per_block), 2)](
        x, gain, inv, dn, gp, gc, down, write, result, partial,
        rows, d, rank, rows_per_block, triton.next_power_of_2(d),
        num_warps=warps, num_stages=1, enable_fp_fusion=False)
    return result, partial.sum(0).reshape_as(gain)


@torch.library.triton_op("lakonlab::e8_projection_norm_accum_backward_v2", mutates_args={})
def projection_norm_accum_backward(x: torch.Tensor, gain: torch.Tensor, inv: torch.Tensor,
                                   dn: torch.Tensor, gp: torch.Tensor, gc: torch.Tensor,
                                   down: torch.Tensor, write: torch.Tensor,
                                   gcarrier: Optional[torch.Tensor],
                                   rows_per_block: int = 16, warps: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Add the carrier's identity-edge gradient only at the final DX store."""
    if gcarrier is None:
        return projection_norm_backward(x, gain, inv, dn, gp, gc, down, write, rows_per_block, warps)
    if x.shape[-1] != 1536:
        # This fusion targets JiT-B. For narrower test/model widths, changing
        # the output epilogue can also change Triton's RMS reduction layout;
        # retain the original reduction and exact separate FP32 addition.
        dx, dg = projection_norm_backward(x, gain, inv, dn, gp, gc, down, write, rows_per_block, warps)
        return dx + gcarrier, dg
    d = x.shape[-1] // 2
    rows = x.numel() // (2 * d)
    rank = gp.shape[-1]
    result = torch.empty_like(x)
    partial = torch.empty((triton.cdiv(rows, rows_per_block), 2 * d), device=x.device, dtype=torch.float32)
    torch.library.wrap_triton(_input_norm_grad)[(triton.cdiv(rows, rows_per_block), 2)](
        x, gain, inv, dn, gp, gc, down, write, result, partial,
        rows, d, rank, rows_per_block, triton.next_power_of_2(d),
        GCARRIER=gcarrier.contiguous(), ADD_CARRIER=True,
        num_warps=warps, num_stages=1, enable_fp_fusion=False)
    return result, partial.sum(0).reshape_as(gain)


@triton.jit
def _modulated_direction_state(X,W,I,L,G,SC,row,c,ROWS:tl.constexpr,D:tl.constexpr,
                               MULT:tl.constexpr,EPS:tl.constexpr,TOKENS:tl.constexpr):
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
    a0=(MULT*tl.sigmoid(l0.to(tl.float32)).to(l0.dtype).to(tl.float32)).to(l0.dtype).to(tl.float32)
    a1=(MULT*tl.sigmoid(l1.to(tl.float32)).to(l1.dtype).to(tl.float32)).to(l1.dtype).to(tl.float32)
    m=.5*(a0*n0+a1*n1)
    r=.5*(n0+n1)
    mm=tl.sum(m*m,1)/D
    rr=tl.sum(r*r,1)/D
    am=tl.sqrt(tl.maximum(mm,EPS*EPS))
    ar=tl.sqrt(tl.maximum(rr,EPS*EPS))
    g=tl.load(G+row[:,None]*D+c[None,:],mask,0).to(tl.float32)
    sc=tl.load(SC+(row[:,None]//TOKENS)*D+c[None,:],mask,0)
    scale=(1+sc.to(tl.float32)).to(sc.dtype).to(tl.float32)
    g=g*scale
    dot=tl.sum(g*m,1)/D
    gm=(ar/am)[:,None]*(g-tl.where((mm>=EPS*EPS)[:,None],m*dot[:,None]/(am*am)[:,None],0))
    gr=tl.where((rr>=EPS*EPS)[:,None],r*dot[:,None]/(am*ar)[:,None],0)
    return h0,h1,i0,i1,a0,a1,gm,gr


@triton.jit
def _read_input_norm_simt(X,W,I,L,G,GP,GC,WD,WW,SC,DX,P,ROWS:tl.constexpr,D:tl.constexpr,
                         R:tl.constexpr,MULT:tl.constexpr,EPS:tl.constexpr,
                         C:tl.constexpr,TOTAL:tl.constexpr,TOKENS:tl.constexpr,
                         MODULATED:tl.constexpr,EXTRA_DX=None,ADD_EXTRA:tl.constexpr=False):
    group=tl.program_id(0)
    c=tl.arange(0,C)
    w0=tl.load(W+c,c<D,0).to(tl.float32)
    w1=tl.load(W+D+c,c<D,0).to(tl.float32)
    ww00=tl.load(WW+c,c<D,0).to(tl.float32)
    ww01=tl.load(WW+D+c,c<D,0).to(tl.float32)
    ww10=tl.load(WW+2*D+c,c<D,0).to(tl.float32)
    ww11=tl.load(WW+3*D+c,c<D,0).to(tl.float32)
    p0=tl.full((C,),0,tl.float32)
    p1=tl.full((C,),0,tl.float32)
    for chunk in tl.range(0,TOTAL,loop_unroll_factor=1):
        row=group*TOTAL+chunk+tl.arange(0,1)
        da0=tl.full((1,C),0,tl.float32)
        da1=tl.full((1,C),0,tl.float32)
        for rank in tl.range(0,R,loop_unroll_factor=1):
            gp=tl.load(GP+row*R+rank,row<ROWS,0).to(tl.float32)
            wd0=tl.load(WD+rank*2*D+c,c<D,0).to(tl.float32)
            wd1=tl.load(WD+rank*2*D+D+c,c<D,0).to(tl.float32)
            da0=da0+gp[:,None]*wd0[None,:]
            da1=da1+gp[:,None]*wd1[None,:]
        da0=da0.to(GP.dtype.element_ty).to(tl.float32)
        da1=da1.to(GP.dtype.element_ty).to(tl.float32)
        gc0=tl.load(GC+row*2,row<ROWS,0).to(tl.float32)
        gc1=tl.load(GC+row*2+1,row<ROWS,0).to(tl.float32)
        db0=(gc0[:,None]*ww00[None,:]+gc1[:,None]*ww10[None,:]).to(GC.dtype.element_ty).to(tl.float32)
        db1=(gc0[:,None]*ww01[None,:]+gc1[:,None]*ww11[None,:]).to(GC.dtype.element_ty).to(tl.float32)
        if MODULATED:
            h0,h1,i0,i1,a0,a1,gm,gr=_modulated_direction_state(X,W,I,L,G,SC,row,c,ROWS,D,MULT,EPS,TOKENS)
        else:
            h0,h1,i0,i1,n0,n1,s0,s1,a0,a1,gm,gr=_direction_state(X,W,I,L,G,row,c,ROWS,D,MULT,EPS)
        off=row[:,None]*2*D+c[None,:]
        mask=(row[:,None]<ROWS)&(c[None,:]<D)
        g0=.5*(gm*a0+gr)
        g0=g0+da0
        g0=g0+db0
        gw0=g0*w0[None,:]
        dot0=tl.sum(gw0*h0,1)/D
        dx0=i0[:,None]*(gw0-h0*(i0*i0*dot0)[:,None])
        if ADD_EXTRA:
            dx0=dx0+tl.load(EXTRA_DX+off,mask,0).to(tl.float32)
        tl.store(DX+off,dx0,mask)
        p0=p0+tl.sum(h0*i0[:,None]*g0,0)
        g1=.5*(gm*a1+gr)
        g1=g1+da1
        g1=g1+db1
        gw1=g1*w1[None,:]
        dot1=tl.sum(gw1*h1,1)/D
        dx1=i1[:,None]*(gw1-h1*(i1*i1*dot1)[:,None])
        if ADD_EXTRA:
            dx1=dx1+tl.load(EXTRA_DX+off+D,mask,0).to(tl.float32)
        tl.store(DX+off+D,dx1,mask)
        p1=p1+tl.sum(h1*i1[:,None]*g1,0)
    tl.store(P+group*2*D+c,p0,c<D)
    tl.store(P+group*2*D+D+c,p1,c<D)


@torch.library.triton_op("lakonlab::e8_read_projection_norm_simt_v2", mutates_args={})
def read_projection_norm_simt(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                              logits:torch.Tensor,g:torch.Tensor,gp:torch.Tensor,
                              gc:torch.Tensor,down:torch.Tensor,write:torch.Tensor,
                              mult:float=2.,eps:float=1e-6,total_rows:int=16,
                              warps:int=8,modulation_scale:Optional[torch.Tensor]=None,
                              tokens:int=0,extra_dx:Optional[torch.Tensor]=None)->tuple[torch.Tensor,torch.Tensor]:
    d=x.shape[-1]//2
    rows=x.numel()//(2*d)
    rank=gp.shape[-1]
    if modulation_scale is not None and tokens <= 0:
        raise ValueError("Positive tokens is required with modulation_scale")
    modulation_scale = None if modulation_scale is None else modulation_scale.contiguous()
    extra_dx = None if extra_dx is None else extra_dx.contiguous()
    g = g.contiguous()
    dx=torch.empty_like(x)
    partial=torch.empty((triton.cdiv(rows,total_rows),2*d),device=x.device,dtype=torch.float32)
    torch.library.wrap_triton(_read_input_norm_simt)[(triton.cdiv(rows,total_rows),)](
        x,gain,inv,logits,g,gp,gc,down,write,gain if modulation_scale is None else modulation_scale,
        dx,partial,rows,d,rank,mult,eps,triton.next_power_of_2(d),total_rows,
        tokens,modulation_scale is not None,EXTRA_DX=extra_dx,ADD_EXTRA=extra_dx is not None,
        num_warps=warps,num_stages=1,enable_fp_fusion=False)
    return dx,partial.sum(0).reshape_as(gain)


class _ProjectionV2(torch.autograd.Function):
    @staticmethod
    def forward(ctx, n, down, up, write, dtype):
        nc, wd, wu, ww = (x.to(dtype) for x in (n, down, up, write))
        with torch.autocast("cuda", enabled=False):
            pre, hidden, control = projection_controls(nc, wd, ww)
            logits = F.linear(hidden, wu)
        ctx.save_for_backward(nc, wd, wu, ww, pre, hidden)
        ctx.original_dtypes = tuple(x.dtype for x in (n, down, up, write))
        return logits, control

    @staticmethod
    def backward(ctx, dl, gc):
        nc, wd, wu, ww, pre, hidden = ctx.saved_tensors
        with torch.autocast("cuda", enabled=False):
            gu = dl.T @ hidden
            gh = dl @ wu
            p = pre.float()
            s = p.sigmoid()
            gp = (gh.float() * s * (1 + p * (1 - s))).to(pre.dtype)
            gp = gp / 2
            gc = gc / 2
            # Keep cuBLAS's shape-dependent partial-accumulation contract.
            # projection_weight_grad is an isolated performance experiment:
            # its FP32 split-K partials differ from native BF16 writer partials.
            gd, gw = gp.T @ nc, gc.T @ nc
            gn = projection_input_grad(gp, gc, wd, ww)
        return *(x.to(dtype) for x, dtype in zip((gn, gd, gu, gw), ctx.original_dtypes)), None


def e8_projection_v2(n, down, up, write):
    """Drop-in mathematical projection probe; FP32 retains native GEMMs."""
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else n.dtype
    if dtype != torch.bfloat16 or n.shape[0] < 8192:
        pre = F.linear(n, down) / 2
        return F.linear(F.silu(pre), up), F.linear(n, write) / 2
    if down.shape[0] != 24 or write.shape != (2, n.shape[-1]) or n.ndim != 2:
        raise ValueError("projection_v2 currently supports 2D rank24/two-stream controls")
    return _ProjectionV2.apply(n.contiguous(), down.contiguous(), up.contiguous(), write.contiguous(), dtype)
