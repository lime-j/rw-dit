"""Opt-in AdaLN gate + tangent write + next modulated E8 reader.

The writer's gate multiplication is rounded to its native promoted dtype
before tangent injection. Native FP32 RMS statistics and the reader's BF16
projection boundaries match the existing joint reader. First-order only.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .e8_gated_writer_v3 import _types, _gated_backward
from .e8_write_readnorm import _native_sum
from .e8_modulated_reader import _forward as _read_forward, _backward as _read_backward


@triton.jit
def _gated_write_norm(H,V,Q,L,A,W,Y,NC,I,D:tl.constexpr,T:tl.constexpr,N:tl.constexpr,
                      EPS:tl.constexpr,C:tl.constexpr,MUL:tl.constexpr,UPD:tl.constexpr):
    rb=tl.program_id(0);row=rb//2;branch=rb%2;c=tl.arange(0,C)
    h=tl.load(H+rb*D+c,c<D,0).to(tl.float32)
    value=tl.load(V+row*D+c,c<D,0).to(tl.float32)
    gate=tl.load(Q+(row//T)*D+c,c<D,0).to(tl.float32)
    u=(value*gate).to(MUL).to(tl.float32)
    l=tl.load(L+rb)
    s=tl.sigmoid(l.to(tl.float32)).to(l.dtype).to(tl.float32)
    alpha=(2*s).to(l.dtype).to(tl.float32)
    update=(u*alpha).to(UPD).to(tl.float32)
    delta=tl.load(A+row//T).to(tl.float32)
    denom=tl.maximum(_native_sum(h*h,D,N*2),1.e-12)
    radial=h*tl.div_rn(_native_sum(h*update,D,N*2),denom)
    y=h+(update+delta*(update-radial)).to(UPD).to(tl.float32)
    inv=tl.rsqrt(_native_sum(y*y,D,N*2)*(1./D)+EPS)
    gain=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    nc=(y*inv)*gain
    tl.store(Y+rb*D+c,y,c<D)
    tl.store(NC+rb*D+c,nc,c<D)
    tl.store(I+rb,inv)


@torch.library.triton_op('lakonlab::e8_gated_write_projection_input_v3',mutates_args={})
def _forward(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,logits:torch.Tensor,
              delta:torch.Tensor,gain:torch.Tensor,eps:float,low_precision:bool
              )->tuple[torch.Tensor,torch.Tensor,torch.Tensor]:
    h,value,gate,logits,delta,gain=(x.contiguous() for x in (h,value,gate,logits,delta,gain))
    d=value.shape[-1];rows=value.numel()//d;mul,upd=_types(value,gate,logits)
    y=torch.empty_like(h)
    nc=torch.empty_like(h,dtype=torch.bfloat16 if low_precision else torch.float32)
    inv=torch.empty(rows*2,device=h.device,dtype=torch.float32)
    torch.library.wrap_triton(_gated_write_norm)[(rows*2,)](
        h,value,gate,logits,delta,gain,y,nc,inv,d,value.shape[-2],rows,eps,
        triton.next_power_of_2(d),mul,upd,num_warps=4,enable_fp_fusion=False)
    return y,nc,inv


class _GatedWriteRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx,h,value,gate,l,a,gain,down,up,write,scale,shift,mult,eps,dtype,projection,row_tile,tiled,native_math,recompute_input,cute_backward,no_saved_logits,cute_write_project,cute_strategy):
        wd,wu,ww=down.to(dtype),up.to(dtype),write.to(dtype)
        writer_stats=None
        with torch.autocast('cuda',enabled=False):
            if native_math:
                from .e8_native_writer_cache_v5 import native_gated_write_cached
                y,nc,inv,writer_stats=native_gated_write_cached(h,value,gate,l,a,gain,eps,dtype==torch.bfloat16)
            else:
                y,nc,inv=_forward(h,value,gate,l,a,gain,eps,dtype==torch.bfloat16)
            if projection:
                from .e8_projection_v2 import projection_controls
                pre,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
                pre=pre.reshape(*h.shape[:-1],down.shape[0]);hidden=hidden.reshape_as(pre)
                control=control.reshape(*h.shape[:-1],2)
            else:
                pre=F.linear(nc,wd)/2;hidden=F.silu(pre)
                control=F.linear(nc,ww)/2
            skip_logits=(no_saved_logits and native_math
                         and y.shape[0]==128 and y.shape[1] in (256,288)
                         and y.shape[-1]==1536 and wu.shape==(1536,24)
                         and dtype==torch.bfloat16 and scale.dtype==torch.bfloat16
                         and shift.dtype==torch.bfloat16)
            if skip_logits:
                from .e8_native_reader_no_logits_v7 import native_reader_no_logits
                logits=None
                out=native_reader_no_logits(y,gain,inv,hidden.flatten(0,-2),wu,scale,shift,mult,eps)
            else:
                logits=F.linear(hidden,wu)
            if not skip_logits and native_math and y.shape[-1]==1536:
                from .e8_native_reader_math_v4 import native_modulated_output
                out=native_modulated_output(y,gain,inv,logits,scale,shift,mult,eps)
            elif not skip_logits:
                out=_read_forward(y,gain,inv,logits,scale,shift,mult,1,eps)
        saved_nc=None if recompute_input and native_math and h.shape[-1]==1536 else nc
        ctx.save_for_backward(h,value,gate,l,a,gain,y,inv,wd,wu,ww,pre,saved_nc,logits,hidden,scale,writer_stats)
        ctx.mult,ctx.eps,ctx.projection,ctx.row_tile=mult,eps,projection,row_tile
        ctx.tiled=tiled
        ctx.native_math=native_math
        ctx.cute_backward=cute_backward
        ctx.cute_strategy=cute_strategy
        ctx.weight_dtypes=down.dtype,up.dtype,write.dtype
        return y,out,control

    @staticmethod
    def backward(ctx,gy,gout,gcontrol):
        h,value,gate,l,a,gain,y,inv,wd,wu,ww,pre,nc,logits,hidden,scale,writer_stats=ctx.saved_tensors
        if ctx.native_math and y.shape[-1]==1536:
            from .e8_native_autograd_v4 import native_joint_reader_writer_vjp
            dh,dv,dq,dl,dt,dgain,gd,gu,gw,ds,dshift=native_joint_reader_writer_vjp(
                h,value,gate,l,a,y,gain,wd,wu,ww,pre,inv,nc,logits,hidden,scale,
                gout,gcontrol,gy,ctx.mult,ctx.eps,ctx.row_tile,writer_stats,ctx.cute_backward,ctx.cute_strategy)
            td,tu,tw=ctx.weight_dtypes
            return dh,dv,dq,dl,dt,dgain,gd.to(td),gu.to(tu),gw.to(tw),ds,dshift,None,None,None,None,None,None,None,None,None,None,None,None
        with torch.autocast('cuda',enabled=False):
            dn,dl,ds,dshift=_read_backward(y,gain,inv,logits,scale,gout,ctx.mult,1,ctx.eps)
            nc,hidden=nc.flatten(0,-2),hidden.flatten(0,-2);dl=dl.flatten(0,-2)
            gu=dl.T@hidden;gh=(dl@wu).reshape_as(pre)
            p=pre.float();s=p.sigmoid()
            gp=(gh.float()*s*(1+p*(1-s))).to(pre.dtype)
            gp=(gp/2).flatten(0,-2);gc=(gcontrol/2).flatten(0,-2)
            gd,gw=gp.T@nc,gc.T@nc
            if ctx.projection and ctx.tiled:
                from .e8_projection_norm_tiled_v2 import projection_norm_tiled
                dy,dgain=projection_norm_tiled(y,gain,inv,dn,gp,gc,wd,ww,gy,warps=8)
            elif ctx.projection:
                from .e8_projection_v2 import projection_norm_accum_backward
                dy,dgain=projection_norm_accum_backward(y,gain,inv,dn,gp,gc,wd,ww,gy)
            else:
                from .gr_fast_backward import fast_norm_backward
                da,db=(gp@wd).reshape_as(y),(gc@ww).reshape_as(y)
                dy,dgain=fast_norm_backward(y,gain,inv,dn,da,db)
                dy=dy+gy
            dh,dv,dq,dl,dt=_gated_backward(h,value,gate,l,a,dy,ctx.row_tile)
        td,tu,tw=ctx.weight_dtypes
        return dh,dv,dq,dl,dt,dgain,gd.to(td),gu.to(tu),gw.to(tw),ds,dshift,None,None,None,None,None,None,None,None,None,None,None,None


def e8_gated_write_modulated_read_joint(h,branch_output,ada_gate,writer_logits,delta,
        next_gain,next_down,next_up,next_write,scale,shift,mult=2.,eps=1e-6,
        projection=True,row_tile=8,tiled=False,native_math=False,recompute_input=False,cute_backward=False,no_saved_logits=False,cute_write_project=False,cute_strategy=''):
    """Return differentiable ``(new_h, modulated_read, writer_control)``.

    ``new_h`` is FP32 and can be used as the downstream writer cache.
    The input ``h`` may itself be an upstream reader's carrier output.
    """
    if not h.is_cuda or h.dtype!=torch.float32 or next_gain.dtype!=torch.float32:
        raise ValueError('requires a CUDA FP32 residual and FP32 next norm gain')
    if branch_output.ndim!=3 or h.shape!=(*branch_output.shape[:-1],2*branch_output.shape[-1]):
        raise ValueError('expected h[B,T,2D] and branch_output[B,T,D]')
    b,t,d=branch_output.shape
    if ada_gate.shape!=(b,d) or writer_logits.shape!=(b,t,2) or delta.shape!=(b,1) or next_gain.shape!=(2,d):
        raise ValueError('expected gate[B,D], logits[B,T,2], delta[B,1], gain[2,D]')
    if row_tile not in (4,8):raise ValueError('row_tile must be 4 or 8')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else h.dtype
    if dtype not in (torch.float32,torch.bfloat16):raise ValueError('FP32 or BF16 autocast required')
    return _GatedWriteRead.apply(h.contiguous(),branch_output.contiguous(),ada_gate.contiguous(),
        writer_logits.contiguous(),delta.contiguous(),next_gain.contiguous(),next_down,next_up,next_write,
        scale.contiguous(),shift.contiguous(),mult,eps,dtype,
        projection and dtype==torch.bfloat16 and b*t>=8192,row_tile,tiled,native_math,recompute_input,cute_backward,no_saved_logits,cute_write_project,cute_strategy)
