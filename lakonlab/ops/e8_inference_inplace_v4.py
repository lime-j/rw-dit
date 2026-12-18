"""Experimental no-grad E8 pipeline writer using a disposable internal carrier.

Ownership is explicit: callers must allocate/detach the internal carrier once,
then promise that no external input, parameter or pending reader needs its old
contents. No production backend imports this module.
"""
import torch
import torch.nn.functional as F
import triton

from .e8_gated_writer_v3 import _types
from .e8_write_read_gated_v3 import _gated_write_norm
from .e8_modulated_reader import _forward as _read_forward, _mod_forward


def prepare_disposable_inference_carrier(source: torch.Tensor) -> torch.Tensor:
    """Copy once at an inference adapter boundary; source is never mutated."""
    if torch.is_grad_enabled():
        raise RuntimeError('disposable E8 carrier preparation requires no_grad')
    return source.detach().clone(memory_format=torch.contiguous_format)


@torch.library.triton_op('lakonlab::e8_inference_write_norm_inplace_v4',mutates_args={'h'})
def _write_norm_inplace(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
                        logits:torch.Tensor,delta:torch.Tensor,gain:torch.Tensor,
                        eps:float,low_precision:bool,native_math:bool=False)->tuple[torch.Tensor,torch.Tensor]:
    """Mutate only H; output NC/inverse statistics never alias any input."""
    d=value.shape[-1]
    rows=value.numel()//d
    mul,upd=_types(value,gate,logits)
    nc=torch.empty_like(h,dtype=torch.bfloat16 if low_precision else torch.float32)
    inv=torch.empty(rows*2,device=h.device,dtype=torch.float32)
    if native_math:
        from .e8_native_writer_math_v4 import _forward as native_writer
        torch.library.wrap_triton(native_writer)[(rows*2,)](
            h,value,gate,logits,delta,gain,h,nc,inv,d,value.shape[-2],rows,eps,
            triton.next_power_of_2(d),mul,upd,True,True,num_warps=4,enable_fp_fusion=False)
    else:
        torch.library.wrap_triton(_gated_write_norm)[(rows*2,)](
            h,value,gate,logits,delta,gain,h,nc,inv,d,value.shape[-2],rows,eps,
            triton.next_power_of_2(d),mul,upd,num_warps=4,enable_fp_fusion=False)
    return nc,inv


@torch.library.triton_op('lakonlab::e8_inference_read_reuse_value_v4',mutates_args={'value'})
def _read_into_branch_output(value:torch.Tensor,h:torch.Tensor,gain:torch.Tensor,
                             inv:torch.Tensor,logits:torch.Tensor,scale:torch.Tensor,
                             shift:torch.Tensor,mult:float,eps:float,native_math:bool=False)->None:
    """Consume the completed writer dependency and overwrite only old V.

    The op deliberately returns no Tensor: returning an input alias from a
    custom op is unsupported. The public Python wrapper returns ``value``.
    """
    b,t,d=value.shape
    if native_math:
        from .e8_native_reader_math_v4 import _native_mod_output_kernel
        torch.library.wrap_triton(_native_mod_output_kernel)[(b*t,)](
            h,gain,inv,logits,scale,shift,value,b*t,t,d,mult,eps,
            triton.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)
    else:
        torch.library.wrap_triton(_mod_forward)[(b*t,)](
            h,gain,inv,logits,scale,shift,value,t,d,mult,1,eps,
            triton.next_power_of_2(d),num_warps=4,enable_fp_fusion=False)


@torch.library.custom_op('lakonlab::e8_inference_up_reuse_nc_v4',mutates_args={'nc'})
def _up_into_nc(nc:torch.Tensor,hidden:torch.Tensor,up:torch.Tensor)->None:
    """Keep explicit private scratch reuse across Inductor functionalization."""
    torch.mm(hidden.reshape(-1,hidden.shape[-1]),up.t(),out=nc.reshape(-1,nc.shape[-1]))


@_up_into_nc.register_fake
def _up_into_nc_fake(nc,hidden,up):
    return None


def e8_gated_inference_write_read_inplace(h,branch_output,ada_gate,writer_logits,delta,
        next_gain,next_down,next_up,next_write,scale,shift,mult=2.,eps=1e-6,
        projection=True,*,internal_disposable=False,reuse_branch_output=False,native_math=False):
    """Return ``(h, read, control)`` after consuming the old owned carrier.

    This is inference-only. ``internal_disposable=True`` is an ownership
    promise, not permission to mutate an image/model input or a parameter.
    Prefer ``prepare_disposable_inference_carrier`` once at the adapter entry
    when ownership is uncertain. No per-writer clone is inserted here.

    ``reuse_branch_output=True`` extends the same ownership promise to
    ``branch_output``. It must be a detached, contiguous, exclusively owned
    internal buffer with the reader output dtype. Its old contents are consumed
    by the writer before the reader overwrites them, and ``read`` then aliases
    that buffer. The caller must not retain another consumer of its old value.
    """
    if torch.is_grad_enabled():
        raise RuntimeError('in-place E8 inference requires no_grad')
    if not internal_disposable:
        raise ValueError('caller must explicitly promise an internal disposable carrier')
    if isinstance(h,torch.nn.Parameter) or h.requires_grad or h.grad_fn is not None:
        raise ValueError('carrier must be detached and must not be a model parameter')
    if h._base is not None or not h.is_contiguous():
        raise ValueError('carrier must own contiguous storage; prepare it once at the adapter entry')
    if reuse_branch_output:
        if isinstance(branch_output,torch.nn.Parameter) or branch_output.requires_grad or branch_output.grad_fn is not None:
            raise ValueError('reused branch output must be detached and must not be a model parameter')
        if branch_output._base is not None or not branch_output.is_contiguous():
            raise ValueError('reused branch output must own contiguous storage')
    if not h.is_cuda or h.dtype!=torch.float32 or next_gain.dtype!=torch.float32:
        raise ValueError('requires CUDA FP32 carrier and norm gain')
    if branch_output.ndim!=3 or h.shape!=(*branch_output.shape[:-1],2*branch_output.shape[-1]):
        raise ValueError('expected h[B,T,2D] and branch output[B,T,D]')
    b,t,d=branch_output.shape
    if native_math and d!=768:
        raise ValueError('native math requires D768')
    if ada_gate.shape!=(b,d) or writer_logits.shape!=(b,t,2) or delta.shape!=(b,1) or next_gain.shape!=(2,d):
        raise ValueError('expected gate[B,D], writer logits[B,T,2], delta[B,1], gain[2,D]')
    if not torch.compiler.is_compiling():
        # Ownership is checked outside a graph; the integration must preserve
        # this invariant when passing an internal carrier into compiled blocks.
        others=(branch_output,ada_gate,writer_logits,delta,next_gain,next_down,next_up,next_write,scale,shift)
        if any(torch._C._overlaps(h,a) for a in others):
            raise ValueError('disposable carrier must not alias reader/writer inputs or model parameters')
        if reuse_branch_output and any(torch._C._overlaps(branch_output,a) for a in others[1:]):
            raise ValueError('reused branch output must not alias other writer/reader inputs or model parameters')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else h.dtype
    if dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('only FP32 or BF16 autocast is supported')
    if reuse_branch_output and branch_output.dtype!=dtype:
        raise ValueError('reused branch output dtype must match the reader output dtype')
    value,gate,l,a,gain,scale,shift=(z.contiguous() for z in
        (branch_output,ada_gate,writer_logits,delta,next_gain,scale,shift))
    wd,wu,ww=next_down.to(dtype),next_up.to(dtype),next_write.to(dtype)
    with torch.autocast('cuda',enabled=False):
        nc,inv=_write_norm_inplace(h,value,gate,l,a,gain,eps,dtype==torch.bfloat16,native_math)
        if projection and dtype==torch.bfloat16 and b*t>=8192:
            from .e8_projection_v2 import projection_controls
            pre,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
            hidden=hidden.reshape(*h.shape[:-1],next_down.shape[0])
            control=control.reshape(*h.shape[:-1],2)
        else:
            pre=F.linear(nc,wd)/2
            hidden=F.silu(pre)
            control=F.linear(nc,ww)/2
        if reuse_branch_output:
            # NC has been fully consumed by both control projections. Explicit
            # reuse avoids Inductor retaining it through the later V mutation
            # while allocating a second equally sized logits buffer.
            _up_into_nc(nc,hidden,wu)
            logits=nc
            _read_into_branch_output(value,h,gain,inv,logits,scale,shift,mult,eps,native_math)
            out=value
        else:
            logits=F.linear(hidden,wu)
            if native_math:
                from .e8_native_reader_math_v4 import native_modulated_output
                out=native_modulated_output(h,gain,inv,logits,scale,shift,mult,eps)
            else:
                out=_read_forward(h,gain,inv,logits,scale,shift,mult,1,eps)
    return h,out,control
