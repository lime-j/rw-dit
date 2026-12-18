"""Standalone no-grad native E8 inference with no logits and explicit H/V reuse.

No shared backend imports this experiment. Only exclusively owned internal H
and, optionally, V may mutate. Unsupported shapes/dtypes raise; dispatch-level
fallback belongs to a future caller, not this fixed-shape prototype.
"""
import torch
from .e8_inference_inplace_v4 import _write_norm_inplace
from .e8_projection_v2 import projection_controls
from .e8_native_norm_v4 import native_norm_input

_compiled={}


def _owned(tensor,name):
    if isinstance(tensor,torch.nn.Parameter) or tensor.requires_grad or tensor.grad_fn is not None:
        raise ValueError(name+' must be detached and must not be a model parameter')
    if tensor._base is not None or not tensor.is_contiguous():
        raise ValueError(name+' must own contiguous storage')


def _shape(x,gain,down,up,write,scale,shift,*,allowed_batches=(128,)):
    if (x.ndim!=3 or x.shape[0] not in allowed_batches
            or x.shape[1] not in (256,288) or x.shape[2]!=1536
            or (x.shape[0]*x.shape[1])%8):
        raise ValueError(f'standalone candidate requires B in {allowed_batches}, T256/288, D1536, complete M8 tiles')
    if not x.is_cuda or x.dtype!=torch.float32 or gain.dtype!=torch.float32:
        raise ValueError('requires CUDA FP32 carrier and gain')
    b,t,_=x.shape
    if gain.shape!=(2,768) or down.shape!=(24,1536) or up.shape!=(1536,24) or write.shape!=(2,1536):
        raise ValueError('requires two D768 streams and rank24 projections')
    if scale.shape!=(b,768) or shift.shape!=(b,768):raise ValueError('modulation shape mismatch')
    if scale.dtype!=torch.bfloat16 or shift.dtype!=torch.bfloat16:raise ValueError('modulation must remain BF16')
    if any(z.device!=x.device or not z.is_contiguous() for z in (x,gain,down,up,write,scale,shift)):
        raise ValueError('all inputs must be contiguous on the same CUDA device')
    if any(z.dtype not in (torch.float32,torch.bfloat16) for z in (down,up,write)):
        raise ValueError('projection weights must remain FP32 or native BF16')


def _require_inference():
    if torch.is_grad_enabled():raise RuntimeError('standalone E8 inference requires no_grad')
    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda')!=torch.bfloat16:
        raise ValueError('standalone candidate requires native BF16 CUDA autocast')


@torch.library.custom_op('lakonlab::e8_native_inference_read_reuse_value_v9',mutates_args={'value'})
def _read_into_value(value:torch.Tensor,x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
                     hidden:torch.Tensor,up:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
                     mult:float,eps:float)->None:
    """Caller promises V is consumed and private; custom op returns no alias."""
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack
    import cuda.bindings.driver as cuda
    from .e8_native_reader_no_logits_v7 import UpDirectionNoLogits,_validate
    _validate(x,gain,inv,hidden,up,scale,shift)
    b,t,_=x.shape;n=b*t
    if value.shape!=(b,t,768) or value.dtype!=torch.bfloat16 or value.device!=x.device or not value.is_contiguous():
        raise ValueError('owned value must be contiguous BF16[B,T,768] on the same device')
    # V is the output. Debug pointer is dead in this frozen false specialization.
    tensors=(x.view(n,1536),gain,inv.view(n,2),hidden,up,scale,shift,value.view(n,768),value.view(n,768))
    views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream);key=(x.device.index,b,t,float(mult),float(eps))
    if key not in _compiled:
        _compiled[key]=cute.compile(UpDirectionNoLogits(),*views,t,mult,eps,False,stream)
    _compiled[key](*views,stream)


@_read_into_value.register_fake
def _read_into_value_fake(value,x,gain,inv,hidden,up,scale,shift,mult,eps):
    if value.shape!=(*x.shape[:-1],768) or value.dtype!=torch.bfloat16:
        raise ValueError('owned value must be BF16[B,T,768]')
    return None


def native_gated_inference_no_logits_inplace(h,value,gate,writer_logits,delta,
        gain,down,up,write,scale,shift,mult=2.,eps=1e-6,projection=True,*,internal_disposable=False,reuse_branch_output=True,native_math=True):
    """Return (same H, read, control); read aliases V iff reuse is requested.

    ``internal_disposable=True`` promises H and reused V have no consumer of
    their old contents after this writer. It does not authorize external model
    inputs or parameter mutation. The writer consumes V before CuTe overwrites it.
    """
    if torch.is_grad_enabled():raise RuntimeError('standalone E8 inference requires no_grad')
    if not internal_disposable:raise ValueError('explicit internal disposable ownership promise required')
    if not projection or not native_math:raise ValueError('standalone candidate requires projection=True and native_math=True')
    _owned(h,'carrier')
    if reuse_branch_output:_owned(value,'reused value')
    _require_inference();_shape(h,gain,down,up,write,scale,shift)
    b,t,_=h.shape
    if value.shape!=(b,t,768) or gate.shape!=(b,768) or writer_logits.shape!=(b,t,2) or delta.shape!=(b,1):
        raise ValueError('writer input shape mismatch')
    if any(z.dtype!=torch.bfloat16 for z in (value,gate,writer_logits,delta)):
        raise ValueError('writer operands must remain native BF16')
    if any(z.device!=h.device or not z.is_contiguous() for z in (value,gate,writer_logits,delta)):
        raise ValueError('writer operands must be contiguous on the carrier device')
    if not torch.compiler.is_compiling():
        other=(value,gate,writer_logits,delta,gain,down,up,write,scale,shift)
        if any(torch._C._overlaps(h,z) for z in other):raise ValueError('carrier must not alias any other input')
        if reuse_branch_output and any(torch._C._overlaps(value,z) for z in other[1:]):
            raise ValueError('reused value must not alias any other input or parameter')
    with torch.autocast('cuda',enabled=False):
        wd,wu,ww=down.bfloat16(),up.bfloat16(),write.bfloat16()
        nc,inv=_write_norm_inplace(h,value,gate,writer_logits,delta,gain,eps,True,True)
        _,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
        if reuse_branch_output:
            _read_into_value(value,h,gain,inv,hidden,wu,scale,shift,mult,eps)
            out=value
        else:
            from .e8_native_reader_no_logits_v7 import native_reader_no_logits
            out=native_reader_no_logits(h,gain,inv,hidden,wu,scale,shift,mult,eps)
    return h,out,control.reshape(b,t,2)


@torch.library.custom_op('lakonlab::e8_native_inference_initial_no_logits_v9',mutates_args=())
def _initial_read(x:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
                  write:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,mult:float,eps:float
                  )->tuple[torch.Tensor,torch.Tensor]:
    from .e8_native_reader_no_logits_v7 import native_reader_no_logits
    with torch.autocast('cuda',enabled=False):
        wd,wu,ww=down.bfloat16(),up.bfloat16(),write.bfloat16()
        nc,inv=native_norm_input(x,gain,eps,True)
        _,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
        out=native_reader_no_logits(x,gain,inv,hidden,wu,scale,shift,mult,eps)
    return out,control.reshape(*x.shape[:-1],2)


@_initial_read.register_fake
def _initial_read_fake(x,gain,down,up,write,scale,shift,mult,eps):
    return x.new_empty((*x.shape[:-1],768),dtype=torch.bfloat16),x.new_empty((*x.shape[:-1],2),dtype=torch.bfloat16)


def native_initial_inference_no_logits(x,gain,down,up,write,scale,shift,mult=2.,eps=1e-6):
    """Initial reader never mutates its source and allocates an ordinary output."""
    _require_inference();_shape(x,gain,down,up,write,scale,shift)
    return _initial_read(x,gain,down,up,write,scale,shift,mult,eps)
