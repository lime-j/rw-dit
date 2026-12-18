"""Inference-only reader sigmoid LUT policy; writer/projection remain native.

The lookup applies only to BF16 logits whose sigmoid is immediately rounded to
BF16. It does not cache model parameters or change their precision. H and V use
the same explicit disposable-storage contract as the previous v9 policy.
"""
import torch
from .e8_inference_inplace_v4 import _write_norm_inplace
from .e8_projection_v2 import projection_controls
from .e8_native_norm_v4 import native_norm_input
from .e8_native_inference_no_logits_v9 import _owned, _shape, _require_inference


def native_gated_inference_lut_inplace(h, value, gate, writer_logits, delta,
        gain, down, up, write, scale, shift, mult=2., eps=1e-6, projection=True, *,
        internal_disposable=False, reuse_branch_output=True, native_math=True,
        reader_lut=True, reader_rcp=False):
    if torch.is_grad_enabled():
        raise RuntimeError('E8 LUT inference requires no_grad')
    if not internal_disposable:
        raise ValueError('explicit internal disposable ownership promise required')
    if not projection or not native_math:
        raise ValueError('requires projection=True and native_math=True')
    _owned(h, 'carrier')
    if reuse_branch_output:
        _owned(value, 'reused value')
    _require_inference()
    allowed_batches=(128,256,512,1024,2048,4096) if reader_lut and not reader_rcp else (128,)
    _shape(h, gain, down, up, write, scale, shift,allowed_batches=allowed_batches)
    b, t, _ = h.shape
    if value.shape != (b,t,768) or gate.shape != (b,768) or writer_logits.shape != (b,t,2) or delta.shape != (b,1):
        raise ValueError('writer input shape mismatch')
    if any(z.dtype != torch.bfloat16 for z in (value,gate,writer_logits)):
        raise ValueError('value/gate/writer_logits must remain native BF16')
    if delta.dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('delta must retain its native FP32 or BF16 dtype')
    if any(z.device != h.device or not z.is_contiguous() for z in (value,gate,writer_logits,delta)):
        raise ValueError('writer operands must be contiguous on the carrier device')
    if not torch.compiler.is_compiling():
        other = (value,gate,writer_logits,delta,gain,down,up,write,scale,shift)
        if any(torch._C._overlaps(h,z) for z in other):
            raise ValueError('carrier must not alias any other input')
        if reuse_branch_output and any(torch._C._overlaps(value,z) for z in other[1:]):
            raise ValueError('reused value must not alias any other input or parameter')
    if reader_lut:
        from .e8_native_reader_no_logits_lut_v48 import native_reader_no_logits_lut as read
        from .e8_native_reader_no_logits_lut_v48 import native_reader_no_logits_lut_into as read_into
    else:
        from .e8_native_reader_no_logits_v7 import native_reader_no_logits as read
        from .e8_native_inference_no_logits_v9 import _read_into_value as read_into
    with torch.autocast('cuda', enabled=False):
        wd, wu, ww = down.bfloat16(), up.bfloat16(), write.bfloat16()
        nc, inv = _write_norm_inplace(h,value,gate,writer_logits,delta,gain,eps,True,True)
        _, hidden, control = projection_controls(nc.flatten(0,-2),wd,ww)
        if reuse_branch_output:
            read_into(value,h,gain,inv,hidden,wu,scale,shift,mult,eps)
            out = value
        else:
            out = read(h,gain,inv,hidden,wu,scale,shift,mult,eps)
    return h, out, control.reshape(b,t,2)


@torch.library.custom_op('lakonlab::e8_native_inference_initial_lut_v48', mutates_args=())
def _initial_read(x:torch.Tensor, gain:torch.Tensor, down:torch.Tensor, up:torch.Tensor,
                  write:torch.Tensor, scale:torch.Tensor, shift:torch.Tensor,
                  mult:float, eps:float) -> tuple[torch.Tensor,torch.Tensor]:
    from .e8_native_reader_no_logits_lut_v48 import native_reader_no_logits_lut
    with torch.autocast('cuda', enabled=False):
        wd, wu, ww = down.bfloat16(), up.bfloat16(), write.bfloat16()
        nc, inv = native_norm_input(x,gain,eps,True)
        _, hidden, control = projection_controls(nc.flatten(0,-2),wd,ww)
        out = native_reader_no_logits_lut(x,gain,inv,hidden,wu,scale,shift,mult,eps)
    return out, control.reshape(*x.shape[:-1],2)


@_initial_read.register_fake
def _initial_read_fake(x,gain,down,up,write,scale,shift,mult,eps):
    return (x.new_empty((*x.shape[:-1],768),dtype=torch.bfloat16),
            x.new_empty((*x.shape[:-1],2),dtype=torch.bfloat16))


def native_initial_inference_lut(x,gain,down,up,write,scale,shift,mult=2.,eps=1e-6):
    _require_inference()
    _shape(x,gain,down,up,write,scale,shift,allowed_batches=(128,256,512,1024,2048,4096))
    return _initial_read(x,gain,down,up,write,scale,shift,mult,eps)
