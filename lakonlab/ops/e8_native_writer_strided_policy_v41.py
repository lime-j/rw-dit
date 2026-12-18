"""Private exact-stride policy for the measured T256 context-boundary writer.

The T288 unconditional candidate was slower and is deliberately not selected.
No shared dispatch is changed. Pass original G/gate views to this opaque entry.
"""
import torch
from . import e8_native_writer_backward_partial_v4 as _original
from . import e8_native_writer_backward_strided_v41 as _strided


def _use_strided(h,value,gate,logits,delta,g,row_tile):
    return (row_tile==8 and h.shape==(128,256,1536) and g.shape==h.shape
            and value.shape==(128,256,768) and gate.shape==(128,768)
            and logits.shape==(128,256,2) and delta.shape==(128,1)
            and h.is_cuda and all(z.device==h.device for z in (value,gate,logits,delta,g))
            and h.dtype==torch.float32 and g.dtype==torch.float32
            and all(z.dtype==torch.bfloat16 for z in (value,gate,logits,delta))
            and g.stride()==(442368,1536,1) and gate.stride() in ((768,1),(4608,1)))


@torch.library.custom_op('lakonlab::e8_native_gated_writer_backward_selective_v41',mutates_args=())
def native_gated_writer_backward_selective(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,
        logits:torch.Tensor,delta:torch.Tensor,g:torch.Tensor,row_tile:int=8
        )->tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    """Same five-output native writer ABI; only the measured strided site changes."""
    if _use_strided(h,value,gate,logits,delta,g,row_tile):
        return _strided.native_gated_writer_backward_strided(h,value,gate,logits,delta,g,row_tile)
    return _original.native_gated_writer_backward_partial(h,value,gate,logits,delta,g,row_tile)


@native_gated_writer_backward_selective.register_fake
def _fake(h,value,gate,logits,delta,g,row_tile=8):
    return tuple(v.new_empty(v.shape) for v in (h,value,gate,logits,delta))
