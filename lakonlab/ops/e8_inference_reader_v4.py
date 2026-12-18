"""Inference-only E8 reader boundary releasing private low-rank scratch early."""
import torch
import torch.nn.functional as F
from .e8_native_norm_v4 import native_norm_input
from .e8_native_reader_math_v4 import native_modulated_output
from .e8_projection_v2 import projection_controls


@torch.library.custom_op('lakonlab::e8_inference_initial_read_v4',mutates_args=())
def _read(x:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
          write:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
          mult:float,eps:float,low_precision:bool)->tuple[torch.Tensor,torch.Tensor]:
    dtype=torch.bfloat16 if low_precision else torch.float32
    with torch.autocast('cuda',enabled=False):
        wd,wu,ww=down.to(dtype),up.to(dtype),write.to(dtype)
        nc,inv=native_norm_input(x,gain,eps,low_precision)
        if low_precision and x.shape[0]*x.shape[1]>=8192:
            _,hidden,control=projection_controls(nc.flatten(0,-2),wd,ww)
            hidden=hidden.reshape(*x.shape[:-1],down.shape[0])
            control=control.reshape(*x.shape[:-1],2)
        else:
            hidden=F.silu(F.linear(nc,wd)/2)
            control=F.linear(nc,ww)/2
        logits=F.linear(hidden,wu)
        return native_modulated_output(x,gain,inv,logits,scale,shift,mult,eps),control


@_read.register_fake
def _fake(x,gain,down,up,write,scale,shift,mult,eps,low_precision):
    dtype=torch.bfloat16 if low_precision else torch.float32
    return x.new_empty((*x.shape[:-1],768),dtype=dtype),x.new_empty((*x.shape[:-1],2),dtype=dtype)


def native_inference_initial_read(x,gain,down,up,write,scale,shift,mult=2.,eps=1e-6):
    if torch.is_grad_enabled():
        raise RuntimeError('initial E8 inference read requires no_grad')
    if not x.is_cuda or x.dtype!=torch.float32 or x.ndim!=3 or x.shape[-1]!=1536:
        raise ValueError('requires CUDA FP32 x[B,T,1536]')
    dtype=torch.get_autocast_dtype('cuda') if torch.is_autocast_enabled('cuda') else x.dtype
    if dtype not in (torch.float32,torch.bfloat16):
        raise ValueError('only FP32/BF16 projections are supported')
    return _read(x.contiguous(),gain.contiguous(),down,up,write,scale.contiguous(),shift.contiguous(),mult,eps,dtype==torch.bfloat16)
