"""Private BF16 sigmoid constant-table experiment.

Only valid for BF16 inputs whose sigmoid output is immediately rounded to
BF16. This is a mathematical constant table, never a parameter-value cache.
The 128 KiB table is held for the module/device lifetime, and is never written
after creation. Creation must precede CUDA graph capture.
"""
import threading
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda


_TABLES = {}
_TABLE_INIT_LOCK = threading.Lock()


def sigmoid_table(device):
    """Return the private, read-only 65536-entry CUDA BF16 mathematical table."""
    device = torch.device(device)
    if device.type != 'cuda':
        raise ValueError('CUDA device required')
    if device.index is None:
        device = torch.device('cuda', torch.cuda.current_device())
    # Warm calls have no lock, event, allocation, or stream synchronization.
    if device.index in _TABLES:
        return _TABLES[device.index]
    with _TABLE_INIT_LOCK:
        # Another thread may have completed initialization while we waited.
        if device.index not in _TABLES:
            with torch.cuda.device(device):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError('Initialize the BF16 sigmoid table before graph capture')
                with torch.no_grad(), torch.autocast('cuda', enabled=False):
                    bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
                    # Compare independently against frozen CuTe math in the
                    # complete discrete-domain proof, including every NaN byte.
                    table = torch.sigmoid(bits.view(torch.bfloat16)).detach()
                # The table is private: a caller on another stream cannot add
                # a dependency on its producer. Publish only completed data.
                torch.cuda.current_stream(device).synchronize()
                _TABLES[device.index] = table
    return _TABLES[device.index]


@cute.jit
def sigmoid_bf16_lut(value, table):
    index = cutlass.Int32(cutlass.BFloat16(value).bitcast(cutlass.Uint16))
    return cutlass.Float32(table[index])


class SigmoidLUTProbe:
    @cute.jit
    def __call__(self, x: cute.Tensor, table: cute.Tensor, out: cute.Tensor,
                 count: cutlass.Constexpr, stream: cuda.CUstream):
        self.kernel(x, table, out, count).launch(
            grid=((count + 2047) // 2048, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x: cute.Tensor, table: cute.Tensor, out: cute.Tensor,
               count: cutlass.Constexpr):
        tid, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        for j in cutlass.range_constexpr(8):
            index = block * 2048 + tid + j * 256
            if index < count:
                out[index] = cutlass.BFloat16(sigmoid_bf16_lut(x[index], table))


_compiled = {}


def sigmoid_lut_probe(x, out=None):
    if not x.is_cuda or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError('contiguous CUDA BF16 input required')
    if out is None:
        out = torch.empty_like(x)
    if (out.shape != x.shape or out.dtype != x.dtype or out.device != x.device
            or not out.is_contiguous()):
        raise ValueError('matching contiguous output required')
    table = sigmoid_table(x.device)
    views = [from_dlpack(v.detach().view(-1), assumed_align=16) for v in (x, table, out)]
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key = (x.device.index, x.numel())
    if key not in _compiled:
        _compiled[key] = cute.compile(SigmoidLUTProbe(), *views, x.numel(), stream)
    _compiled[key](*views, stream)
    return out
