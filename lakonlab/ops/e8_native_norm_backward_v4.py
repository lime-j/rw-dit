"""Native-order RMS VJP diagnostic primitive for the E8 FP32 carrier.

GN must already contain the graph's correctly ordered contributions. In a
combined reader/writer graph this is ((DB + DR) + DM) + DA; combining DR/DM
first loses information. Native GEMMs remain outside this primitive.

The gain reduction intentionally uses opaque native ATen sum, with a wide
temporary. This is a numerical oracle candidate, not a performance claim.
First-order backward only; an enclosing autograd.Function owns its VJP.
"""
import torch
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
from .e8_write_readnorm import _native_sum


@triton.jit
def _native_norm_vjp(X,W,I,G,CARRIER,DX,DW,N:tl.constexpr,D:tl.constexpr,
                     ADD_CARRIER:tl.constexpr,DIV_RN:tl.constexpr,C:tl.constexpr):
    rb=tl.program_id(0);branch=rb%2;c=tl.arange(0,C)
    x=tl.load(X+rb*D+c,c<D,0).to(tl.float32)
    w=tl.load(W+branch*D+c,c<D,0).to(tl.float32)
    g=tl.load(G+rb*D+c,c<D,0).to(tl.float32)
    inv=tl.load(I+rb).to(tl.float32)
    # mul_2, mul_3: gain's product and inverse-RMS's upstream derivative.
    dg=libdevice.mul_rn(g,libdevice.mul_rn(x,inv))
    gw=libdevice.mul_rn(g,w)
    dot=_native_sum(libdevice.mul_rn(gw,x),D,N)
    direct=libdevice.mul_rn(gw,inv)
    # Native rsqrt backward: (dot * -.5) * inv.pow(3), then mean VJP.
    inv3=libdevice.mul_rn(libdevice.mul_rn(inv,inv),inv)
    scale=libdevice.mul_rn(libdevice.mul_rn(dot,-.5),inv3)
    if DIV_RN:
        scale=tl.div_rn(scale,D)
    else:
        scale=libdevice.mul_rn(scale,1./D)
    radial=libdevice.mul_rn(scale,libdevice.mul_rn(x,2.))
    dx=libdevice.add_rn(direct,radial)
    if ADD_CARRIER:
        carrier=tl.load(CARRIER+rb*D+c,c<D,0).to(tl.float32)
        dx=libdevice.add_rn(dx,carrier)
    tl.store(DX+rb*D+c,dx,c<D)
    tl.store(DW+rb*D+c,dg,c<D)


@torch.library.triton_op('lakonlab::e8_native_norm_backward_products_v4',mutates_args={})
def native_norm_backward_products(x:torch.Tensor,gain:torch.Tensor,
                                  inv:torch.Tensor,gn:torch.Tensor,
                                  carrier:torch.Tensor|None=None,
                                  div_rn:bool=False)->tuple[torch.Tensor,torch.Tensor]:
    """Return native DX and full gain-gradient products (before ATen sum)."""
    if not x.is_cuda or x.shape[-1]!=1536 or gain.shape!=(2,768):
        raise ValueError('requires CUDA carrier [...,1536], gain[2,768]')
    if any(v.dtype!=torch.float32 for v in (x,gain,inv,gn)):
        raise ValueError('carrier, gain, inverse RMS and GN must remain FP32')
    if gn.shape!=x.shape or inv.numel()!=x.numel()//768:
        raise ValueError('GN/inverse RMS shape mismatch')
    if carrier is not None and (carrier.shape!=x.shape or carrier.dtype!=torch.float32):
        raise ValueError('optional carrier adjoint must match FP32 x')
    x,gain,inv,gn=(v.contiguous() for v in (x,gain,inv,gn))
    if carrier is not None:carrier=carrier.contiguous()
    dx,dw=torch.empty_like(x),torch.empty_like(x)
    rows=x.numel()//768
    torch.library.wrap_triton(_native_norm_vjp)[(rows,)](
        x,gain,inv,gn,carrier if carrier is not None else x,dx,dw,
        rows,768,carrier is not None,div_rn,1024,num_warps=4,
        enable_fp_fusion=False)
    return dx,dw


@torch.library.custom_op('lakonlab::e8_native_norm_gain_sum_v4',mutates_args={})
def _native_gain_sum(products:torch.Tensor)->torch.Tensor:
    return products.reshape(-1,2,768).sum(0)


@_native_gain_sum.register_fake
def _native_gain_sum_fake(products):
    return products.new_empty((2,768))


def native_norm_backward(x,gain,inv,gn,carrier=None):
    """First-order RMS VJP with graph-ordered FP32 GN and native gain sum."""
    dx,products=native_norm_backward_products(x,gain,inv,gn,carrier)
    return dx,_native_gain_sum(products)


def native_norm_backward_add_down(x,gain,inv,precombined,da,carrier=None):
    """Add separately BF16-rounded DA to precombined=(DB+DR)+DM."""
    return native_norm_backward(x,gain,inv,precombined+da.float(),carrier)
