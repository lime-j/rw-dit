"""Experimental inference reader with exact discrete BF16 sigmoid lookup.

The MMA, carrier arithmetic, native reduction tree and BF16 rounding boundaries
match e8_native_reader_no_logits_v7. Only sigmoid(BF16) -> BF16 is replaced
by the exhaustive 65536-entry mathematical table. The table is not a model
parameter cache. No production dispatch imports this private candidate.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt, _native_warp_sum
from .e8_sigmoid_lut_cute_v42 import sigmoid_bf16_lut, sigmoid_table


class UpDirectionNoLogitsLUT:
    @cute.jit
    def __call__(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
                 hidden:cute.Tensor,up:cute.Tensor,scale:cute.Tensor,shift:cute.Tensor,
                 table:cute.Tensor,out:cute.Tensor,debug_logits:cute.Tensor,tokens:cutlass.Constexpr,
                 mult:cutlass.Constexpr,eps:cutlass.Constexpr,debug:cutlass.Constexpr,
                 stream:cuda.CUstream):
        mma=cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16,cutlass.Float32,(16,8,16)),
            cute.make_layout((1,8,1)))
        self.kernel(x,gain,inv,hidden,up,scale,shift,table,out,debug_logits,mma,tokens,mult,eps,debug).launch(
            grid=(x.shape[0]//8,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
               hidden:cute.Tensor,up:cute.Tensor,scale:cute.Tensor,shift:cute.Tensor,
               table:cute.Tensor,out:cute.Tensor,debug_logits:cute.Tensor,mma:cute.TiledMma,
               tokens:cutlass.Constexpr,mult:cutlass.Constexpr,eps:cutlass.Constexpr,
               debug:cutlass.Constexpr):
        tid,_,_=cute.arch.thread_idx();block,_,_=cute.arch.block_idx()
        lane,warp=tid%32,tid//32;row=block*8+warp
        smem=cutlass.utils.SmemAllocator()
        saved=smem.allocate_tensor(cutlass.BFloat16,
            cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((8,1536),stride=(1536,1))),16)
        thread_mma=mma.get_slice(tid)
        # These views define fragment layouts only. All actual loads/stores
        # use explicit logical indices, padding rank24/M8 to rank32/M16.
        av=cute.make_tensor(hidden.iterator,cute.make_layout((16,32),stride=(32,1)))
        bv=cute.make_tensor(up.iterator,cute.make_layout((256,32),stride=(32,1)))
        cv=cute.make_tensor(out.iterator,cute.make_layout((16,256),stride=(256,1)))
        ra=mma.make_fragment_A(thread_mma.partition_A(av))
        rb=mma.make_fragment_B(thread_mma.partition_B(bv))
        rc=mma.make_fragment_C(thread_mma.partition_C(cv))
        ca=thread_mma.partition_A(cute.make_identity_tensor((16,32)))
        cb=thread_mma.partition_B(cute.make_identity_tensor((256,32)))
        cc=thread_mma.partition_C(cute.make_identity_tensor((16,256)))
        for j in cutlass.range_constexpr(cute.size(ra)):
            mr,k=ca[j];ra[j]=cutlass.BFloat16(0.)
            if mr<8 and k<24:ra[j]=hidden[block*8+mr,k]
        for tile in range(6):
            for j in cutlass.range_constexpr(cute.size(rb)):
                col,k=cb[j];rb[j]=cutlass.BFloat16(0.)
                if k<24:rb[j]=up[tile*256+col,k]
            rc.fill(0.)
            cute.gemm(mma,rc,ra,rb,rc)
            for j in cutlass.range_constexpr(cute.size(rc)):
                mr,col=cc[j]
                if mr<8:saved[mr,tile*256+col]=cutlass.BFloat16(rc[j])
        cute.arch.sync_threads()
        # Normalized carrier values are first loaded after the MMA phase.
        # Only mixed[24] must survive both native width reductions.
        mixed=cute.make_rmem_tensor((24,),cutlass.Float32)
        pm=cute.make_rmem_tensor((4,),cutlass.Float32)
        pr=cute.make_rmem_tensor((4,),cutlass.Float32)
        i0,i1=inv[row,0],inv[row,1]
        for j in cutlass.range_constexpr(24):
            c=lane*4+j%4+(j//4)*128
            n0=_mul(_mul(x[row,c],i0),gain[0,c])
            n1=_mul(_mul(x[row,768+c],i1),gain[1,c])
            l0,l1=cutlass.Float32(saved[warp,c]),cutlass.Float32(saved[warp,768+c])
            if cutlass.const_expr(debug):
                debug_logits[row,c]=cutlass.BFloat16(l0)
                debug_logits[row,768+c]=cutlass.BFloat16(l1)
            s0=sigmoid_bf16_lut(l0,table)
            s1=sigmoid_bf16_lut(l1,table)
            a0=cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
            a1=cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
            m=_mul(.5,_add(_mul(a0,n0),_mul(a1,n1)))
            r=_mul(.5,_add(n0,n1));mixed[j]=m
            if cutlass.const_expr(j<4):pm[j%4],pr[j%4]=_mul(m,m),_mul(r,r)
            else:
                pm[j%4]=_add(pm[j%4],_mul(m,m))
                pr[j%4]=_add(pr[j%4],_mul(r,r))
        mm=_mul(_native_warp_sum(pm,lane),1./768)
        rr=_mul(_native_warp_sum(pr,lane),1./768)
        am=_sqrt(cute.arch.fmax(mm,eps*eps));ar=_sqrt(cute.arch.fmax(rr,eps*eps))
        ratio=_div(ar,cute.arch.fmax(am,eps))
        for j in cutlass.range_constexpr(24):
            c=lane*4+j%4+(j//4)*128
            factor=cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
            shifted=_add(_mul(_mul(mixed[j],ratio),factor),cutlass.Float32(shift[row//tokens,c]))
            out[row,c]=cutlass.BFloat16(shifted)


_compiled={}


def _validate(x,gain,inv,hidden,up,scale,shift):
    if (x.ndim!=3 or x.shape[0] not in (128,256,512,1024,2048,4096)
            or x.shape[1] not in (256,288) or x.shape[2]!=1536
            or (x.shape[0]*x.shape[1])%8):
        raise ValueError('requires B128/256/512/1024/2048/4096, T256/288, two D768 streams and complete M8 tiles')
    b,t,_=x.shape
    if gain.shape!=(2,768) or inv.numel()!=2*b*t or hidden.shape!=(b*t,24) or up.shape!=(1536,24):
        raise ValueError('requires gain[2,768], inv[2N], hidden[N,24], up[1536,24]')
    if scale.shape!=(b,768) or shift.shape!=(b,768):raise ValueError('invalid modulation shape')
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)) or any(z.dtype!=torch.bfloat16 for z in (hidden,up,scale,shift)):
        raise ValueError('carrier/gain/inv remain FP32; projected/modulation operands remain BF16')
    if not x.is_cuda or any(z.device!=x.device or not z.is_contiguous() for z in (x,gain,inv,hidden,up,scale,shift)):
        raise ValueError('all inputs must be contiguous on the same CUDA device')


def _validate_out(out,x):
    if (out.shape!=(*x.shape[:-1],768) or out.dtype!=torch.bfloat16
            or out.device!=x.device or not out.is_contiguous()):
        raise ValueError('output must be matching contiguous BF16 [B,T,768]')


def _launch(x,gain,inv,hidden,up,scale,shift,mult,eps,debug,out=None):
    _validate(x,gain,inv,hidden,up,scale,shift)
    b,t,_=x.shape;n=b*t
    if out is None:
        out=hidden.new_empty((b,t,768))
    _validate_out(out,x)
    # Initialize before graph capture and guard compilation and launch for the
    # input device, even when the caller has another CUDA device selected.
    with torch.cuda.device(x.device):
        table=sigmoid_table(x.device)
        logits=hidden.new_empty((n,1536)) if debug else out.view(n,768)
        tensors=(x.view(n,1536),gain,inv.view(n,2),hidden,up,scale,shift,
                 table,out.view(n,768),logits)
        views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
        stream=cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        key=(x.device.index,b,t,float(mult),float(eps),debug)
        if key not in _compiled:
            _compiled[key]=cute.compile(UpDirectionNoLogitsLUT(),*views,t,mult,eps,debug,stream)
        _compiled[key](*views,stream)
    return out,logits


@torch.library.custom_op('lakonlab::e8_native_reader_no_logits_lut_v48',mutates_args=())
def native_reader_no_logits_lut(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        hidden:torch.Tensor,up:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
        mult:float=2.,eps:float=1e-6)->torch.Tensor:
    """Return BF16 inference output without allocating wide logits."""
    return _launch(x,gain,inv,hidden,up,scale,shift,mult,eps,False)[0]


@native_reader_no_logits_lut.register_fake
def _fake(x,gain,inv,hidden,up,scale,shift,mult=2.,eps=1e-6):
    _validate(x,gain,inv,hidden,up,scale,shift)
    return hidden.new_empty((*x.shape[:-1],768))


@torch.library.custom_op('lakonlab::e8_native_reader_no_logits_lut_debug_v48',mutates_args=())
def native_reader_no_logits_lut_debug(x:torch.Tensor,gain:torch.Tensor,inv:torch.Tensor,
        hidden:torch.Tensor,up:torch.Tensor,scale:torch.Tensor,shift:torch.Tensor,
        mult:float=2.,eps:float=1e-6)->tuple[torch.Tensor,torch.Tensor]:
    """Diagnostic-only additional native BF16 logits output, excluded from timing."""
    return _launch(x,gain,inv,hidden,up,scale,shift,mult,eps,True)


@native_reader_no_logits_lut_debug.register_fake
def _fake_debug(x,gain,inv,hidden,up,scale,shift,mult=2.,eps=1e-6):
    _validate(x,gain,inv,hidden,up,scale,shift)
    return hidden.new_empty((*x.shape[:-1],768)),hidden.new_empty((hidden.shape[0],1536))


@torch.library.custom_op('lakonlab::e8_native_reader_no_logits_lut_into_v48',mutates_args=('out',))
def native_reader_no_logits_lut_into(out:torch.Tensor,x:torch.Tensor,gain:torch.Tensor,
        inv:torch.Tensor,hidden:torch.Tensor,up:torch.Tensor,scale:torch.Tensor,
        shift:torch.Tensor,mult:float=2.,eps:float=1e-6)->None:
    """Write into the caller-owned BF16 output; input storage must not overlap."""
    _validate_out(out,x)
    if out.requires_grad or any(torch._C._overlaps(out,z) for z in (x,gain,inv,hidden,up,scale,shift)):
        raise ValueError('output must be detached and disjoint from read-only inputs')
    _launch(x,gain,inv,hidden,up,scale,shift,mult,eps,False,out=out)


@native_reader_no_logits_lut_into.register_fake
def _fake_into(out,x,gain,inv,hidden,up,scale,shift,mult=2.,eps=1e-6):
    _validate(x,gain,inv,hidden,up,scale,shift)
    _validate_out(out,x)
