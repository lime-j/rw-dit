"""Private inference-only rank24 up-projection and FP32 final direction read.

The existing pending writer/crop/RMS and down-projection/SiLU remain unchanged.
Only up-projection and final direction read fuse. BF16 logits live in 24 KiB
CTA shared memory, never in a full global-memory tensor. Scalar sigmoid and
BF16-table sigmoid are separate specializations for attribution. No production
dispatch imports this experiment; no backward is registered.
"""
import torch
import torch.nn.functional as F
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
import cuda.bindings.driver as cuda
from .e8_reader_cute_v4 import _mul, _add
from .e8_native_reader_cute_backward_v5 import _div, _sqrt, _native_warp_sum
from .e8_sigmoid_lut_cute_v42 import sigmoid_table, sigmoid_bf16_lut
from .e8_inference_tail_v4 import _write_crop_norm
from .e8_gated_writer_v3 import _types


class UpFinalDirectionNoLogits:
    @cute.jit
    def __call__(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
                 hidden:cute.Tensor,up:cute.Tensor,table:cute.Tensor,
                 out:cute.Tensor,debug_logits:cute.Tensor,debug_mixed:cute.Tensor,
                 debug_base:cute.Tensor,debug_stats:cute.Tensor,
                 mult:cutlass.Constexpr,eps:cutlass.Constexpr,debug:cutlass.Constexpr,
                 use_lut:cutlass.Constexpr,
                 stream:cuda.CUstream):
        mma=cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16,cutlass.Float32,(16,8,16)),
            cute.make_layout((1,8,1)))
        self.kernel(x,gain,inv,hidden,up,table,out,debug_logits,debug_mixed,debug_base,debug_stats,
                    mma,mult,eps,debug,use_lut).launch(
            grid=(x.shape[0]//8,1,1),block=(256,1,1),stream=stream)

    @cute.kernel
    def kernel(self,x:cute.Tensor,gain:cute.Tensor,inv:cute.Tensor,
               hidden:cute.Tensor,up:cute.Tensor,table:cute.Tensor,
               out:cute.Tensor,debug_logits:cute.Tensor,debug_mixed:cute.Tensor,
               debug_base:cute.Tensor,debug_stats:cute.Tensor,mma:cute.TiledMma,
               mult:cutlass.Constexpr,eps:cutlass.Constexpr,
               debug:cutlass.Constexpr,use_lut:cutlass.Constexpr):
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
            if cutlass.const_expr(use_lut):
                s0=sigmoid_bf16_lut(l0,table)
                s1=sigmoid_bf16_lut(l1,table)
            else:
                s0=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l0)))))
                s1=cutlass.Float32(cutlass.BFloat16(_div(1.,_add(1.,cute.math.exp(-l1)))))
            a0=cutlass.Float32(cutlass.BFloat16(_mul(mult,s0)))
            a1=cutlass.Float32(cutlass.BFloat16(_mul(mult,s1)))
            # Torch's two-branch mean initializes its reduction with +0.
            # Preserve this signed-zero behavior as well as FP32 subnormals.
            m=_mul(.5,_add(0.,_add(_mul(a0,n0),_mul(a1,n1))))
            r=_mul(.5,_add(0.,_add(n0,n1)));mixed[j]=m
            if cutlass.const_expr(debug):
                debug_mixed[row,c]=m
                debug_base[row,c]=r
            if cutlass.const_expr(j<4):pm[j%4],pr[j%4]=_mul(m,m),_mul(r,r)
            else:
                pm[j%4]=_add(pm[j%4],_mul(m,m))
                pr[j%4]=_add(pr[j%4],_mul(r,r))
        mm=_mul(_native_warp_sum(pm,lane),1./768)
        rr=_mul(_native_warp_sum(pr,lane),1./768)
        am=_sqrt(cute.arch.fmax(mm,eps*eps));ar=_sqrt(cute.arch.fmax(rr,eps*eps))
        ratio=_div(ar,cute.arch.fmax(am,eps))
        if cutlass.const_expr(debug):
            if lane==0:
                debug_stats[row,0]=mm
                debug_stats[row,1]=rr
                debug_stats[row,2]=am
                debug_stats[row,3]=ar
                debug_stats[row,4]=ratio
        for j in cutlass.range_constexpr(24):
            c=lane*4+j%4+(j//4)*128
            # The final read is FP32: do not add identity AdaLN or a BF16 cast.
            out[row,c]=_mul(mixed[j],ratio)


_compiled={}


def _validate_read(x,gain,inv,hidden,up):
    if (x.ndim!=3 or x.shape[0] not in (128,256,512,1024,2048,4096)
            or x.shape[1] not in (256,288) or x.shape[2]!=1536
            or (x.shape[0]*x.shape[1])%8):
        raise ValueError('requires B128/256/512/1024/2048/4096, T256/288, D1536 and complete M8 tiles')
    b,t,_=x.shape
    if gain.shape!=(2,768) or inv.numel()!=2*b*t or hidden.shape!=(b*t,24) or up.shape!=(1536,24):
        raise ValueError('requires gain[2,768], inv[2N], hidden[N,24], up[1536,24]')
    if any(z.dtype!=torch.float32 for z in (x,gain,inv)) or any(z.dtype!=torch.bfloat16 for z in (hidden,up)):
        raise ValueError('carrier/gain/inv remain FP32; hidden/up remain BF16')
    if not x.is_cuda or any(z.device!=x.device or not z.is_contiguous() for z in (x,gain,inv,hidden,up)):
        raise ValueError('all inputs must be contiguous on the same CUDA device')


def final_reader_no_logits(x,gain,inv,hidden,up,mult=2.,eps=1e-6,*,use_lut=False,debug=False):
    """Private launch; diagnostic allocations exist only when debug=True."""
    _validate_read(x,gain,inv,hidden,up)
    b,t,_=x.shape;n=b*t
    out=x.new_empty((b,t,768))
    logits=hidden.new_empty((n,1536)) if debug else hidden
    mixed=x.new_empty((n,768)) if debug else out.view(n,768)
    base=torch.empty_like(mixed) if debug else mixed
    stats=x.new_empty((n,5)) if debug else mixed
    with torch.cuda.device(x.device):
        table=sigmoid_table(x.device) if use_lut else hidden.view(-1)
        tensors=(x.view(n,1536),gain,inv.view(n,2),hidden,up,table,out.view(n,768),logits,mixed,base,stats)
        views=[from_dlpack(z.detach(),assumed_align=16) for z in tensors]
        stream=cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream)
        key=(x.device.index,b,t,float(mult),float(eps),bool(debug),bool(use_lut))
        if key not in _compiled:
            _compiled[key]=cute.compile(UpFinalDirectionNoLogits(),*views,mult,eps,debug,use_lut,stream)
        _compiled[key](*views,stream)
    return (out,logits,mixed,base,stats) if debug else out


@torch.library.custom_op('lakonlab::e8_inference_tail_no_logits_v49',mutates_args=())
def _tail(h:torch.Tensor,value:torch.Tensor,gate:torch.Tensor,logits:torch.Tensor,
          delta:torch.Tensor,gain:torch.Tensor,down:torch.Tensor,up:torch.Tensor,
          crop:int,mult:float,eps:float,use_lut:bool)->torch.Tensor:
    with torch.autocast('cuda',enabled=False),torch.cuda.device(h.device):
        b,t,_=h.shape;out_t=t-crop
        y=h.new_empty((b,out_t,1536));nc=y.new_empty(y.shape,dtype=torch.bfloat16)
        inv=h.new_empty((b*out_t*2,))
        mul,upd=_types(value,gate,logits)
        _write_crop_norm[(b*out_t*2,)](
            h,value,gate,logits,delta,gain,y,nc,inv,t,out_t,b*t,crop,eps,mul,upd,
            num_warps=4,enable_fp_fusion=False)
        hidden=F.silu(F.linear(nc,down.to(torch.bfloat16))/2)
        return final_reader_no_logits(y,gain,inv,hidden.flatten(0,-2),up.to(torch.bfloat16),
                                      mult,eps,use_lut=use_lut)


@_tail.register_fake
def _fake(h,value,gate,logits,delta,gain,down,up,crop,mult,eps,use_lut):
    return h.new_empty((h.shape[0],h.shape[1]-crop,768))


def native_inference_tail_no_logits(h,value,gate,logits,delta,gain,down,up,
                                    crop=32,mult=2.,eps=1e-6,*,use_lut=False):
    """Strict opt-in experiment, with no ownership transfer or input mutation."""
    if torch.is_grad_enabled():raise RuntimeError('tail no-logits requires no_grad')
    if not torch.is_autocast_enabled('cuda') or torch.get_autocast_dtype('cuda')!=torch.bfloat16:
        raise ValueError('tail no-logits requires CUDA BF16 autocast')
    if (h.ndim!=3 or h.shape[0] not in (128,256,512,1024,2048,4096) or h.shape[1:]!=(288,1536)
            or h.dtype!=torch.float32 or crop not in (0,32)
            or (h.shape[0]*(h.shape[1]-crop))%8):
        raise ValueError('requires FP32 h[B128/256/512/1024/2048/4096,T288,D1536], crop 0 or 32, complete M8 tiles')
    b,t,_=h.shape
    expected=((b,t,768),(b,768),(b,t,2),(b,1),(2,768),(24,1536),(1536,24))
    tensors=(value,gate,logits,delta,gain,down,up)
    if any(z.shape!=shape for z,shape in zip(tensors,expected)):
        raise ValueError('invalid rank24 two-stream tail input shapes')
    if any(z.dtype!=torch.bfloat16 for z in (value,gate,logits)) or gain.dtype!=torch.float32:
        raise ValueError('value/gate/logits require BF16 and gain requires FP32')
    if any(z.dtype not in (torch.float32,torch.bfloat16) for z in (delta,down,up)):
        raise ValueError('delta and projection weights require FP32 or BF16')
    if not h.is_cuda or any(z.device!=h.device for z in tensors):
        raise ValueError('all inputs must share the CUDA device')
    h,value,gate,logits,delta,gain,down,up=(z.contiguous() for z in (h,*tensors))
    return _tail(h,value,gate,logits,delta,gain,down,up,crop,mult,eps,use_lut)
