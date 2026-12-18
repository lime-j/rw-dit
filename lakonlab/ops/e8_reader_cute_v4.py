"""Experimental CuTe rank-24 up projection + calibrated E8 direction reader.

Uses explicit BF16 shared logits, preserving their global backward cache.
Native RMS inverse statistics and the existing down/writer controls stay inputs.
Requires CuTe DSL; no existing backend imports this research module. The best
microkernel has only a small win and does not reproduce native calibration's
reduction tree; it is not approved for model integration.
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.utils
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import llvm
import cuda.bindings.driver as cuda


@dsl_user_op
def _mul(a, b, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type, [cutlass.Float32(a).ir_value(loc=loc,ip=ip),
                                  cutlass.Float32(b).ir_value(loc=loc,ip=ip)],
        'mul.rn.f32 $0, $1, $2;', '=f,f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc,ip=ip))


@dsl_user_op
def _add(a, b, *, loc=None, ip=None):
    return cutlass.Float32(llvm.inline_asm(
        cutlass.Float32.mlir_type, [cutlass.Float32(a).ir_value(loc=loc,ip=ip),
                                  cutlass.Float32(b).ir_value(loc=loc,ip=ip)],
        'add.rn.f32 $0, $1, $2;', '=f,f,f', has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc,ip=ip))


class UpDirection:
    def __init__(self, tile=256, warps=8, rows=8):
        self.tile=tile
        self.warps=warps
        self.rows=rows

    @cute.jit
    def __call__(self, x:cute.Tensor, gain:cute.Tensor, inv:cute.Tensor,
                 hidden:cute.Tensor, up:cute.Tensor, scale:cute.Tensor,
                 shift:cute.Tensor, logits:cute.Tensor, out:cute.Tensor,
                 tokens:cutlass.Constexpr, stream:cuda.CUstream):
        mma=cute.make_tiled_mma(
            cute.nvgpu.warp.MmaF16BF16Op(cutlass.BFloat16,cutlass.Float32,(16,8,16)),
            cute.make_layout((1,self.warps,1)))
        self.kernel(x,gain,inv,hidden,up,scale,shift,logits,out,mma,tokens).launch(
            grid=(x.shape[0]//self.rows,1,1),block=(32*self.warps,1,1),stream=stream)

    @cute.kernel
    def kernel(self, x:cute.Tensor, gain:cute.Tensor, inv:cute.Tensor,
               hidden:cute.Tensor, up:cute.Tensor, scale:cute.Tensor,
               shift:cute.Tensor, logits:cute.Tensor, out:cute.Tensor,
               mma:cute.TiledMma, tokens:cutlass.Constexpr):
        tid,_,_=cute.arch.thread_idx()
        block,_,_=cute.arch.block_idx()
        lane=tid%32
        warp=tid//32
        smem=cutlass.utils.SmemAllocator()
        # MMA lanes address several rows at once. Eight extra BF16 elements
        # shift adjacent rows across banks rather than repeating bank zero.
        if cutlass.const_expr(self.rows==8):
            # Padding would exceed the exact 24-KiB/four-CTA shared-memory
            # boundary. XOR row-address bits into low column bank bits instead.
            saved_layout=cute.make_composed_layout(cute.make_swizzle(3,3,6),0,
                cute.make_layout((8,1536),stride=(1536,1)))
        else:
            saved_layout=cute.make_layout((self.rows,1536),stride=(1544,1))
        saved=smem.allocate_tensor(cutlass.BFloat16,saved_layout,16)
        thread_mma=mma.get_slice(tid)
        # These views define fragment types/layouts only. Loads below use
        # explicit logical coordinates and zero-pad rank24 to MMA rank32.
        av=cute.make_tensor(hidden.iterator,cute.make_layout((16,32),stride=(32,1)))
        bv=cute.make_tensor(up.iterator,cute.make_layout((self.tile,32),stride=(32,1)))
        cv=cute.make_tensor(logits.iterator,cute.make_layout((16,self.tile),stride=(self.tile,1)))
        ra=mma.make_fragment_A(thread_mma.partition_A(av))
        rb=mma.make_fragment_B(thread_mma.partition_B(bv))
        rc=mma.make_fragment_C(thread_mma.partition_C(cv))
        ca=thread_mma.partition_A(cute.make_identity_tensor((16,32)))
        cb=thread_mma.partition_B(cute.make_identity_tensor((self.tile,32)))
        cc=thread_mma.partition_C(cute.make_identity_tensor((16,self.tile)))
        for i in cutlass.range_constexpr(cute.size(ra)):
            row,k=ca[i]
            ra[i]=cutlass.BFloat16(0)
            if k<24 and row<self.rows:
                ra[i]=hidden[block*self.rows+row,k]
        for tile in range(1536//self.tile):
            for i in cutlass.range_constexpr(cute.size(rb)):
                col,k=cb[i]
                rb[i]=cutlass.BFloat16(0)
                if k<24:
                    rb[i]=up[tile*self.tile+col,k]
            rc.fill(0.)
            cute.gemm(mma,rc,ra,rb,rc)
            for i in cutlass.range_constexpr(cute.size(rc)):
                row,col=cc[i]
                value=cutlass.BFloat16(rc[i])
                if row<self.rows:
                    saved[row,tile*self.tile+col]=value
        cute.arch.sync_threads()
        # Warp consumers hold only one row of mixed FP32 values (24/lane),
        # keeping the full16-row tensor out of the register working set.
        mixed=cute.make_rmem_tensor((24,),cutlass.Float32)
        for row_step in range(self.rows//self.warps):
            local_row=row_step*self.warps+warp
            row=block*self.rows+local_row
            i0=inv[row,0]
            i1=inv[row,1]
            sum_m=cutlass.Float32(0)
            sum_r=cutlass.Float32(0)
            for j in cutlass.range_constexpr(24):
                c=j*32+lane
                n0=_mul(_mul(x[row,c],i0),gain[0,c])
                n1=_mul(_mul(x[row,768+c],i1),gain[1,c])
                l0=cutlass.Float32(saved[local_row,c])
                l1=cutlass.Float32(saved[local_row,768+c])
                # Warp-per-row consumers write contiguous cache values. The
                # MMA producer's lane layout would scatter these global stores.
                logits[row,c]=cutlass.BFloat16(l0)
                logits[row,768+c]=cutlass.BFloat16(l1)
                s0=cutlass.BFloat16(1./(1.+cute.math.exp(-l0)))
                s1=cutlass.BFloat16(1./(1.+cute.math.exp(-l1)))
                a0=cutlass.Float32(cutlass.BFloat16(_mul(2.,cutlass.Float32(s0))))
                a1=cutlass.Float32(cutlass.BFloat16(_mul(2.,cutlass.Float32(s1))))
                value=_mul(.5,_add(_mul(a0,n0),_mul(a1,n1)))
                ref=_mul(.5,_add(n0,n1))
                mixed[j]=value
                sum_m=_add(sum_m,_mul(value,value))
                sum_r=_add(sum_r,_mul(ref,ref))
            sum_m=cute.arch.warp_reduction(sum_m,lambda a,b:_add(a,b))
            sum_r=cute.arch.warp_reduction(sum_r,lambda a,b:_add(a,b))
            am=cute.math.sqrt(cute.arch.fmax(sum_m/768.,1e-12))
            ar=cute.math.sqrt(cute.arch.fmax(sum_r/768.,1e-12))
            factor=ar/am
            for j in cutlass.range_constexpr(24):
                c=j*32+lane
                sc=cutlass.Float32(cutlass.BFloat16(_add(1.,cutlass.Float32(scale[row//tokens,c]))))
                value=_add(_mul(_mul(mixed[j],factor),sc),cutlass.Float32(shift[row//tokens,c]))
                out[row,c]=cutlass.BFloat16(value)


_compiled={}


def reader_up_direction_cute(x,gain,inv,hidden,up,scale,shift,tile=256,warps=8,rows=8):
    """Return BF16 modulated output and saved logits; forward-only experiment."""
    b,t,kd=x.shape
    if kd!=1536 or b*t not in (32768,36864) or up.shape!=(1536,24):
        raise ValueError('prototype supports only measured JiT-B rank24 shapes')
    if (tile,warps,rows) not in ((128,4,16),(256,8,16),(256,8,8)):
        raise ValueError('only the explicitly investigated layouts are supported')
    if any(a.dtype!=torch.float32 for a in (x,gain,inv)):
        raise ValueError('native residual/statistics/gain must remain FP32')
    if any(a.dtype!=torch.bfloat16 for a in (hidden,up,scale,shift)):
        raise ValueError('projection and modulation inputs must remain BF16')
    logits=torch.empty_like(x,dtype=torch.bfloat16)
    out=torch.empty((b,t,768),device=x.device,dtype=torch.bfloat16)
    tensors=[x.view(-1,1536),gain,inv.view(-1,2),hidden.view(-1,24),up,scale,shift,logits.view(-1,1536),out.view(-1,768)]
    views=[from_dlpack(a.detach(),assumed_align=16) for a in tensors]
    stream=cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    key=(b,t,tile,warps,rows)
    if key not in _compiled:
        _compiled[key]=cute.compile(UpDirection(tile,warps,rows),*views,t,stream)
    _compiled[key](*views,stream)
    return out,logits
