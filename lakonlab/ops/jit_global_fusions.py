"""Training fusions for the pure-global JiT-B attention/MLP path.

The operators in this module intentionally fuse the bandwidth-bound work
around the large GEMMs while leaving the GEMMs themselves to cuBLAS/Triton
autotuning:

* SwiGLU activation, gating and dropout (including the matching backward);
* QKV layout conversion, Q/K RMSNorm, RoPE and the final attention-dtype cast;
* the corresponding Q/K RMSNorm and RoPE backward, including norm-weight
  reductions.

Both operators are opt-in.  Unsupported devices, dtypes or shapes use the
ordinary PyTorch reference path so importing LakonLab remains safe on CPU.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only installs.
    triton = None
    tl = None


_HEAD_DIM = 64


def is_supported_fused_swiglu_dropout(x12: torch.Tensor) -> bool:
    return (
        triton is not None
        and x12.is_cuda
        and x12.dtype in (torch.float16, torch.bfloat16)
        and x12.ndim >= 2
        and x12.shape[-1] % 2 == 0
    )


def is_supported_fused_qkv_qknorm_rope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        prefix_tokens: int) -> bool:
    if triton is None or not qkv.is_cuda:
        return False
    if qkv.dtype not in (torch.float16, torch.bfloat16):
        return False
    if qkv.ndim != 5 or qkv.shape[2] != 3 or qkv.shape[-1] != _HEAD_DIM:
        return False
    if q_weight.shape != (_HEAD_DIM,) or k_weight.shape != (_HEAD_DIM,):
        return False
    if q_weight.dtype != torch.float32 or k_weight.dtype != torch.float32:
        return False
    if q_weight.device != qkv.device or k_weight.device != qkv.device:
        return False
    if freqs_cos.device != qkv.device or freqs_sin.device != qkv.device:
        return False
    if freqs_cos.shape != freqs_sin.shape or freqs_cos.ndim != 2:
        return False
    if freqs_cos.shape[-1] != _HEAD_DIM:
        return False
    tokens = qkv.shape[1]
    return prefix_tokens >= 0 and freqs_cos.shape[0] == tokens - prefix_tokens


if triton is not None:

    @triton.jit
    def _swiglu_dropout_forward_kernel(
            x12, seed, output,
            numel: tl.constexpr, hidden: tl.constexpr,
            p: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < numel
        rows = offsets // hidden
        cols = offsets - rows * hidden
        base = rows * (2 * hidden) + cols
        gate = tl.load(x12 + base, mask=valid, other=0.0).to(tl.float32)
        value = tl.load(
            x12 + base + hidden, mask=valid, other=0.0).to(tl.float32)
        sigmoid = tl.sigmoid(gate)
        result = gate * sigmoid * value
        if p > 0.0:
            random_seed = tl.load(seed).to(tl.uint32)
            keep = tl.rand(random_seed, offsets.to(tl.uint32)) >= p
            result = tl.where(keep, result / (1.0 - p), 0.0)
        tl.store(output + offsets, result, mask=valid)


    @triton.jit
    def _swiglu_dropout_backward_kernel(
            x12, seed, grad_output, grad_x12,
            numel: tl.constexpr, hidden: tl.constexpr,
            p: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        valid = offsets < numel
        rows = offsets // hidden
        cols = offsets - rows * hidden
        base = rows * (2 * hidden) + cols
        gate = tl.load(x12 + base, mask=valid, other=0.0).to(tl.float32)
        value = tl.load(
            x12 + base + hidden, mask=valid, other=0.0).to(tl.float32)
        grad = tl.load(
            grad_output + offsets, mask=valid, other=0.0).to(tl.float32)
        if p > 0.0:
            random_seed = tl.load(seed).to(tl.uint32)
            keep = tl.rand(random_seed, offsets.to(tl.uint32)) >= p
            grad = tl.where(keep, grad / (1.0 - p), 0.0)
        sigmoid = tl.sigmoid(gate)
        silu = gate * sigmoid
        silu_grad = sigmoid * (1.0 + gate * (1.0 - sigmoid))
        tl.store(grad_x12 + base, grad * value * silu_grad, mask=valid)
        tl.store(
            grad_x12 + base + hidden, grad * silu, mask=valid)


    @torch.library.triton_op(
        "lakonlab::swiglu_dropout_forward", mutates_args={})
    def _swiglu_dropout_forward(
            x12: torch.Tensor,
            seed: torch.Tensor,
            p: float) -> torch.Tensor:
        x12 = x12.contiguous()
        hidden = x12.shape[-1] // 2
        output = torch.empty(
            (*x12.shape[:-1], hidden), device=x12.device, dtype=x12.dtype)
        numel = output.numel()
        torch.library.wrap_triton(_swiglu_dropout_forward_kernel)[
            (triton.cdiv(numel, 256),)
        ](
            x12, seed, output,
            numel=numel,
            hidden=hidden,
            p=p,
            BLOCK=256,
            num_warps=4,
        )
        return output


    @torch.library.triton_op(
        "lakonlab::swiglu_dropout_backward", mutates_args={})
    def _swiglu_dropout_backward(
            x12: torch.Tensor,
            seed: torch.Tensor,
            grad_output: torch.Tensor,
            p: float) -> torch.Tensor:
        x12 = x12.contiguous()
        grad_output = grad_output.contiguous()
        hidden = x12.shape[-1] // 2
        numel = grad_output.numel()
        grad_x12 = torch.empty_like(x12)
        torch.library.wrap_triton(_swiglu_dropout_backward_kernel)[
            (triton.cdiv(numel, 256),)
        ](
            x12, seed, grad_output, grad_x12,
            numel=numel,
            hidden=hidden,
            p=p,
            BLOCK=256,
            num_warps=4,
        )
        return grad_x12


    def _setup_swiglu_context(ctx, inputs, output):
        del output
        x12, seed, p = inputs
        ctx.save_for_backward(x12, seed)
        ctx.p = p


    def _swiglu_backward(ctx, grad_output):
        x12, seed = ctx.saved_tensors
        grad_x12 = _swiglu_dropout_backward(
            x12, seed, grad_output, ctx.p)
        return grad_x12, None, None


    _swiglu_dropout_forward.register_autograd(
        _swiglu_backward, setup_context=_setup_swiglu_context)


    @triton.jit
    def _qkv_qknorm_rope_forward_kernel(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            query, key, value, inv_q, inv_k,
            TOTAL_ROWS: tl.constexpr, TOKENS: tl.constexpr,
            HEADS: tl.constexpr,
            PREFIX_TOKENS: tl.constexpr, EPS: tl.constexpr,
            BLOCK_ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
        rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        dims = tl.arange(0, BLOCK_D)
        valid = rows < TOTAL_ROWS
        token_head = rows % (TOKENS * HEADS)
        token = token_head // HEADS
        head = token_head % HEADS
        batch = rows // (TOKENS * HEADS)

        qkv_base = ((batch * TOKENS + token) * 3 * HEADS + head) * BLOCK_D
        offsets = qkv_base[:, None] + dims[None, :]
        mask = valid[:, None]
        q = tl.load(qkv + offsets, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(
            qkv + offsets + HEADS * BLOCK_D,
            mask=mask, other=0.0).to(tl.float32)
        v = tl.load(
            qkv + offsets + 2 * HEADS * BLOCK_D,
            mask=mask, other=0.0)
        q_inv = tl.rsqrt(tl.sum(q * q, axis=1) / BLOCK_D + EPS)
        k_inv = tl.rsqrt(tl.sum(k * k, axis=1) / BLOCK_D + EPS)

        # Match RMSNorm.forward exactly: normalize in fp32, round to the
        # activation dtype, then multiply by the fp32 norm weight.
        q_hat = (q * q_inv[:, None]).to(qkv.dtype.element_ty)
        k_hat = (k * k_inv[:, None]).to(qkv.dtype.element_ty)
        q_norm = q_hat.to(tl.float32) * tl.load(q_weight + dims)[None, :]
        k_norm = k_hat.to(tl.float32) * tl.load(k_weight + dims)[None, :]

        paired_dims = tl.where(dims % 2 == 0, dims + 1, dims - 1)
        paired_offsets = qkv_base[:, None] + paired_dims[None, :]
        q_paired = tl.load(
            qkv + paired_offsets, mask=mask, other=0.0).to(tl.float32)
        k_paired = tl.load(
            qkv + paired_offsets + HEADS * BLOCK_D,
            mask=mask, other=0.0).to(tl.float32)
        q_hat_paired = (q_paired * q_inv[:, None]).to(qkv.dtype.element_ty)
        k_hat_paired = (k_paired * k_inv[:, None]).to(qkv.dtype.element_ty)
        q_norm_paired = (
            q_hat_paired.to(tl.float32)
            * tl.load(q_weight + paired_dims)[None, :])
        k_norm_paired = (
            k_hat_paired.to(tl.float32)
            * tl.load(k_weight + paired_dims)[None, :])
        rotate_sign = tl.where(dims % 2 == 0, -1.0, 1.0)

        spatial_token = token - PREFIX_TOKENS
        is_prefix = token < PREFIX_TOKENS
        rope_offsets = spatial_token[:, None] * BLOCK_D + dims[None, :]
        cosine = tl.load(
            freqs_cos + rope_offsets,
            mask=mask & ~is_prefix[:, None], other=1.0)
        sine = tl.load(
            freqs_sin + rope_offsets,
            mask=mask & ~is_prefix[:, None], other=0.0)
        q_out = q_norm * cosine + rotate_sign * q_norm_paired * sine
        k_out = k_norm * cosine + rotate_sign * k_norm_paired * sine

        output_rows = (batch * HEADS + head) * TOKENS + token
        output_offsets = output_rows[:, None] * BLOCK_D + dims[None, :]
        tl.store(query + output_offsets, q_out, mask=mask)
        tl.store(key + output_offsets, k_out, mask=mask)
        tl.store(value + output_offsets, v, mask=mask)
        tl.store(inv_q + output_rows, q_inv, mask=valid)
        tl.store(inv_k + output_rows, k_inv, mask=valid)


    @triton.jit
    def _qkv_qknorm_rope_backward_kernel(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            inv_q, inv_k, grad_query, grad_key, grad_value, grad_qkv,
            partial_q, partial_k,
            TOTAL_ROWS: tl.constexpr, TOKENS: tl.constexpr,
            HEADS: tl.constexpr, ROW_BLOCKS: tl.constexpr,
            PREFIX_TOKENS: tl.constexpr,
            BLOCK_ROWS: tl.constexpr, BLOCK_D: tl.constexpr):
        block_id = tl.program_id(0)
        rows = block_id * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
        dims = tl.arange(0, BLOCK_D)
        valid = rows < TOTAL_ROWS
        token_head = rows % (TOKENS * HEADS)
        token = token_head // HEADS
        head = token_head % HEADS
        batch = rows // (TOKENS * HEADS)
        output_rows = (batch * HEADS + head) * TOKENS + token
        output_offsets = output_rows[:, None] * BLOCK_D + dims[None, :]
        mask = valid[:, None]
        qkv_base = ((batch * TOKENS + token) * 3 * HEADS + head) * BLOCK_D
        qkv_offsets = qkv_base[:, None] + dims[None, :]

        grad_q = tl.load(
            grad_query + output_offsets, mask=mask, other=0.0).to(tl.float32)
        grad_k = tl.load(
            grad_key + output_offsets, mask=mask, other=0.0).to(tl.float32)
        grad_v = tl.load(
            grad_value + output_offsets, mask=mask, other=0.0)
        paired_dims = tl.where(dims % 2 == 0, dims + 1, dims - 1)
        paired_output_offsets = (
            output_rows[:, None] * BLOCK_D + paired_dims[None, :])
        grad_q_paired = tl.load(
            grad_query + paired_output_offsets,
            mask=mask, other=0.0).to(tl.float32)
        grad_k_paired = tl.load(
            grad_key + paired_output_offsets,
            mask=mask, other=0.0).to(tl.float32)
        rotate_sign = tl.where(dims % 2 == 0, -1.0, 1.0)

        spatial_token = token - PREFIX_TOKENS
        is_prefix = token < PREFIX_TOKENS
        rope_offsets = spatial_token[:, None] * BLOCK_D + dims[None, :]
        cosine = tl.load(
            freqs_cos + rope_offsets,
            mask=mask & ~is_prefix[:, None], other=1.0)
        sine = tl.load(
            freqs_sin + rope_offsets,
            mask=mask & ~is_prefix[:, None], other=0.0)
        # R^T g = cos * g - sin * rotate_half(g).
        grad_q_norm = grad_q * cosine - rotate_sign * grad_q_paired * sine
        grad_k_norm = grad_k * cosine - rotate_sign * grad_k_paired * sine

        q = tl.load(
            qkv + qkv_offsets, mask=mask, other=0.0).to(tl.float32)
        k = tl.load(
            qkv + qkv_offsets + HEADS * BLOCK_D,
            mask=mask, other=0.0).to(tl.float32)
        q_inv = tl.load(inv_q + output_rows, mask=valid, other=0.0)
        k_inv = tl.load(inv_k + output_rows, mask=valid, other=0.0)
        q_hat = q * q_inv[:, None]
        k_hat = k * k_inv[:, None]
        grad_q_hat = (
            grad_q_norm * tl.load(q_weight + dims)[None, :]
        ).to(qkv.dtype.element_ty)
        grad_k_hat = (
            grad_k_norm * tl.load(k_weight + dims)[None, :]
        ).to(qkv.dtype.element_ty)
        grad_q_hat = grad_q_hat.to(tl.float32)
        grad_k_hat = grad_k_hat.to(tl.float32)
        q_projection = tl.sum(grad_q_hat * q_hat, axis=1) / BLOCK_D
        k_projection = tl.sum(grad_k_hat * k_hat, axis=1) / BLOCK_D
        grad_q_input = q_inv[:, None] * (
            grad_q_hat - q_hat * q_projection[:, None])
        grad_k_input = k_inv[:, None] * (
            grad_k_hat - k_hat * k_projection[:, None])

        tl.store(grad_qkv + qkv_offsets, grad_q_input, mask=mask)
        tl.store(
            grad_qkv + qkv_offsets + HEADS * BLOCK_D,
            grad_k_input, mask=mask)
        tl.store(
            grad_qkv + qkv_offsets + 2 * HEADS * BLOCK_D,
            grad_v, mask=mask)

        partial_offsets = dims * ROW_BLOCKS + block_id
        q_hat_rounded = q_hat.to(qkv.dtype.element_ty).to(tl.float32)
        k_hat_rounded = k_hat.to(qkv.dtype.element_ty).to(tl.float32)
        tl.store(
            partial_q + partial_offsets,
            tl.sum(grad_q_norm * q_hat_rounded, axis=0))
        tl.store(
            partial_k + partial_offsets,
            tl.sum(grad_k_norm * k_hat_rounded, axis=0))


    @torch.library.triton_op(
        "lakonlab::qkv_qknorm_rope_forward_v7", mutates_args={})
    def _qkv_qknorm_rope_forward(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            freqs_cos: torch.Tensor,
            freqs_sin: torch.Tensor,
            prefix_tokens: int,
            eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = qkv.contiguous()
        batch, tokens, _, heads, head_dim = qkv.shape
        output_shape = (batch, heads, tokens, head_dim)
        query = torch.empty(output_shape, device=qkv.device, dtype=qkv.dtype)
        key = torch.empty_like(query)
        value = torch.empty_like(query)
        inv_q = torch.empty(
            output_shape[:-1], device=qkv.device, dtype=torch.float32)
        inv_k = torch.empty_like(inv_q)
        total_rows = batch * heads * tokens
        block_rows = 32
        torch.library.wrap_triton(_qkv_qknorm_rope_forward_kernel)[
            (triton.cdiv(total_rows, block_rows),)
        ](
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            query, key, value, inv_q, inv_k,
            TOTAL_ROWS=total_rows,
            TOKENS=tokens,
            HEADS=heads,
            PREFIX_TOKENS=prefix_tokens,
            EPS=eps,
            BLOCK_ROWS=block_rows,
            BLOCK_D=head_dim,
            num_warps=8,
        )
        return query, key, value, inv_q, inv_k


    @torch.library.triton_op(
        "lakonlab::qkv_qknorm_rope_backward_v7", mutates_args={})
    def _qkv_qknorm_rope_backward(
            qkv: torch.Tensor,
            q_weight: torch.Tensor,
            k_weight: torch.Tensor,
            freqs_cos: torch.Tensor,
            freqs_sin: torch.Tensor,
            inv_q: torch.Tensor,
            inv_k: torch.Tensor,
            grad_query: torch.Tensor,
            grad_key: torch.Tensor,
            grad_value: torch.Tensor,
            prefix_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = qkv.contiguous()
        grad_query = grad_query.contiguous()
        grad_key = grad_key.contiguous()
        grad_value = grad_value.contiguous()
        batch, tokens, _, heads, head_dim = qkv.shape
        total_rows = batch * heads * tokens
        grad_qkv = torch.empty_like(qkv)
        block_rows = 32
        row_blocks = triton.cdiv(total_rows, block_rows)
        partial_q = torch.empty(
            (head_dim, row_blocks), device=qkv.device, dtype=torch.float32)
        partial_k = torch.empty_like(partial_q)
        torch.library.wrap_triton(_qkv_qknorm_rope_backward_kernel)[
            (row_blocks,)
        ](
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            inv_q, inv_k, grad_query, grad_key, grad_value, grad_qkv,
            partial_q, partial_k,
            TOTAL_ROWS=total_rows,
            TOKENS=tokens,
            HEADS=heads,
            ROW_BLOCKS=row_blocks,
            PREFIX_TOKENS=prefix_tokens,
            BLOCK_ROWS=block_rows,
            BLOCK_D=head_dim,
            num_warps=8,
        )
        return grad_qkv, partial_q.sum(dim=1), partial_k.sum(dim=1)


    def _setup_qkv_context(ctx, inputs, output):
        (
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            prefix_tokens, _eps,
        ) = inputs
        _query, _key, _value, inv_q, inv_k = output
        ctx.save_for_backward(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin, inv_q, inv_k)
        ctx.prefix_tokens = prefix_tokens
        ctx.mark_non_differentiable(inv_q, inv_k)


    def _qkv_backward(
            ctx, grad_query, grad_key, grad_value, _grad_inv_q, _grad_inv_k):
        (
            qkv, q_weight, k_weight, freqs_cos, freqs_sin, inv_q, inv_k,
        ) = ctx.saved_tensors
        grad_qkv, grad_q_weight, grad_k_weight = _qkv_qknorm_rope_backward(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            inv_q, inv_k, grad_query, grad_key, grad_value,
            ctx.prefix_tokens)
        return (
            grad_qkv, grad_q_weight, grad_k_weight,
            None, None, None, None,
        )


    _qkv_qknorm_rope_forward.register_autograd(
        _qkv_backward, setup_context=_setup_qkv_context)


def fused_swiglu_dropout(
        x12: torch.Tensor,
        p: float = 0.0,
        training: bool = True) -> torch.Tensor:
    """Fuse ``silu(gate) * value`` with dropout for ``[..., 2H]`` input."""
    effective_p = float(p) if training else 0.0
    if not 0.0 <= effective_p < 1.0:
        raise ValueError(f'dropout probability must be in [0, 1), got {p}.')
    if not is_supported_fused_swiglu_dropout(x12):
        gate, value = x12.chunk(2, dim=-1)
        return F.dropout(
            F.silu(gate) * value, p=effective_p, training=effective_p > 0.0)
    seed = torch.randint(
        0, 2**31 - 1, (), device=x12.device, dtype=torch.int64)
    return _swiglu_dropout_forward(x12, seed, effective_p)


def _qkv_qknorm_rope_reference(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        prefix_tokens: int,
        eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)

    def rms_norm(x, weight):
        output = x.float() * torch.rsqrt(
            x.float().pow(2).mean(dim=-1, keepdim=True) + eps)
        return output.to(x.dtype) * weight

    query = rms_norm(query, q_weight)
    key = rms_norm(key, k_weight)
    if prefix_tokens:
        prefix_shape = (prefix_tokens, freqs_cos.shape[-1])
        cosine = torch.cat([
            torch.ones(prefix_shape, device=freqs_cos.device, dtype=freqs_cos.dtype),
            freqs_cos,
        ], dim=0)
        sine = torch.cat([
            torch.zeros(prefix_shape, device=freqs_sin.device, dtype=freqs_sin.dtype),
            freqs_sin,
        ], dim=0)
    else:
        cosine, sine = freqs_cos, freqs_sin
    query = query * cosine + _rotate_half(query) * sine
    key = key * cosine + _rotate_half(key) * sine
    return query.to(value.dtype), key.to(value.dtype), value


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    paired = x.reshape(*x.shape[:-1], -1, 2)
    first, second = paired.unbind(dim=-1)
    return torch.stack((-second, first), dim=-1).flatten(-2)


def fused_qkv_qknorm_rope(
        qkv: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        freqs_cos: torch.Tensor,
        freqs_sin: torch.Tensor,
        prefix_tokens: int = 0,
        eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse JiT QKV layout, Q/K RMSNorm, RoPE and attention-dtype cast.

    ``qkv`` must have shape ``[B, N, 3, H, 64]``.  ``freqs_cos`` and
    ``freqs_sin`` contain spatial frequencies only; prefix tokens implicitly
    use cosine one and sine zero.
    """
    if not is_supported_fused_qkv_qknorm_rope(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin, prefix_tokens):
        return _qkv_qknorm_rope_reference(
            qkv, q_weight, k_weight, freqs_cos, freqs_sin,
            prefix_tokens, eps)
    query, key, value, _inv_q, _inv_k = _qkv_qknorm_rope_forward(
        qkv, q_weight, k_weight, freqs_cos, freqs_sin,
        prefix_tokens, eps)
    return query, key, value


__all__ = [
    'fused_qkv_qknorm_rope',
    'fused_swiglu_dropout',
    'is_supported_fused_qkv_qknorm_rope',
    'is_supported_fused_swiglu_dropout',
]
