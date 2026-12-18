"""Fractional spectral-power optimizer for JiT matrix parameters.

The matrix update follows the ``Muon^p`` idea from
https://arxiv.org/abs/2606.13867.  For ``power=0.5`` it maps a momentum
matrix ``G = U S V^T`` to ``U sqrt(S) V^T`` using a matmul-only polynomial
iteration, then normalizes the update to unit RMS.  Non-matrix and model I/O
parameters retain AdamW updates.

Fused JiT projections are split by their logical meaning before applying the
spectral transform: QKV into three matrices and SwiGLU ``w12`` into two.
AdaLN modulation remains on AdamW because it is a zero-initialized conditional
gain path rather than an ordinary hidden transform.
"""

from typing import Dict, Iterable, Optional, Sequence

import torch
from mmcv.runner.optimizer.builder import OPTIMIZER_BUILDERS, OPTIMIZERS
from mmcv.utils import build_from_cfg
from torch.optim import Optimizer
from torch.optim import _functional as optim_functional


def _half_power_update(
        matrix: torch.Tensor,
        steps: int = 6,
        coefficient_x: float = 3.0,
        coefficient_y: float = -0.795918,
        eps: float = 1e-7) -> torch.Tensor:
    """Approximate the singular-value half power of a 2-D matrix.

    The returned tensor has unit RMS.  CUDA matmuls use BF16, while CPU uses
    FP32 so the routine remains testable on hosts without BF16 acceleration.
    """
    if matrix.ndim != 2:
        raise ValueError(
            f'fractional spectral power expects a 2-D tensor, got {matrix.shape}')
    if steps < 1:
        raise ValueError(f'steps must be positive, got {steps}')

    transpose = matrix.shape[0] > matrix.shape[1]
    source = matrix.mT if transpose else matrix
    compute_dtype = torch.bfloat16 if source.is_cuda else torch.float32
    x = source.to(dtype=compute_dtype)
    x = x / (source.float().norm() + eps)
    y = x.clone()
    gram_x = x @ x.mT

    # At a fixed point the singular values satisfy y^4 == x^2, hence
    # y == sqrt(x).  The coefficients enlarge the useful convergence range.
    for _ in range(steps):
        gram_y = y @ y.mT
        residual = gram_y @ gram_y - gram_x
        y = y - residual @ (coefficient_x * x + coefficient_y * y)

    if transpose:
        y = y.mT
    scale = y.numel() ** 0.5 / (y.float().norm() + eps)
    return (y * scale).to(dtype=matrix.dtype)


def _semantic_half_power_update(
        matrix: torch.Tensor,
        chunks: int,
        steps: int,
        coefficient_x: float,
        coefficient_y: float,
        eps: float) -> torch.Tensor:
    """Transform each logical matrix in a fused parameter independently."""
    if chunks < 1 or matrix.shape[0] % chunks:
        raise ValueError(
            f'cannot split shape {tuple(matrix.shape)} into {chunks} row chunks')
    if chunks == 1:
        return _half_power_update(
            matrix, steps, coefficient_x, coefficient_y, eps)
    return torch.cat([
        _half_power_update(part, steps, coefficient_x, coefficient_y, eps)
        for part in matrix.chunk(chunks, dim=0)
    ], dim=0)


@OPTIMIZERS.register_module()
class MuonPowerAdamW(Optimizer):
    """Muon^0.5 for hidden matrices and AdamW for auxiliary parameters."""

    def __init__(
            self,
            params: Iterable,
            lr: float = 2e-4,
            momentum: float = 0.9,
            nesterov: bool = True,
            power: float = 0.5,
            power_steps: int = 5,
            power_coefficient_x: float = 3.0,
            power_coefficient_y: float = -0.795918,
            betas: Sequence[float] = (0.9, 0.95),
            eps: float = 1e-8,
            power_eps: float = 1e-7,
            weight_decay: float = 0.0,
            aux_fused: bool = True,
            muon_lr_scale: float = 0.1,
            debug_check_finite: bool = False):
        if lr < 0:
            raise ValueError(f'lr must be non-negative, got {lr}')
        if not 0 <= momentum < 1:
            raise ValueError(f'momentum must be in [0, 1), got {momentum}')
        if power != 0.5:
            raise ValueError(
                'the matmul-only implementation currently supports power=0.5; '
                f'got {power}')
        if len(betas) != 2 or not all(0 <= beta < 1 for beta in betas):
            raise ValueError(f'invalid AdamW betas: {betas}')
        if muon_lr_scale <= 0:
            raise ValueError(
                f'muon_lr_scale must be positive, got {muon_lr_scale}')
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            power=power,
            power_steps=power_steps,
            power_coefficient_x=power_coefficient_x,
            power_coefficient_y=power_coefficient_y,
            betas=tuple(betas),
            eps=eps,
            power_eps=power_eps,
            weight_decay=weight_decay,
            aux_fused=aux_fused,
            muon_lr_scale=muon_lr_scale,
            debug_check_finite=debug_check_finite,
            use_muon_power=False,
            semantic_chunks=1,
            parameter_name='<unnamed>')
        super().__init__(params, defaults)

    def _step_adamw_group(self, group: Dict) -> None:
        params = []
        grads = []
        exp_avgs = []
        exp_avg_sqs = []
        state_steps = []
        fused = bool(group['aux_fused'])

        for parameter in group['params']:
            grad = parameter.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError('MuonPowerAdamW does not support sparse gradients')
            if torch.is_complex(parameter):
                raise RuntimeError('MuonPowerAdamW does not support complex parameters')
            fused = fused and parameter.is_cuda
            state = self.state[parameter]
            if not state:
                step_device = parameter.device if parameter.is_cuda else 'cpu'
                state['step'] = torch.zeros(
                    (), dtype=torch.float32, device=step_device)
                state['exp_avg'] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format)
                state['exp_avg_sq'] = torch.zeros_like(
                    parameter, memory_format=torch.preserve_format)
            params.append(parameter)
            grads.append(grad)
            exp_avgs.append(state['exp_avg'])
            exp_avg_sqs.append(state['exp_avg_sq'])
            state_steps.append(state['step'])

        if not params:
            return
        optim_functional.adamw(
            params,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            state_steps,
            foreach=False,
            capturable=False,
            differentiable=False,
            fused=fused,
            grad_scale=None,
            found_inf=None,
            has_complex=False,
            amsgrad=False,
            beta1=group['betas'][0],
            beta2=group['betas'][1],
            lr=group['lr'],
            weight_decay=group['weight_decay'],
            eps=group['eps'],
            maximize=False)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if not group['use_muon_power']:
                self._step_adamw_group(group)
                continue

            for parameter in group['params']:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.ndim != 2:
                    raise RuntimeError(
                        'MuonPower parameter groups require 2-D parameters, '
                        f'got {tuple(grad.shape)}')
                state = self.state[parameter]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(
                        grad, memory_format=torch.preserve_format)
                momentum_buffer = state['momentum_buffer']
                momentum_buffer.mul_(group['momentum']).add_(grad)
                direction = momentum_buffer
                if group['nesterov']:
                    direction = grad.add(
                        momentum_buffer, alpha=group['momentum'])
                if (group['debug_check_finite'] and
                        not torch.isfinite(direction).all().item()):
                    raise FloatingPointError(
                        'non-finite MuonPower input direction for '
                        f'{group["parameter_name"]}')
                update = _semantic_half_power_update(
                    direction,
                    chunks=group['semantic_chunks'],
                    steps=group['power_steps'],
                    coefficient_x=group['power_coefficient_x'],
                    coefficient_y=group['power_coefficient_y'],
                    eps=group['power_eps'])
                if (group['debug_check_finite'] and
                        not torch.isfinite(update).all().item()):
                    raise FloatingPointError(
                        'non-finite MuonPower transformed update for '
                        f'{group["parameter_name"]}')
                if group['weight_decay']:
                    parameter.mul_(1 - group['lr'] * group['weight_decay'])
                parameter.add_(update, alpha=-group['lr'])
        return loss


def _semantic_chunks(parameter_name: str) -> int:
    if parameter_name.endswith('attn.qkv.weight'):
        return 3
    if parameter_name.endswith('mlp.w12.weight'):
        return 2
    if parameter_name.endswith('adaLN_modulation.1.weight'):
        return 6
    return 1


@OPTIMIZER_BUILDERS.register_module()
class MuonPowerOptimizerConstructor:
    """Route hidden block matrices to Muon^0.5 and everything else to AdamW."""

    def __init__(self, optimizer_cfg: Dict, paramwise_cfg: Optional[Dict] = None):
        if paramwise_cfg:
            raise ValueError(
                'MuonPowerOptimizerConstructor owns parameter routing and does '
                'not accept paramwise_cfg')
        self.optimizer_cfg = optimizer_cfg.copy()
        self.matrix_parameter_patterns = tuple(
            self.optimizer_cfg.pop('matrix_parameter_patterns', ('blocks.', )))
        self.adamw_parameter_patterns = tuple(
            self.optimizer_cfg.pop(
                'adamw_parameter_patterns', ('adaLN_modulation.', )))
        self.muon_lr_scale = self.optimizer_cfg.get('muon_lr_scale', 0.1)

    def __call__(self, model: torch.nn.Module) -> Optimizer:
        if hasattr(model, 'module'):
            model = model.module

        spectral_groups = []
        auxiliary_parameters = []
        spectral_names = []
        auxiliary_names = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            is_hidden_matrix = (
                parameter.ndim == 2 and
                any(pattern in name for pattern in self.matrix_parameter_patterns) and
                not any(
                    pattern in name
                    for pattern in self.adamw_parameter_patterns))
            if is_hidden_matrix:
                chunks = _semantic_chunks(name)
                if parameter.shape[0] % chunks:
                    raise ValueError(
                        f'{name} with shape {tuple(parameter.shape)} cannot use '
                        f'{chunks} semantic chunks')
                spectral_groups.append(dict(
                    params=[parameter],
                    lr=self.optimizer_cfg['lr'] * self.muon_lr_scale,
                    use_muon_power=True,
                    semantic_chunks=chunks,
                    parameter_name=name))
                spectral_names.append(name)
            else:
                auxiliary_parameters.append(parameter)
                auxiliary_names.append(name)

        if not spectral_groups:
            raise ValueError(
                'no hidden matrix parameters matched patterns '
                f'{self.matrix_parameter_patterns}')
        if auxiliary_parameters:
            spectral_groups.append(dict(
                params=auxiliary_parameters,
                use_muon_power=False,
                semantic_chunks=1,
                parameter_name='<adamw-auxiliary>'))

        optimizer_cfg = self.optimizer_cfg.copy()
        optimizer_cfg['params'] = spectral_groups
        optimizer = build_from_cfg(optimizer_cfg, OPTIMIZERS)
        optimizer.muon_parameter_names = tuple(spectral_names)
        optimizer.auxiliary_parameter_names = tuple(auxiliary_names)
        return optimizer


__all__ = [
    'MuonPowerAdamW',
    'MuonPowerOptimizerConstructor',
    '_half_power_update',
    '_semantic_half_power_update',
]
