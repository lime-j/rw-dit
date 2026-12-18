"""Official JiT and SiT+REPA training losses with per-timestep loss logging."""

import torch

from .upstream import repa_module


def jit_loss(model, images, labels, *, dtype=torch.bfloat16):
    system = model.module if hasattr(model, 'module') else model
    dropped = system.drop_labels(labels) if system.training else labels
    t = system.sample_t(images.shape[0], device=images.device).view(-1, 1, 1, 1)
    noise = torch.randn_like(images) * system.noise_scale
    z = t * images + (1.0 - t) * noise
    denominator = (1.0 - t).clamp_min(system.t_eps)
    target = (images - z) / denominator

    with torch.autocast(images.device.type, dtype=dtype, enabled=images.is_cuda):
        pred = model(z, dropped, t=t.flatten())
        velocity = (pred - z) / denominator
        per_sample = (target - velocity).square().mean((1, 2, 3))

    mean_loss = per_sample.mean()
    terms = {'diffusion': mean_loss.detach(), 'repa': per_sample.new_zeros(())}
    return mean_loss, per_sample.detach(), (1.0 - t.flatten()).detach(), terms


def repa_loss(model, latent, labels, teacher):
    capture = {}

    def forward(x, t, **kw):
        capture['t'] = t.detach()
        with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.is_cuda):
            out, zs = model(x, t, **kw)
        return out.float(), [z.float() for z in zs]

    loss_fn = repa_module('loss').SILoss(
        prediction='v', path_type='linear', weighting='uniform'
    )
    denoising, projection = loss_fn(forward, latent, {'y': labels}, zs=[teacher])
    total = denoising.mean() + 0.5 * projection
    terms = {'diffusion': denoising.mean().detach(), 'repa': projection.detach()}
    return total, denoising.detach(), capture['t'], terms
