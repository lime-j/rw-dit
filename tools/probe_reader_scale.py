"""Read-only, all-layer reader amplitude/branch geometry checkpoint audit."""
import argparse
import json
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.probe_jit_residual_noise import load_model, sha256_file, write_json


def measure(module, residual, actual):
    k, d = module.num_branches, module.hidden_size
    raw = residual.float().unflatten(-1, (k, d))
    normalized = module._normalize(residual)
    z = normalized.unflatten(-1, (k, d)).float()
    gate = module.read_multiplier * torch.sigmoid(module.input_mix_weight_up(
        F.silu(module.input_mix_weight_down(normalized) / k))).unflatten(-1, (k, d))
    if module.read_mode == 'static':
        gate = gate * 0 + .5 * module.read_multiplier
    ref = z.mean(-2)
    mixed = (gate * z).mean(-2)
    rms = lambda x: x.square().mean(-1).sqrt()
    rr, rg = rms(ref), rms(mixed)
    expected = mixed
    if module.read_geometry == 'direction':
        expected = mixed * (rr.clamp_min(module.eps) / rg.clamp_min(module.eps))[..., None]
    elif module.read_geometry != 'full':
        raise ValueError('Only full and direction supported')
    torch.testing.assert_close(actual.float(), expected, atol=2e-6, rtol=2e-5)
    result = dict(reference_rms=rr, gated_rms=rg, actual_rms=rms(actual.float()),
                  gated_over_reference=rg / rr.clamp_min(1e-12),
                  reference_clamp=(rr < module.eps).float(), gated_clamp=(rg < module.eps).float(),
                  read_reference_cosine=F.cosine_similarity(mixed, ref, dim=-1),
                  reference_energy=rr.square())
    for kind, branches in [('raw', raw), ('normalized', z)]:
        for i in range(k):
            result[f'{kind}_branch{i}_rms'] = rms(branches[..., i, :])
        for i in range(k):
            for j in range(i + 1, k):
                result[f'{kind}_cosine{i}_{j}'] = F.cosine_similarity(branches[..., i, :], branches[..., j, :], dim=-1)
    diagonal = z.square().mean(-1).sum(-1) / k**2
    result['reference_diagonal_energy'] = diagonal
    result['reference_cross_energy'] = rr.square() - diagonal
    # Reduce tokens within each image; images remain the statistical unit.
    return {key: value.mean(1).cpu() for key, value in result.items()}


def main():
    p = argparse.ArgumentParser()
    for key in ('config', 'checkpoint', 'cache', 'output'):
        p.add_argument('--' + key, required=True)
    p.add_argument('--expected-step', type=int, default=250200)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--limit', type=int, default=256)
    p.add_argument('--sigmas', type=float, nargs='+', default=[.05,.15,.3,.5,.7,.9])
    a = p.parse_args()
    torch.set_num_threads(4)
    model, metadata = load_model(a, 'cuda:0')
    model.autocast_dtype = None
    metadata['runtime_overrides']['autocast_dtype'] = None
    for m in model.modules():
        if hasattr(m, 'joint_geometry'):
            m.joint_geometry = False
            m.fused_geometry = False
    data = torch.load(a.cache, map_location='cpu', weights_only=False)['validation']
    # Class-balanced subset if limited: cache contains two images per class.
    order = torch.argsort(data['labels'], stable=True)[:a.limit]
    clean = data['images'][order].float()/127.5-1
    labels = data['labels'][order]
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(87123))
    rows, captured, originals = [], {}, []
    for name, m in model.named_modules():
        if not hasattr(m, 'read_geometry') or not hasattr(m, 'mix'):
            continue
        old = m.mix
        originals.append((m, old, 'mix' in m.__dict__))
        def mix(residual, m=m, old=old, name=name):
            value, cache = old(residual)
            n = model.x_embedder.num_patches
            stats = measure(m, residual, value)
            # Recompute for spatial-only summaries (prefix included above in parity check).
            stats = measure(m, residual[:, -n:], value[:, -n:])
            captured.setdefault(name, []).append(stats)
            return value, cache
        m.mix = mix
    result = dict(metadata=metadata, cache_sha256=sha256_file(a.cache), ids=data['ids'][order].tolist(),
                  labels=labels.tolist(), seed=87123, precision='FP32 reference reader',
                  contract='Frozen EMA; spatial tokens only; per-image token means; no FID or causal quality claim', rows=rows)
    try:
        with torch.inference_mode():
            for sigma in a.sigmas:
                captured.clear()
                for start in range(0, len(clean), a.batch_size):
                    x = clean[start:start+a.batch_size].cuda()
                    z = (1-sigma)*x+sigma*noise[start:start+a.batch_size].cuda()
                    model(z, torch.full((len(x),), 1-sigma, device='cuda'), labels[start:start+a.batch_size].cuda())
                for name, batches in captured.items():
                    values = {key: torch.cat([b[key] for b in batches]) for key in batches[0]}
                    rows.append(dict(sigma=sigma, site=name, mean={k:v.mean().item() for k,v in values.items()},
                                     per_image={k:v.tolist() for k,v in values.items()}))
                write_json(a.output, result)
                print(f'sigma={sigma} sites={len(captured)} images={len(clean)}', flush=True)
    finally:
        for m, old, had in originals:
            if had: m.mix = old
            else: del m.mix
    result['complete'] = True
    write_json(a.output, result)

if __name__ == '__main__':
    main()
