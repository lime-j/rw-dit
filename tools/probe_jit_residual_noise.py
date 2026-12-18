#!/usr/bin/env python3
"""Frozen-EMA, paired-corruption diagnostics for JiT residual readers.

No optimizer, sampling/FID, or training-code changes. ``prepare`` selects
disjoint, class-matched calibration/validation images. ``run`` estimates
feature perturbation covariance on calibration images ONLY, then tests small
reader interventions on validation images with common random numbers.

Noise sensitivity is NOT an estimate of useless information. All loss effects
are teacher-forced denoising diagnostics, not evidence of improved generation.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def log(message):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), message, flush=True)


class PairMoments:
    """Pooled spatial-token moments; intervals must instead cluster by image.

    C_perturb = E[(h1-h2)(h1-h2)^T]/2, with NO centering of the difference.
    C_total uses the empirical marginal mean of both views. Spatial tokens are
    observations for covariance estimation, not independent validation units.
    """

    def __init__(self):
        self.count = 0
        self.mean = self.centered = self.difference = self.energy = None
        self.cosine_sum = 0.0

    def update(self, first, second):
        first = first.reshape(-1, first.shape[-1])
        second = second.reshape_as(first)
        # Readers contain large stable means and almost-null directions. Raw
        # FP32 E[hh^T]-E[h]E[h]^T creates spurious negative eigenvalues there.
        first, second = first.double(), second.double()
        if first.shape != second.shape or not torch.isfinite(first).all() or not torch.isfinite(second).all():
            raise ValueError('Nonfinite or mismatched paired features')
        difference = first - second
        pair_mean = (first + second) * .5
        chunk_mean = pair_mean.mean(0)
        centered = pair_mean - chunk_mean
        chunk_centered = centered.T @ centered
        noise = (difference.T @ difference) * 0.5
        energy = (first.square().sum() + second.square().sum()) * .5
        chunk_count = first.shape[0]
        if self.mean is None:
            self.mean, self.centered = chunk_mean, chunk_centered
            self.difference, self.energy = noise, energy
        else:
            delta = chunk_mean - self.mean
            self.centered += chunk_centered + torch.outer(delta, delta) * (
                self.count * chunk_count / (self.count + chunk_count))
            self.mean += delta * (chunk_count / (self.count + chunk_count))
            self.difference += noise
            self.energy += energy
        self.count += chunk_count
        self.cosine_sum += torch.nn.functional.cosine_similarity(first, second, dim=-1).sum().item()

    def covariance(self):
        noise = (self.difference / self.count).cpu().double()
        # Exact finite-sample identity: C_total = Cov((h1+h2)/2) + C_noise/2.
        # Thus v^T C_noise v <= 2 v^T C_total v for EVERY direction v.
        total = (self.centered / self.count).cpu().double() + noise * .5
        return (total + total.T) / 2, (noise + noise.T) / 2

    def summary(self):
        total, noise = self.covariance()
        vt, vn = total.trace().item(), noise.trace().item()
        return dict(
            token_pairs=self.count, feature_dim=total.shape[0],
            total_variance=vt, perturbation_variance=vn,
            perturbation_fraction=vn / max(vt, 1e-20),
            feature_rms=math.sqrt(max(self.energy.item() / self.count / total.shape[0], 0)),
            paired_cosine=self.cosine_sum / self.count,
            total_effective_rank=vt * vt / max(total.square().sum().item(), 1e-20),
            perturbation_effective_rank=vn * vn / max(noise.square().sum().item(), 1e-20),
        )


def fit_bases(total, noise, rank=16, ridge_fraction=1e-3, seed=123):
    """Generalized noise-fraction directions, orthonormalized for intervention.

    Generalized eigenvectors are covector directions and are not Euclidean
    orthogonal. QR defines the actual Euclidean subspace we perturb. Report its
    measured trace ratio separately; do not call it the generalized eigenvalue.
    """
    total, noise = total.double(), noise.double()
    width = total.shape[0]
    if not 0 < rank <= width or ridge_fraction <= 0:
        raise ValueError('Invalid rank or ridge')
    eigenvalues, eigenvectors = torch.linalg.eigh(total)
    ridge = max(total.trace().item() / width * ridge_fraction, 1e-12)
    whitening = eigenvectors * (eigenvalues.clamp_min(0) + ridge).rsqrt()[None, :]
    whitened_noise = whitening.T @ noise @ whitening
    ratios, vectors = torch.linalg.eigh((whitened_noise + whitened_noise.T) / 2)
    bases = {
        'high_noise': torch.linalg.qr(whitening @ vectors[:, -rank:], mode='reduced').Q,
        'low_noise': torch.linalg.qr(whitening @ vectors[:, :rank], mode='reduced').Q,
        'high_variance': eigenvectors[:, -rank:],
        'random': torch.linalg.qr(torch.randn(width, rank, dtype=torch.float64,
                                            generator=torch.Generator().manual_seed(seed)), mode='reduced').Q,
    }
    diagnostics = {'ridge': ridge, 'generalized_ratio_min': ratios.min().item(),
                   'generalized_ratio_max': ratios.max().item(), 'subspaces': {}}
    for name, basis in bases.items():
        vt = (basis.T @ total @ basis).trace().item()
        vn = (basis.T @ noise @ basis).trace().item()
        if vn > 2 * vt + 1e-9 * max(total.trace().item(), 1):
            raise ValueError('Paired covariance bound violated; do not use these directions')
        diagnostics['subspaces'][name] = dict(
            total_variance_fraction=vt / max(total.trace().item(), 1e-20),
            perturbation_variance_fraction=vn / max(noise.trace().item(), 1e-20),
            perturbation_fraction=vn / max(vt, 1e-20))
    return {key: value.float() for key, value in bases.items()}, diagnostics


def alter_read(read, basis, gain, spatial_tokens, preserve_rms=True):
    """Only modify image-token reads; leave prefix tokens and residual cache alone."""
    if gain == 1.0:
        return read
    spatial = read[:, -spatial_tokens:].float()
    if basis is None:
        changed = spatial * gain
    else:
        changed = spatial + (gain - 1) * ((spatial @ basis.float()) @ basis.float().T)
        if preserve_rms:
            changed *= spatial.norm(dim=-1, keepdim=True) / changed.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return torch.cat([read[:, :-spatial_tokens], changed.to(read.dtype)], dim=1)


class ReaderHooks(contextlib.AbstractContextManager):
    """Process-local hooks, restored on exit. Never edit model implementation."""

    def __init__(self, model, positions=None):
        self.model = model
        self.spatial_tokens = model.x_embedder.num_patches
        self.positions = positions if positions is not None else torch.arange(self.spatial_tokens)
        self.handles, self.originals = [], []
        self.collect = False
        self.moments, self.branch_gap = {}, {}
        self.intervention = None
        self.last_intervention_relative_rms = 0.0
        self.sites = []

    def visit(self, site, read, before=None, residual=None):
        if self.collect:
            for stage, value in [('before', before), ('after', read)]:
                spatial = value[:, -self.spatial_tokens:].index_select(1, self.positions.to(value.device))
                first, second = spatial.chunk(2, dim=0)
                self.moments.setdefault(site + '/' + stage, PairMoments()).update(first, second)
            if residual is not None:
                branches = residual[:, -self.spatial_tokens:].float().unflatten(-1, (2, self.model.hidden_size))
                a, b = branches.unbind(-2)
                numerator = (a - b).square().sum().item()
                denominator = (a.square() + b.square()).sum().item()
                old = self.branch_gap.get(site, [0.0, 0.0])
                self.branch_gap[site] = [old[0] + numerator, old[1] + denominator]
        if self.intervention is not None and self.intervention['site'] == site:
            item = self.intervention
            changed = alter_read(read, item['basis'], item['gain'], self.spatial_tokens,
                                 preserve_rms=item.get('preserve_rms', True))
            a = read[:, -self.spatial_tokens:].float()
            b = changed[:, -self.spatial_tokens:].float()
            self.last_intervention_relative_rms = (
                (b - a).square().sum() / a.square().sum().clamp_min(1e-20)).sqrt().item()
            return changed
        return read

    def install_norm(self, name, module):
        self.sites.append(name)
        self.handles.append(module.register_forward_hook(
            lambda _module, _args, output, site=name: self.visit(site, output, before=output)))

    def install_gr(self, name, module):
        if module.num_branches != 2:
            raise ValueError('This diagnostic currently supports two GR branches')
        self.sites.append(name)
        had_instance_method = 'mix' in module.__dict__
        original = module.mix

        def wrapped(residual):
            mixed, cache = original(residual)
            before = (cache[1].unflatten(-1, (2, module.hidden_size)).mean(-2)
                      if self.collect else None)
            return self.visit(name, mixed, before=before, residual=residual), cache

        self.originals.append((module, original, had_instance_method))
        module.mix = wrapped

    def __enter__(self):
        for index, block in enumerate(self.model.blocks):
            for kind, norm_name in [('attn', 'norm1'), ('mlp', 'norm2')]:
                name = f'blocks.{index:02d}.{kind}'
                if block.use_gated_residual:
                    self.install_gr(name, getattr(block, kind + '_gated_residual'))
                else:
                    self.install_norm(name, getattr(block, norm_name))
        if self.model.use_gated_residual:
            self.install_gr('final', self.model.final_gated_residual)
        else:
            self.install_norm('final', self.model.final_layer.norm_final)
        return self

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        for module, original, had_instance in self.originals:
            if had_instance:
                module.mix = original
            else:
                del module.mix
        return False


def paired_interval(values, seed=917, resamples=2000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(resamples, len(values)))
    means = values[draws].mean(1)
    return dict(mean=float(values.mean()), ci95_low=float(np.quantile(means, .025)),
                ci95_high=float(np.quantile(means, .975)), n_images=len(values))


def prepare(args):
    import pyarrow.parquet as pq
    from lakonlab.datasets.huggingface_imagenet import HuggingFaceImageNet

    torch.set_num_threads(4)
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    dataset = HuggingFaceImageNet(args.data_root, split='validation', random_flip=False,
                                 bucket_by_row_group=False, test_mode=False)
    labels = np.concatenate([pq.read_table(path, columns=['label']).column('label').to_numpy()
                             for path in dataset.shard_paths])
    rng = np.random.default_rng(args.seed)
    classes = np.sort(rng.choice(np.unique(labels), args.classes, replace=False))
    selected = {'calibration': [], 'validation': []}
    for label in classes:
        ids = rng.permutation(np.flatnonzero(labels == label))
        if len(ids) < args.calibration_per_class + args.validation_per_class:
            raise ValueError(f'Not enough examples for class {label}')
        selected['calibration'].extend(ids[:args.calibration_per_class].tolist())
        selected['validation'].extend(ids[args.calibration_per_class:
                                           args.calibration_per_class + args.validation_per_class].tolist())
    selected = {phase: sorted(ids) for phase, ids in selected.items()}
    assert not set(selected['calibration']) & set(selected['validation'])
    payload = {}
    for phase, ids in selected.items():
        images = []
        for index, image_id in enumerate(ids):
            images.append((dataset[image_id]['images'] * 255).round().to(torch.uint8))
            if (index + 1) % 64 == 0:
                log(f'decode {phase}: {index + 1}/{len(ids)}')
        payload[phase] = dict(images=torch.stack(images), labels=torch.tensor(labels[ids]).long(),
                              ids=torch.tensor(ids).long())
    metadata = dict(data_root=str(Path(args.data_root).resolve()), split='validation', seed=args.seed,
                    selected_classes=classes.tolist(), ids=selected, image_size=256,
                    preprocessing='ADM deterministic center crop; uint8 cache; x0=rgb/127.5-1',
                    augmentation='none', test_mode=False)
    payload['metadata'] = metadata
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output)
    write_json(output.with_suffix('.json'), metadata)
    log(f'saved {output}; sha256={sha256_file(output)}')


def load_model(args, device):
    from mmcv import Config
    from lakonlab.models.architectures.lightningdit.jit import JiT

    cfg = Config.fromfile(args.config)
    flow = cfg.model.diffusion
    if (flow.type != 'GaussianFlow' or flow.denoising_mean_mode != 'X0'
            or not flow.flip_model_timesteps or flow.num_timesteps != 1):
        raise ValueError('Diagnostic requires the existing JiT X0, flipped-time GaussianFlow recipe')
    if cfg.model.vae.type != 'RGBColorEncoder' or cfg.model.vae.get('use_affine_norm', False):
        raise ValueError('Only identity RGBColorEncoder is supported')
    loss_cfg = flow.flow_loss
    if loss_cfg.type != 'DiffusionMSELoss' or loss_cfg.rescale_mode != 'constant':
        raise ValueError('Unsupported loss contract')
    kwargs = dict(flow.denoising)
    kwargs.pop('type')
    kwargs.update(compile_forward=False, checkpointing=False)
    model = JiT(**kwargs).eval().requires_grad_(False)
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if payload['meta']['iter'] != args.expected_step:
        raise ValueError('Checkpoint step does not match the requested comparison')
    prefix = 'diffusion_ema.denoising.'
    weights = {key[len(prefix):]: value for key, value in payload['state_dict'].items()
               if key.startswith(prefix)}
    if not weights:
        raise ValueError('EMA weights absent; never silently use online weights')
    model.load_state_dict(weights, strict=True)
    metadata = dict(config=str(Path(args.config).resolve()), checkpoint=str(Path(args.checkpoint).resolve()),
                    checkpoint_sha256=sha256_file(args.checkpoint), weight_prefix=prefix,
                    checkpoint_iter=payload['meta']['iter'], checkpoint_epoch_label=payload['meta'].get('epoch'),
                    denoising_config=dict(flow.denoising),
                    runtime_overrides={'compile_forward': False, 'checkpointing': False},
                    sigma_min=float(flow.sigma_min), loss_factor=.5 * float(loss_cfg.rescale_cfg.scale),
                    checkpoint_meta_keys=list(payload['meta']), parameter_count=sum(p.numel() for p in model.parameters()))
    if 'config' in payload['meta']:
        saved = Config.fromstring(payload['meta']['config'], '.py')
        saved_denoising = saved.model.diffusion.denoising
        for key in ('input_size', 'patch_size', 'hidden_size', 'depth', 'num_heads', 'bottleneck_dim',
                    'in_context_start', 'in_context_len', 'gated_residual_num_branches',
                    'gated_residual_read_multiplier', 'gated_residual_attn_write_mode',
                    'gated_residual_mlp_write_mode'):
            if saved_denoising.get(key) != flow.denoising.get(key):
                raise ValueError(f'Checkpoint/config mismatch for {key}')
        metadata['checkpoint_config_checked'] = True
    else:
        metadata['checkpoint_config_checked'] = False
    del payload, weights
    return model.to(device), metadata


class PairedData:
    """Common CPU-generated Gaussian noise across models, sigmas and interventions."""

    def __init__(self, cache, seed, device):
        self.cache, self.device = cache, device
        self.noises = {}
        for offset, phase in enumerate(('calibration', 'validation')):
            shape = cache[phase]['images'].shape
            generator = torch.Generator().manual_seed(seed + offset * 100003)
            self.noises[phase] = [torch.randn(shape, generator=generator) for _ in range(2)]

    def batches(self, phase, batch_size, sigma):
        data = self.cache[phase]
        for start in range(0, len(data['ids']), batch_size):
            section = slice(start, start + batch_size)
            clean = data['images'][section].to(self.device, dtype=torch.float32) / 127.5 - 1
            clean = torch.cat([clean, clean])
            noise = torch.cat([view[section] for view in self.noises[phase]]).to(self.device)
            labels = data['labels'][section].to(self.device).repeat(2)
            noisy = (1 - sigma) * clean + sigma * noise
            yield noisy, clean, labels


def losses(model, noisy, clean, labels, sigma, sigma_min, loss_factor):
    prediction = model(noisy, torch.full((len(noisy),), 1 - sigma, device=noisy.device),
                       class_labels=labels).float()
    x0_mse = (prediction - clean).square().flatten(1).mean(1)
    first, second = x0_mse.chunk(2)
    # DiffusionMSELoss's internal factor .5 cancels the configured scale=2.
    per_image = (first + second) * .5 * loss_factor / max(sigma, sigma_min) ** 2
    if not torch.isfinite(per_image).all():
        raise ValueError('Nonfinite diagnostic loss')
    return per_image.cpu().numpy()


@torch.inference_mode()
def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no CPU or online-weight fallback')
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        raise FileExistsError('Use a fresh output directory to preserve diagnostic provenance')
    shutil.copyfile(__file__, output / 'probe_source.py')
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    model, metadata = load_model(args, device)
    cache = torch.load(args.data, map_location='cpu', weights_only=False, mmap=True)
    overlap = set(cache['calibration']['ids'].tolist()) & set(cache['validation']['ids'].tolist())
    if overlap:
        raise ValueError('Calibration/validation overlap')
    data = PairedData(cache, args.seed, device)
    metadata.update(name=args.name, data_sha256=sha256_file(args.data), data_metadata=cache['metadata'],
                    sigmas=args.sigmas, args={key: value for key, value in vars(args).items() if key != 'function'}, torch_version=torch.__version__,
                    gpu=torch.cuda.get_device_name(device),
                    script_sha256=sha256_file(__file__),
                    git_commit=subprocess.check_output(['git', '-c', 'core.fsmonitor=false', 'rev-parse', 'HEAD'], text=True).strip(),
                    protocol='paired independent corruption; fixed class; EMA eval; no CFG; no sampling',
                    uncertainty='2000 paired image bootstrap replicates; pointwise exploratory intervals; no multiplicity correction',
                    intervention_location='spatial tokens only, after residual read and before AdaLN; writer cache untouched',
                    covariance_precision='float64; centered pair means; parallel Welford accumulation; C_total=Cov(pair_mean)+C_noise/2',
                    interpretation='Perturbation sensitivity is not useless noise. Frozen-model interventions are not training or FID evidence.')
    write_json(output / 'manifest.json', metadata)
    positions = torch.linspace(0, model.x_embedder.num_patches - 1, args.spatial_samples).round().long().unique()
    sites = args.sites.split(',')
    results = []
    started = time.monotonic()
    noisy, clean, labels = next(data.batches('validation', args.batch_size, args.sigmas[0]))
    timestep = torch.full((len(noisy),), 1 - args.sigmas[0], device=device)
    original = model(noisy, timestep, class_labels=labels)
    with ReaderHooks(model, positions) as hooks:
        if not set(sites).issubset(hooks.sites):
            raise ValueError(f'Invalid sites: {sites}')
        observed = model(noisy, timestep, class_labels=labels)
        hooks.collect = True
        collected = model(noisy, timestep, class_labels=labels)
        hooks.collect = False
        hooks.intervention = dict(site=sites[0], basis=None, gain=1.0)
        identity = model(noisy, timestep, class_labels=labels)
        hooks.intervention = None
        for prediction in (observed, collected, identity):
            torch.testing.assert_close(prediction, original, atol=0, rtol=0)
        log(f'{args.name}: EMA strict load + observer/no-op exact equality passed')
        for sigma_index, sigma in enumerate(args.sigmas):
            log(f'{args.name}: sigma={sigma} calibration')
            hooks.moments, hooks.branch_gap = {}, {}
            hooks.collect = True
            for noisy, clean, labels in data.batches('calibration', args.batch_size, sigma):
                losses(model, noisy, clean, labels, sigma, metadata['sigma_min'], metadata['loss_factor'])
            hooks.collect = False
            feature_summary = {key: value.summary() for key, value in hooks.moments.items()}
            bases, basis_summary = {}, {}
            for site_index, site in enumerate(sites):
                total, noise = hooks.moments[site + '/after'].covariance()
                bases[site], basis_summary[site] = fit_bases(total, noise, rank=args.rank,
                                                            ridge_fraction=args.ridge,
                                                            seed=args.seed + 17 * site_index)
            torch.save(dict(bases=bases, diagnostics=basis_summary), output / f'bases_sigma_{sigma:g}.pt')
            gaps = {key: value[0] / max(value[1], 1e-20) for key, value in hooks.branch_gap.items()}
            write_json(output / f'features_sigma_{sigma:g}.json', dict(features=feature_summary,
                       subspaces=basis_summary, raw_branch_relative_squared_gap=gaps))
            hooks.moments.clear()
            baseline = np.concatenate([losses(model, noisy, clean, labels, sigma,
                                      metadata['sigma_min'], metadata['loss_factor'])
                                      for noisy, clean, labels in data.batches('validation', args.batch_size, sigma)])
            variants = []
            raw_values = {'baseline': baseline, 'image_ids': cache['validation']['ids'].numpy()}
            for site in sites:
                for kind in ['high_noise', 'low_noise', 'high_variance', 'random', 'scalar']:
                    basis = None if kind == 'scalar' else bases[site][kind].to(device)
                    for gain in args.gains:
                        hooks.intervention = dict(site=site, basis=basis, gain=gain, preserve_rms=True)
                        values, relative_sizes = [], []
                        for noisy, clean, labels in data.batches('validation', args.batch_size, sigma):
                            values.append(losses(model, noisy, clean, labels, sigma,
                                                 metadata['sigma_min'], metadata['loss_factor']))
                            relative_sizes.append(hooks.last_intervention_relative_rms)
                        values = np.concatenate(values)
                        key = f'{site}__{kind}__{gain:g}'
                        raw_values[key] = values
                        effect = paired_interval(values - baseline)
                        effect.update(site=site, kind=kind, gain=gain, loss=float(values.mean()),
                                      delta_percent=100 * effect['mean'] / float(baseline.mean()),
                                      relative_intervention_rms=float(np.mean(relative_sizes)))
                        variants.append(effect)
                log(f'{args.name}: sigma={sigma} held-out interventions {site} done')
            hooks.intervention = None
            record = dict(sigma=sigma, model_timestep=1-sigma, baseline_loss=paired_interval(baseline),
                          feature_summary=feature_summary, raw_branch_gap=gaps,
                          subspace_summary=basis_summary, interventions=variants)
            results.append(record)
            np.savez_compressed(output / f'paired_losses_sigma_{sigma:g}.npz', **raw_values)
            write_json(output / 'results.json', results)
            log(f'{args.name}: sigma={sigma} baseline_loss={baseline.mean():.6f}, elapsed={time.monotonic()-started:.1f}s')
    write_json(output / 'complete.json', dict(elapsed_seconds=time.monotonic()-started,
               observer_exact_match=True, sigma_count=len(results), parameters_updated=False))
    log(f'{args.name}: COMPLETE {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare')
    prep.add_argument('--data-root', default='./data/imagenet')
    prep.add_argument('--output', required=True)
    prep.add_argument('--classes', type=int, default=128)
    prep.add_argument('--calibration-per-class', type=int, default=2)
    prep.add_argument('--validation-per-class', type=int, default=1)
    prep.add_argument('--seed', type=int, default=20260908)
    prep.set_defaults(function=prepare)
    probe = commands.add_parser('run')
    for name in ('name', 'config', 'checkpoint', 'data', 'output'):
        probe.add_argument('--' + name, required=True)
    probe.add_argument('--device', default='cuda:0')
    probe.add_argument('--sigmas', type=float, nargs='+', default=[.05, .15, .3, .5, .7, .9])
    probe.add_argument('--gains', type=float, nargs='+', default=[.9, 1.1])
    probe.add_argument('--sites', default='blocks.03.mlp,blocks.07.mlp,blocks.11.mlp,blocks.07.attn,final')
    probe.add_argument('--rank', type=int, default=16)
    probe.add_argument('--ridge', type=float, default=.001)
    probe.add_argument('--spatial-samples', type=int, default=64)
    probe.add_argument('--batch-size', type=int, default=32, help='Clean images per batch; model sees twice this many')
    probe.add_argument('--expected-step', type=int, default=100080)
    probe.add_argument('--seed', type=int, default=20260908)
    probe.add_argument('--cpu-threads', type=int, default=4)
    probe.set_defaults(function=run)
    args = parser.parse_args()
    if args.command == 'run' and (any(not 0 < s < 1 for s in args.sigmas)
                                  or any(g <= 0 for g in args.gains)):
        parser.error('Need 0 < sigma < 1 and positive gains')
    args.function(args)


if __name__ == '__main__':
    main()
