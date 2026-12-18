"""Class-balanced 50K official sampling and ADM FID/sFID/IS/Precision/Recall scoring."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.distributed as dist

from latent_official.state import restore_rng, rng_state

from .recipes import is_jit
from .upstream import repa_module


def identity(step: int, guidance: float) -> str:
    return f'{step:09d}-cfg{guidance:g}'


def ranks():
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


def broadcast(value):
    box = [value]
    if dist.is_initialized():
        dist.broadcast_object_list(box, src=0)
    return box[0]


def validate_score(value, cfg, step: int, guidance: float):
    expected = dict(
        family=cfg['family'],
        variant=cfg['variant'],
        step=step,
        count=50000,
        cfg=guidance,
        ema=0.9999,
    )
    if any(value.get(k) != v for k, v in expected.items()):
        raise RuntimeError('Metric provenance mismatch.')
    metric_keys = ('fid', 'sfid', 'inception_score', 'precision', 'recall')
    if not all(math.isfinite(value.get(k, float('nan'))) for k in metric_keys):
        raise RuntimeError('Incomplete or nonfinite ADM metric output.')


def existing_score(output, cfg, step: int, guidance: float) -> bool:
    directory = Path(output) / 'eval' / identity(step, guidance)
    if (directory / 'score.json').exists():
        value = json.loads((directory / 'score.json').read_text())
        validate_score(value, cfg, step, guidance)
        return True
    return False


def scorer(directory: Path, output: Path):
    command = [
        os.environ.get('OFFICIAL_METRIC_PYTHON', sys.executable),
        '-m',
        'paired_official.score',
        '--samples',
        str(directory / 'samples.npz'),
        '--reference',
        os.environ['OFFICIAL_FID_REFERENCE'],
        '--output',
        str(directory),
        '--tensorboard',
        str(Path(output) / 'tensorboard'),
    ]
    with (directory / 'score.log').open('ab') as stream:
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '24'},
        )
    (directory / 'metric-pid').write_text(str(child.pid))
    return child, directory


@torch.no_grad()
def evaluate(model, features, cfg, step: int, output: Path, *, final: bool = False, only_cfg=None):
    rank, world = ranks()
    saved = rng_state()
    children = []
    values = (
        only_cfg
        if only_cfg is not None
        else (cfg['final_cfg'] if final else [cfg['monitor_cfg']])
    )
    model.eval()
    try:
        for guidance in values:
            if broadcast(existing_score(output, cfg, step, guidance) if rank == 0 else None):
                continue

            directory = Path(output) / 'eval' / identity(step, guidance)
            directory.mkdir(parents=True, exist_ok=True)
            ready = False
            if (
                rank == 0
                and (directory / 'samples.npz').exists()
                and (directory / 'metadata.json').exists()
            ):
                old = json.loads((directory / 'metadata.json').read_text())
                expected = dict(
                    family=cfg['family'],
                    variant=cfg['variant'],
                    step=step,
                    cfg=guidance,
                    count=50000,
                    ema=0.9999,
                    recipe=cfg,
                )
                if any(old.get(k) != v for k, v in expected.items()):
                    raise RuntimeError('Sample provenance mismatch.')
                with np.load(directory / 'samples.npz') as data:
                    if data['arr_0'].shape != (50000, 256, 256, 3) or data['arr_0'].dtype != np.uint8:
                        raise RuntimeError('Incomplete sample archive.')
                ready = True

            ready = broadcast(ready)
            if not ready:
                torch.manual_seed(10000 + rank)
                count = 50000
                batch_size = 8
                generated = 0
                pixels = (
                    np.lib.format.open_memmap(
                        directory / 'samples.npy',
                        mode='w+',
                        dtype=np.uint8,
                        shape=(count, 256, 256, 3),
                    )
                    if rank == 0
                    else None
                )

                for iteration in range(math.ceil(count / (batch_size * world))):
                    ids = (
                        iteration * world * batch_size
                        + rank * batch_size
                        + torch.arange(batch_size, device='cuda')
                    )
                    labels = (ids // 50) % 1000
                    if is_jit(cfg['family']):
                        model.cfg_scale = guidance
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            images = model.generate(labels)
                        images = (
                            ((images.float() + 1.0) / 2.0)
                            .clamp(0.0, 1.0)
                            .mul(255.0)
                            .round()
                            .to(torch.uint8)
                        )
                    else:
                        z = torch.randn(batch_size, 4, 32, 32, device='cuda')

                        def forward(x, t, **kwargs):
                            return model(x, t, **kwargs)

                        latent = repa_module('samplers').euler_maruyama_sampler(
                            forward,
                            z,
                            labels,
                            num_steps=250,
                            cfg_scale=guidance,
                            guidance_low=0.0,
                            guidance_high=0.7,
                            path_type='linear',
                        )
                        decoded = features.decode(latent)
                        if not torch.isfinite(decoded).all():
                            raise FloatingPointError('Nonfinite decoded sample.')
                        images = (127.5 * decoded + 128.0).clamp(0.0, 255.0).to(torch.uint8)

                    images = images.permute(0, 2, 3, 1).contiguous()
                    chunks = [torch.empty_like(images) for _ in range(world)] if rank == 0 else None
                    if world > 1:
                        dist.gather(images, gather_list=chunks, dst=0)
                    else:
                        chunks = [images]

                    if rank == 0:
                        for chunk in chunks:
                            n = min(batch_size, count - generated)
                            if n:
                                pixels[generated : generated + n] = chunk[:n].cpu().numpy()
                                generated += n
                        if iteration % 20 == 0:
                            print(
                                f'EMA_SAMPLING step={step} cfg={guidance} images={generated}/{count}',
                                flush=True,
                            )

                if rank == 0:
                    if generated != count:
                        raise RuntimeError('Incomplete sample count.')
                    pixels.flush()
                    with (directory / 'samples.partial').open('wb') as stream:
                        np.savez(stream, arr_0=pixels)
                    (directory / 'samples.partial').replace(directory / 'samples.npz')
                    del pixels
                    (directory / 'samples.npy').unlink()

                    metadata = dict(
                        family=cfg['family'],
                        variant=cfg['variant'],
                        step=step,
                        epoch=step / cfg['steps_per_epoch'],
                        ema=0.9999,
                        count=count,
                        cfg=guidance,
                        conditional_generation=True,
                        sampler=cfg['sampler'],
                        num_steps=cfg['sampling_steps'],
                        guidance_interval=cfg['guidance_interval'],
                        t_eps=cfg.get('t_eps'),
                        seed=10000,
                        world=world,
                        labels='floor(sample_id/50)',
                        recipe=cfg,
                        evaluator='official_ADM_22e0df8183507e13a7813f8d38d51b072ca1e67c',
                    )
                    temp = directory / 'metadata.partial'
                    temp.write_text(json.dumps(metadata, indent=2))
                    temp.replace(directory / 'metadata.json')

            if rank == 0:
                children.append(scorer(directory, output))
            if world > 1:
                dist.barrier()
    finally:
        restore_rng(saved)
    return children


def wait_for_scores(children, cfg):
    for process, directory in children:
        try:
            code = process.wait(timeout=7200)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError(f'Metric timeout {directory}')
        if code:
            raise RuntimeError(f'Metric failed {directory}, exit={code}')
        metadata = json.loads((directory / 'metadata.json').read_text())
        value = json.loads((directory / 'score.json').read_text())
        validate_score(value, cfg, metadata['step'], metadata['cfg'])


@torch.no_grad()
def complete_evaluations(ema, features, cfg, output: Path, children, *, start_step: int = 0):
    rank, _ = ranks()
    error = None
    if rank == 0:
        try:
            wait_for_scores(children, cfg)
        except Exception as exc:
            error = str(exc)
    error = broadcast(error)
    if error:
        raise RuntimeError(error)

    first_milestone = start_step + 20 * cfg['steps_per_epoch']
    for step in range(first_milestone, cfg['max_steps'] + 1, 20 * cfg['steps_per_epoch']):
        guidance = cfg['final_cfg'] if step == cfg['max_steps'] else [cfg['monitor_cfg']]
        missing = broadcast(
            [g for g in guidance if not existing_score(output, cfg, step, g)]
            if rank == 0
            else None
        )
        if not missing:
            continue

        ckpt_path = Path(output) / 'checkpoints' / f'{step:09d}.pt'
        if not ckpt_path.exists():
            raise RuntimeError(f'Missing milestone checkpoint for evaluation backfill: {ckpt_path}')
        value = torch.load(ckpt_path, map_location='cpu', mmap=True, weights_only=False)
        if value['contract']['recipe'] != cfg or value['step'] != step:
            raise RuntimeError('Wrong EMA checkpoint for evaluation backfill.')
        ema.load_state_dict(value['ema'], strict=True)
        del value

        resumed = evaluate(ema, features, cfg, step, output, only_cfg=missing)
        error = None
        if rank == 0:
            try:
                wait_for_scores(resumed, cfg)
            except Exception as exc:
                error = str(exc)
        error = broadcast(error)
        if error:
            raise RuntimeError(error)
