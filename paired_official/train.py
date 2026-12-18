"""Distributed DDP training runner for official JiT-B/16, JiT-H/16, and SiT-XL/2 + REPA."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from lakonlab.ops.e8_backend import BACKENDS, configure_e8_backend, resolve_backend_name

from .data import Fixture, ImageNet, ResumeBatchSampler
from .losses import jit_loss, repa_loss
from .models import build_model, compile_blocks
from .recipes import ALL_VARIANTS, is_jit, recipe, resolve_variant_name
from .state import make_ema, restore, restore_parent, rng_state, save, update_ema


def backward_batch(
    model,
    batch,
    scaler,
    *,
    family,
    microbatch,
    accumulation,
    world,
    features=None,
    tiny=False,
    bins=None,
):
    """Accumulate one global-batch gradient; synchronize DDP only on the final microbatch."""
    if len(batch['labels']) != microbatch * accumulation:
        raise ValueError('Incomplete effective batch.')

    metrics = torch.zeros(3, device='cuda', dtype=torch.float32)
    for index in range(accumulation):
        start = index * microbatch
        end = start + microbatch
        raw = batch['raw'][start:end].cuda(non_blocking=True)
        labels = batch['labels'][start:end].cuda(non_blocking=True)
        if tiny and is_jit(family):
            raw = torch.nn.functional.interpolate(raw.float(), 16, mode='nearest').to(torch.uint8)

        context = model.no_sync() if world > 1 and index < accumulation - 1 else nullcontext()
        with context:
            if is_jit(family):
                loss, per_sample, noise_level, terms = jit_loss(
                    model, raw.float().div(255.0).mul(2.0).sub(1.0), labels
                )
            else:
                latent, teacher = features.encode(raw)
                if tiny:
                    latent = torch.nn.functional.interpolate(latent, 8, mode='nearest')
                    teacher = teacher[:, ::16]
                loss, per_sample, noise_level, terms = repa_loss(model, latent, labels, teacher)

            finite = torch.isfinite(loss).to(torch.int32)
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite.item():
                raise FloatingPointError('Nonfinite microbatch loss.')
            scaler.scale(loss / accumulation).backward()

        metrics += (
            torch.stack([loss.detach(), terms['diffusion'], terms['repa']]).float() / accumulation
        )
        if bins is not None:
            for j, (low, high) in enumerate([(0.0, 0.33), (0.33, 0.67), (0.67, 1.01)]):
                mask = (noise_level >= low) & (noise_level < high)
                bins[j, 0] += per_sample[mask].double().sum()
                bins[j, 1] += mask.sum()
                bins[j, 2] += (per_sample[mask].double() ** 2).sum()
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['jit', 'jit-b', 'repa'], required=True)
    parser.add_argument('--variant', choices=ALL_VARIANTS, required=True)
    parser.add_argument('--depth', type=int, choices=[12, 18, 24])
    parser.add_argument('--e8-backend', choices=BACKENDS, default='reference')
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--assets', type=Path)
    parser.add_argument('--microbatch', type=int, required=True)
    parser.add_argument('--gradient-accumulation', type=int, default=1)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--prefetch', type=int, default=4)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--no-eval', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--tiny', action='store_true')
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--no-save-smoke', action='store_true')
    parser.add_argument('--target-epochs', type=int)
    parser.add_argument('--parent-checkpoint', type=Path)
    parser.add_argument('--parent-step', type=int, default=0)
    args = parser.parse_args()

    canonical_variant = resolve_variant_name(args.variant)
    canonical_backend = resolve_backend_name(args.e8_backend)

    if (args.parent_checkpoint is None) != (args.parent_step == 0):
        raise ValueError('--parent-checkpoint and positive --parent-step must be provided together.')
    if args.gradient_accumulation < 1:
        raise ValueError('--gradient-accumulation must be >= 1.')
    if (args.tiny or args.stop_after or args.no_save_smoke) and not args.smoke:
        raise ValueError('Bounded/test options (--tiny, --stop-after, --no-save-smoke) require --smoke.')
    if args.smoke and (not args.stop_after or args.stop_after > 20 or not args.no_eval):
        raise ValueError('Smoke runs require --stop-after <= 20 and --no-eval.')

    torch.set_num_threads(4)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group(
            'nccl', device_id=torch.device('cuda', local), timeout=timedelta(hours=2)
        )

    cfg = recipe(
        args.family,
        canonical_variant,
        depth=args.depth,
        e8_backend=canonical_backend,
        epochs=args.target_epochs,
    )
    effective_batch = args.microbatch * args.gradient_accumulation
    if args.smoke:
        cfg.update(smoke=True, global_batch=world * effective_batch, max_steps=20)
    if world * effective_batch != cfg['global_batch']:
        raise ValueError(
            f"Global batch mismatch: world({world}) * effective_batch({effective_batch}) != {cfg['global_batch']}"
        )
    if not args.smoke and args.data_path is None:
        raise ValueError('Production training requires --data-path.')

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset = Fixture() if args.smoke else ImageNet(args.data_path, args.family)
    probe = ResumeBatchSampler(len(dataset), effective_batch, rank, world)
    if not args.smoke and probe.batch_count != cfg['steps_per_epoch']:
        raise ValueError(f'Unexpected epoch length: {probe.batch_count}')

    contract = dict(
        recipe=cfg,
        world=world,
        microbatch=args.microbatch,
        gradient_accumulation=args.gradient_accumulation,
        effective_batch_per_rank=effective_batch,
        data_size=len(dataset),
        torch=torch.__version__,
        compiled=args.compile,
        tiny=args.tiny,
    )
    if args.parent_step:
        contract['parent_step'] = args.parent_step

    args.output.mkdir(parents=True, exist_ok=True)
    features = None
    if args.family == 'repa':
        from .features import Features

        features = Features(args.assets).cuda()

    model = build_model(
        args.family, canonical_variant, tiny=args.tiny, depth=args.depth
    ).cuda().train()

    if canonical_backend != 'reference':
        backend_info = configure_e8_backend(model, canonical_backend)
        if rank == 0:
            print(json.dumps(dict(event='E8_BACKEND', **backend_info)), flush=True)

    if args.depth is not None and len(model.net.blocks) != args.depth:
        raise RuntimeError('Backbone depth does not match recipe.')

    ema = make_ema(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['lr'], betas=cfg['betas'], weight_decay=cfg['weight_decay']
    )
    scaler = torch.amp.GradScaler('cuda', enabled=args.family == 'repa')
    if args.compile:
        compile_blocks(model, args.family, canonical_variant)

    ddp = (
        DDP(
            model,
            device_ids=[local],
            gradient_as_bucket_view=True,
            static_graph=args.gradient_accumulation == 1,
            bucket_cap_mb=128,
        )
        if world > 1
        else model
    )

    torch.manual_seed(rank)
    np.random.seed(rank)
    random.seed(rank)

    completed = 0
    position = dict(epoch=0, cursor=0)
    if not args.resume and not args.smoke:
        local_ckpts = sorted((args.output / 'checkpoints').glob('[0-9]*.pt'))
        if local_ckpts:
            args.resume = local_ckpts[-1]

    if args.resume:
        completed, position = restore(
            args.resume, model, ema, optimizer, scaler, contract=contract, rank=rank, world=world
        )
    elif args.parent_checkpoint is not None:
        completed, position = restore_parent(
            args.parent_checkpoint,
            model,
            ema,
            optimizer,
            scaler,
            expected_recipe=cfg,
            expected_step=args.parent_step,
            rank=rank,
        )

    sampler = ResumeBatchSampler(len(dataset), effective_batch, rank, world, **position)
    options = dict(
        batch_sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        generator=torch.Generator().manual_seed(927 + rank),
    )
    if args.workers:
        options.update(
            prefetch_factor=args.prefetch,
            persistent_workers=True,
            multiprocessing_context='spawn',
        )

    loader = DataLoader(dataset, **options)
    target = min(cfg['max_steps'], completed + args.stop_after) if args.stop_after else cfg['max_steps']
    iterator = iter(loader) if completed < target else None
    writer = (
        SummaryWriter(str(args.output / 'tensorboard'), purge_step=completed + 1)
        if rank == 0
        else None
    )
    if rank == 0:
        (args.output / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
        print(
            json.dumps(dict(event='TRAIN_START', step=completed, target=target, contract=contract)),
            flush=True,
        )

    bins = torch.zeros(3, 3, device='cuda', dtype=torch.float64)
    evaluators = []

    for step in range(completed, target):
        started = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        sampler.commit()

        lr = (
            cfg['lr'] * min(1.0, step / max(cfg['warmup_steps'], 1))
            if cfg['warmup_steps']
            else cfg['lr']
        )
        for group in optimizer.param_groups:
            group['lr'] = lr

        metrics = backward_batch(
            ddp,
            batch,
            scaler,
            family=args.family,
            microbatch=args.microbatch,
            accumulation=args.gradient_accumulation,
            world=world,
            features=features,
            tiny=args.tiny,
            bins=bins,
        )
        scaler.unscale_(optimizer)
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None]
        )
        if not scaler.is_enabled() and not torch.isfinite(norm):
            raise FloatingPointError(f'Nonfinite gradient at step {step + 1}')
        if cfg['grad_clip'] is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])

        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped = scaler.get_scale() < old_scale

        update_ema(ema, model, cfg['ema'])
        if world > 1:
            dist.all_reduce(metrics)
            metrics /= world
        torch.cuda.synchronize()
        ms = (time.perf_counter() - started) * 1000.0

        if rank == 0:
            row = dict(
                step=step + 1,
                epoch=(step + 1) / cfg['steps_per_epoch'],
                loss=float(metrics[0]),
                diffusion_loss=float(metrics[1]),
                repa_loss=float(metrics[2]),
                grad_norm=float(norm),
                lr=lr,
                scaler=scaler.get_scale(),
                optimizer_skipped=skipped,
                ms=ms,
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            print(json.dumps(row), flush=True)
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            for key in ('loss', 'diffusion_loss', 'repa_loss', 'grad_norm', 'lr', 'ms', 'scaler'):
                writer.add_scalar('Train/' + key, row[key], step + 1)

        if (step + 1) % 100 == 0:
            if world > 1:
                dist.all_reduce(bins)
            if rank == 0:
                for i, label in enumerate(['low', 'mid', 'high']):
                    if bins[i, 1] > 0:
                        writer.add_scalar(
                            'NoiseLoss/' + label, float(bins[i, 0] / bins[i, 1]), step + 1
                        )
            bins.zero_()

        every_eval = 20 * cfg['steps_per_epoch']
        should_eval = not args.no_eval and ((step + 1) % every_eval == 0 or step + 1 == target)
        save_every = 2502 if is_jit(args.family) else 5004

        if not args.no_save_smoke and (
            (step + 1) % save_every == 0 or step + 1 in (100, target) or should_eval
        ):
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, rng_state())
            else:
                states = [rng_state()]

            if rank == 0:
                save(
                    args.output / 'checkpoints' / f'{step + 1:09d}.pt',
                    model,
                    ema,
                    optimizer,
                    scaler,
                    step=step + 1,
                    data_state=sampler.state_dict(),
                    contract=contract,
                    rank_rng=states,
                )
                saved_ckpts = sorted((args.output / 'checkpoints').glob('[0-9]*.pt'))
                for old_ckpt in saved_ckpts[:-2]:
                    old_step = int(old_ckpt.stem)
                    if old_step % every_eval != 0 and old_step != target:
                        old_ckpt.unlink(missing_ok=True)
                writer.flush()
            if world > 1:
                dist.barrier()

        if should_eval:
            from .evaluation import evaluate

            optimizer.zero_grad(set_to_none=True)
            evaluators.extend(
                evaluate(
                    ema,
                    features,
                    cfg,
                    step + 1,
                    args.output,
                    final=step + 1 == cfg['max_steps'],
                )
            )

    if not args.no_eval:
        from .evaluation import complete_evaluations

        complete_evaluations(
            ema, features, cfg, args.output, evaluators, start_step=args.parent_step
        )
    if writer:
        writer.close()
    if rank == 0:
        (args.output / 'TRAINING_COMPLETE.json').write_text(
            json.dumps(
                dict(
                    step=target,
                    start_step=args.parent_step,
                    recipe=cfg,
                    contract=contract,
                ),
                indent=2,
            )
            + '\n'
        )
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
