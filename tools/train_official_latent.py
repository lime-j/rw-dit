#!/usr/bin/env python3
"""Multi-GPU DDP training runner for official SiT-XL/2 and LightningDiT-XL/1."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from latent_official.data import OnlineImageNet, RGBFixture, ResumeBatchSampler
from latent_official.model import build_model, build_transport, training_loss
from latent_official.recipes import ALL_VARIANTS, recipe, resolve_variant_name
from latent_official.state import (
    make_ema,
    restore_checkpoint,
    rng_state,
    save_checkpoint,
    update_ema,
)
from latent_official.upstream import SOURCES
from latent_official.vae import OnlineVAE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', choices=['sit', 'lightning'], required=True)
    parser.add_argument('--variant', choices=ALL_VARIANTS, required=True)
    parser.add_argument('--data-path', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--microbatch', type=int, default=32)
    parser.add_argument('--vae-microbatch', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--prefetch', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=5000)
    parser.add_argument('--stop-after', type=int, help='Bound local test length.')
    parser.add_argument('--resume', type=Path)
    parser.add_argument(
        '--auto-local-resume',
        action='store_true',
        help='Auto-resume from newest local checkpoint and prune non-milestone checkpoints.',
    )
    parser.add_argument('--sd-vae-path', default='stabilityai/sd-vae-ft-ema')
    parser.add_argument('--va-vae-path')
    parser.add_argument('--latent-stats-path')
    parser.add_argument('--eval-every', type=int, default=0)
    parser.add_argument('--smoke-fixture', action='store_true')
    parser.add_argument('--smoke-xl', action='store_true')
    parser.add_argument('--smoke-global-batch', type=int, default=16)
    args = parser.parse_args()

    canonical_variant = resolve_variant_name(args.variant)
    if args.smoke_xl and not args.smoke_fixture:
        raise ValueError('--smoke-xl requires --smoke-fixture.')

    torch.set_num_threads(4)
    rank = int(os.environ.get('RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    local = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group(
            'nccl', device_id=torch.device('cuda', local), timeout=timedelta(hours=2)
        )

    seed = args.seed + rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    cfg = recipe(args.family, canonical_variant)
    if args.smoke_fixture:
        cfg.update(smoke=True, global_batch_size=args.smoke_global_batch)
        if args.stop_after is None or args.stop_after > 20:
            raise ValueError('Smoke fixture requires --stop-after <= 20.')
        dataset = RGBFixture()
    else:
        if args.data_path is None:
            raise ValueError('Production training requires --data-path.')
        dataset = OnlineImageNet(args.data_path, seed=args.seed)

    if cfg['global_batch_size'] % (world * args.microbatch):
        raise ValueError('Global batch must equal world * microbatch * integer accumulation.')
    accumulation = cfg['global_batch_size'] // (world * args.microbatch)

    contract = dict(
        recipe=cfg,
        source=SOURCES,
        world=world,
        microbatch=args.microbatch,
        accumulation=accumulation,
        seed=args.seed,
        vae_microbatch=args.vae_microbatch,
        data_size=len(dataset),
        data_root=str(args.data_path),
        torch=torch.__version__,
        compiled=os.environ.get('TORCHDYNAMO_DISABLE') != '1',
    )
    if args.smoke_xl:
        contract['smoke_xl'] = True

    args.output.mkdir(parents=True, exist_ok=True)
    vae = OnlineVAE(
        args.family,
        microbatch=args.vae_microbatch,
        posterior_seed=args.seed,
        sd_path=args.sd_vae_path,
        va_path=args.va_vae_path,
        stats_path=args.latent_stats_path,
    ).cuda()
    model = build_model(
        args.family,
        canonical_variant,
        tiny=args.smoke_fixture and not args.smoke_xl,
        seed=args.seed,
    ).cuda()
    ema = make_ema(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg['lr'], betas=cfg['betas'], weight_decay=0.0
    )
    ddp = DDP(model, device_ids=[local], gradient_as_bucket_view=True) if world > 1 else model

    completed, position = 0, dict(epoch=0, cursor=0)
    if args.auto_local_resume and not args.resume:
        existing_ckpts = sorted((args.output / 'checkpoints').glob('[0-9]*.pt'))
        if existing_ckpts:
            args.resume = existing_ckpts[-1]
    if args.resume:
        completed, position = restore_checkpoint(
            args.resume, model, ema, optimizer, contract=contract
        )

    sampler = ResumeBatchSampler(len(dataset), args.microbatch, rank, world, args.seed, **position)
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
    iterator = iter(loader) if completed < cfg['max_steps'] else None
    writer = (
        SummaryWriter(str(args.output / 'tensorboard'), purge_step=completed + 1)
        if rank == 0
        else None
    )
    if rank == 0:
        (args.output / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
        print(
            json.dumps(
                dict(event='start', restored_step=completed, position=position, contract=contract)
            ),
            flush=True,
        )

    transport = build_transport(args.family)
    target = (
        min(cfg['max_steps'], completed + args.stop_after) if args.stop_after else cfg['max_steps']
    )
    if completed > target:
        raise ValueError('Restored checkpoint exceeds target step.')

    if completed == target and args.eval_every:
        from latent_official.evaluation import evaluate_ema

        evaluate_ema(
            ema,
            vae,
            args.family,
            completed,
            args.output,
            variant=canonical_variant,
            wait_for_metric=True,
        )

    model.train()
    for step in range(completed, target):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        average = torch.zeros((), device='cuda')

        for micro in range(accumulation):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            sampler.commit()
            images = batch['images'].cuda(non_blocking=True)
            labels = batch['labels'].cuda(non_blocking=True)
            latent = vae.encode(images, batch['ids'], batch['flips'])
            sync = ddp.no_sync() if world > 1 and micro < accumulation - 1 else nullcontext()
            with sync:
                loss, _ = training_loss(
                    transport, ddp, latent, labels, mixed_precision=args.family == 'lightning'
                )
                (loss / accumulation).backward()
            average += loss.detach() / accumulation

        finite = torch.isfinite(average).to(torch.int32)
        norm = torch.nn.utils.get_total_norm(
            [p.grad for p in model.parameters() if p.grad is not None]
        )
        finite *= torch.isfinite(norm).to(torch.int32)
        if world > 1:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            dist.all_reduce(average)
            average /= world
        if not finite.item():
            raise FloatingPointError(f'Nonfinite step {step + 1}')

        optimizer.step()
        update_ema(ema, model, cfg['ema'])
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0

        if rank == 0:
            row = dict(
                step=step + 1,
                loss=average.item(),
                grad_norm=norm.item(),
                ms=elapsed,
                epoch=(step + 1) * cfg['global_batch_size'] / len(dataset),
                peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            )
            print(json.dumps(row), flush=True)
            with (args.output / 'metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            writer.add_scalar('Loss/train', average.item(), step + 1)
            writer.add_scalar('Time/step_ms', elapsed, step + 1)

        should_eval = args.eval_every and ((step + 1) % args.eval_every == 0 or step + 1 == target)
        if (step + 1) % args.checkpoint_every == 0 or step + 1 in (100, target) or should_eval:
            states = [None] * world
            if world > 1:
                dist.all_gather_object(states, rng_state())
            else:
                states = [rng_state()]
            if rank == 0:
                save_checkpoint(
                    args.output / 'checkpoints' / f'{step + 1:09d}.pt',
                    model,
                    ema,
                    optimizer,
                    step=step + 1,
                    data_state=sampler.state_dict(),
                    contract=contract,
                    rank_rng_states=states,
                )
                if args.auto_local_resume:
                    saved_ckpts = sorted((args.output / 'checkpoints').glob('[0-9]*.pt'))
                    for old_ckpt in saved_ckpts[:-2]:
                        old_step = int(old_ckpt.stem)
                        keep_milestone = args.eval_every and (old_step % args.eval_every == 0)
                        if not keep_milestone and old_step != target:
                            old_ckpt.unlink(missing_ok=True)
                writer.flush()
            if world > 1:
                dist.barrier()

        if should_eval:
            optimizer.zero_grad(set_to_none=True)
            from latent_official.evaluation import evaluate_ema

            evaluate_ema(
                ema,
                vae,
                args.family,
                step + 1,
                args.output,
                variant=canonical_variant,
                wait_for_metric=step + 1 == target,
            )
            if world > 1:
                dist.barrier()

    if writer:
        writer.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
