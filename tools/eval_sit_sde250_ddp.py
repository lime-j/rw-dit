#!/usr/bin/env python3
"""Distributed DDP wrapper for final SiT-XL/2 50K Euler-Maruyama SDE-250 ADM evaluation.

Replays the exact 32 logical RNG streams (seed=10000..10031, batch_per_logical_rank=4)
of tools/eval_official_latent_standalone.py across any physical WORLD_SIZE (e.g., 8, 16, 32),
gathers completed shards to rank 0, assembles samples.npz, and launches tools/score_official_latent.py
for both Table 6 protocols:
  - sit-sde250-nocfg  (CFG=1.0) -> eval/000400000-sde250-nocfg/score.json
  - sit-sde250-cfg1p5 (CFG=1.5) -> eval/000400000-sde250-cfg1p5/score.json
"""
import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.distributed as dist
from latent_official.model import build_model
from latent_official.recipes import recipe
from latent_official.vae import OnlineVAE
from tools.eval_official_latent_standalone import (
    FINAL_STEPS,
    atomic_json,
    batches,
    build_evaluation_sampler,
    digest,
    evaluation_recipe,
    initial_inputs,
    metric_preflight,
    sample_latents,
)


def run_protocol(protocol, model, vae, training_cfg, ckpt_sha, run_root, reference, metric_python, rank, world, wait_for_score=False):
    step = FINAL_STEPS["sit"]
    short = "sde250-nocfg" if protocol == "sit-sde250-nocfg" else "sde250-cfg1p5"
    out_dir = run_root / "eval" / f"{step:09d}-{short}"
    done = [False]
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        done[0] = (out_dir / "score.json").exists()
    if world > 1:
        dist.broadcast_object_list(done, src=0)
    if done[0]:
        if rank == 0:
            print(f"SDE250_ALREADY_SCORED protocol={protocol}", flush=True)
        return

    cfg = evaluation_recipe(training_cfg, protocol)
    sampler = build_evaluation_sampler("sit", cfg)
    local_shards = {}
    for logical_rank in range(rank, 32, world):
        parts = list(batches(logical_rank, count=50000, world=32, batch=4))
        count = sum(size for _, _, size in parts)
        buf = np.empty((count, 256, 256, 3), dtype=np.uint8)
        torch.manual_seed(10000 + logical_rank)
        offset, nfe = 0, 0
        t0 = time.time()
        with torch.no_grad():
            for iteration, _, size in parts:
                z, labels = initial_inputs(cfg, batch=4, device="cuda")
                latent, batch_nfe = sample_latents(model, sampler, cfg, z, labels)
                nfe += batch_nfe
                images = vae.decode(latent)
                if not torch.isfinite(images).all():
                    raise FloatingPointError(f"Nonfinite EMA image on logical_rank={logical_rank}")
                images = torch.clamp(127.5 * images + 128, 0, 255).permute(0, 2, 3, 1).to(torch.uint8)
                buf[offset:offset + size] = images[:size].cpu().numpy()
                offset += size
                if rank == 0 and iteration % 25 == 0:
                    print(json.dumps(dict(event="SDE250_PROGRESS", protocol=protocol,
                                          logical_rank=logical_rank, generated=offset,
                                          total=count, elapsed=round(time.time() - t0, 1))), flush=True)
        local_shards[logical_rank] = (buf, nfe)

    # Gather each of the 32 logical shards onto rank 0 cleanly via CUDA byte tensor broadcast/send
    if rank == 0:
        staging = out_dir / "samples.npy.partial"
        merged = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=(50000, 256, 256, 3))
        rank0_nfe = 0
    for logical_rank in range(32):
        owner = logical_rank % world
        parts = list(batches(logical_rank, count=50000, world=32, batch=4))
        expected = sum(size for _, _, size in parts)
        if world == 1 or owner == 0:
            if rank == 0:
                pixels, nfe = local_shards[logical_rank]
                if logical_rank == 0:
                    rank0_nfe = nfe
        else:
            if rank == owner:
                pixels, _ = local_shards[logical_rank]
                tensor = torch.from_numpy(pixels).cuda()
                dist.send(tensor, dst=0)
                del tensor
            elif rank == 0:
                tensor = torch.empty((expected, 256, 256, 3), dtype=torch.uint8, device="cuda")
                dist.recv(tensor, src=owner)
                pixels = tensor.cpu().numpy()
                del tensor
        if world > 1:
            dist.barrier()
        if rank == 0:
            offset = 0
            for _, start, size in parts:
                merged[start:start + size] = pixels[offset:offset + size]
                offset += size

    if rank == 0:
        merged.flush()
        target = out_dir / "samples.npz"
        temp = target.with_suffix(".partial")
        with temp.open("wb") as stream:
            np.savez(stream, arr_0=merged)
        temp.replace(target)
        del merged
        staging.unlink()
        metadata = dict(
            family="sit", variant=training_cfg["variant"], step=step, ema=cfg["ema"], count=50000,
            sampler=cfg["sampler"], sampler_mode="sde", reuse_drift_score_forward=True, nfe_per_batch=250,
            cfg=cfg["cfg"], cfg_interval_start=None, guidance_channels=3 if cfg["cfg"] > 1 else 0,
            conditional_generation=True, guidance_enabled=cfg["cfg"] > 1,
            sampling_precision=cfg["sampling_precision"], evaluation_protocol=protocol,
            world_size=32, execution_world_size=world, seed=10000, rank0_nfe=rank0_nfe,
            evaluator="official_ADM_22e0df8183507e13a7813f8d38d51b072ca1e67c",
            checkpoint_sha256=ckpt_sha,
        )
        atomic_json(out_dir / "metadata.json", metadata)
        executable = metric_preflight(metric_python)
        cmd = [
            str(executable),
            str(Path(__file__).resolve().parent / "score_official_latent.py"),
            "--samples", str(target),
            "--reference", str(reference),
            "--output", str(out_dir),
            "--tensorboard", str(run_root / "tensorboard"),
        ]
        with (out_dir / "score.log").open("ab") as logf:
            child = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "24"})
        (out_dir / "metric-pid").write_text(str(child.pid))
        print(f"SDE250_SCORER_LAUNCHED protocol={protocol} pid={child.pid}", flush=True)
    score_err = [None]
    if wait_for_score and rank == 0:
        try:
            rc = child.wait(timeout=7200)
            if rc != 0 or not (out_dir / "score.json").exists():
                score_err[0] = f"ADM scorer failed for {protocol} (rc={rc}); check {out_dir / 'score.log'}"
        except Exception as exc:
            child.kill()
            child.wait()
            score_err[0] = f"ADM scorer exception for {protocol}: {exc}"
    if world > 1:
        dist.broadcast_object_list(score_err, src=0)
        dist.barrier()
    if score_err[0]:
        raise RuntimeError(score_err[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=["baseline", "gr-s1", "dual", "e4", "e8"], required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--sd-vae-path", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--metric-python", type=Path, required=True)
    p.add_argument("--protocols", default="sit-sde250-nocfg,sit-sde250-cfg1p5")
    p.add_argument("--wait-for-score", action="store_true", help="Keep DDP ranks barrier-synced until rank 0 finishes CPU ADM scoring")
    args = p.parse_args()

    torch.set_num_threads(4)
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl", device_id=torch.device("cuda", local), timeout=timedelta(hours=2))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    step = FINAL_STEPS["sit"]
    training_cfg = recipe("sit", args.variant)
    model = build_model("sit", args.variant).eval().requires_grad_(False)

    if rank == 0:
        ckpt_path = args.run_root / "checkpoints" / f"{step:09d}.pt"
        if not ckpt_path.exists():
            alt = args.run_root / "restore" / f"{step:09d}.pt"
            if alt.exists():
                ckpt_path = alt
            else:
                raise FileNotFoundError(f"Final SiT checkpoint not found at {ckpt_path}")
        metric_preflight(args.metric_python)
        ckpt_sha = digest(ckpt_path)
        payload = torch.load(ckpt_path, map_location="cpu", mmap=True, weights_only=False)
        if payload.get("step") != step or payload.get("contract", {}).get("recipe") != training_cfg:
            raise ValueError("Final checkpoint step/recipe mismatch")
        model.load_state_dict(payload["ema"], strict=True)
        del payload
    else:
        ckpt_sha = ""

    model.cuda()
    box = [ckpt_sha]
    if world > 1:
        dist.broadcast_object_list(box, src=0)
        for tensor in model.state_dict().values():
            dist.broadcast(tensor, src=0)
    ckpt_sha = box[0]
    vae = OnlineVAE("sit", microbatch=4, sd_path=str(args.sd_vae_path)).cuda()

    for proto in [x.strip() for x in args.protocols.split(",") if x.strip()]:
        run_protocol(proto, model, vae, training_cfg, ckpt_sha, args.run_root,
                     args.reference, args.metric_python, rank, world, wait_for_score=args.wait_for_score)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
