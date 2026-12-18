"""Official-sampler EMA generation; the unchanged ADM evaluator runs on CPU asynchronously."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
import torch.distributed as dist
from .model import build_sampler
from .recipes import recipe
from .state import rng_state, restore_rng
from .upstream import ROOT


def start_metric(directory, output, *, wait=False):
    """Keep final scoring inside the training lifetime, and propagate failures."""
    directory = Path(directory)
    metric_python = os.environ.get("OFFICIAL_METRIC_PYTHON", sys.executable)
    command = [metric_python, str(ROOT / "tools/score_official_latent.py"),
               "--samples", str(directory / "samples.npz"),
               "--reference", os.environ["OFFICIAL_FID_REFERENCE"],
               "--output", str(directory), "--tensorboard", str(Path(output) / "tensorboard")]
    with (directory / "score.log").open("ab") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "24"})
    (directory / "metric-pid").write_text(str(process.pid))
    if wait:
        try:
            code = process.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            raise RuntimeError(f"Official metric timed out; inspect {directory}/score.log")
        if code != 0:
            raise RuntimeError(f"Official metric exited {code}; inspect {directory}/score.log")
        score = directory / "score.json"
        if not score.exists():
            raise RuntimeError(f"Official metric exited without score.json: {directory}")
        result = json.loads(score.read_text())
        metadata = json.loads((directory / "metadata.json").read_text())
        if any(result.get(k) != metadata[k] for k in ("family", "variant", "step", "count")):
            raise RuntimeError("Official metric result provenance mismatch")
        if not all(math.isfinite(result.get(k, float("nan"))) for k in
                   ("fid", "sfid", "inception_score", "precision", "recall")):
            raise RuntimeError("Official metric returned nonfinite/missing scores")
        print(f"FINAL_EMA_METRIC_COMPLETE step={metadata['step']} fid={result['fid']}", flush=True)
    return process.pid


@torch.no_grad()
def evaluate_ema(model, vae, family, step, output, *, num_samples=50000, batch_size=4,
                 variant="e8", wait_for_metric=False):
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    directory = Path(output) / "eval" / f"{step:09d}"
    directory.mkdir(parents=True, exist_ok=True)
    already_scored = [rank == 0 and (directory / "score.json").exists()]
    if world > 1:
        dist.broadcast_object_list(already_scored, src=0)
    if already_scored[0]:
        if rank == 0:
            print(f"EMA_SCORE_ALREADY_EXISTS step={step}", flush=True)
        return
    saved_rng = rng_state()
    torch.manual_seed(10000 + rank)
    cfg = recipe(family, variant)
    sampler = build_sampler(family)
    guided = cfg["cfg"] > 1
    nfe = 0
    generated = 0
    pixel_file = directory / "samples.npy"
    pixels = np.lib.format.open_memmap(pixel_file, mode="w+", dtype=np.uint8,
                                      shape=(num_samples, 256, 256, 3)) if rank == 0 else None
    metric_status = [None]
    try:
        for iteration in range(math.ceil(num_samples / (batch_size * world))):
            z = torch.randn(batch_size, cfg["in_channels"], cfg["input_size"], cfg["input_size"], device="cuda")
            y = torch.randint(0, 1000, (batch_size,), device="cuda")
            if guided:
                z = torch.cat([z, z])
                y = torch.cat([y, torch.full_like(y, 1000)])
            def forward(x, t, **_):
                nonlocal nfe
                nfe += 1
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=family == "lightning"):
                    if guided:
                        value = model.forward_with_cfg(x, t, y, cfg["cfg"], cfg_interval=True,
                                                       cfg_interval_start=cfg["cfg_interval_start"])
                    else:
                        value = model(x, t, y)
                return value.float()
            latent = sampler(z, forward)[-1]
            if guided:
                latent = latent[:batch_size]
            images = vae.decode(latent)
            if not torch.isfinite(images).all():
                raise FloatingPointError("Nonfinite EMA sample")
            images = torch.clamp(127.5 * images + 128, 0, 255).permute(0, 2, 3, 1).to(torch.uint8).contiguous()
            gathered = [torch.empty_like(images) for _ in range(world)] if rank == 0 else None
            if world > 1:
                dist.gather(images, gather_list=gathered, dst=0)
            else:
                gathered = [images]
            if rank == 0:
                for chunk in gathered:
                    count = min(len(chunk), num_samples - generated)
                    if count:
                        pixels[generated:generated + count] = chunk[:count].cpu().numpy()
                        generated += count
                if iteration % 20 == 0:
                    print(f"EMA_SAMPLING step={step} images={generated}/{num_samples}", flush=True)
        if rank == 0:
            pixels.flush()
            target = directory / "samples.npz"
            temporary = target.with_suffix(".partial")
            with temporary.open("wb") as stream:
                np.savez(stream, arr_0=pixels)
            temporary.replace(target)
            del pixels
            pixel_file.unlink()  # Redundant staging array, retained in samples.npz.
            metadata = dict(family=family, variant=variant, step=step, ema=cfg["ema"],
                            count=num_samples, sampler=cfg["sampler"], cfg=cfg["cfg"],
                            cfg_interval_start=cfg.get("cfg_interval_start"), guidance_channels=3,
                            world_size=world, seed=10000, rank0_nfe=nfe,
                            evaluator="official_ADM_22e0df8183507e13a7813f8d38d51b072ca1e67c")
            (directory / "metadata.json").write_text(json.dumps(metadata, indent=2))
            print(f"EMA_SAMPLES_READY step={step} count={generated}", flush=True)
            try:
                start_metric(directory, output, wait=wait_for_metric)
            except Exception as error:
                if not wait_for_metric:
                    raise
                metric_status[0] = f"{type(error).__name__}: {error}"
        if wait_for_metric:
            # Keep every CUDA worker alive until rank0 has a validated score.
            # Previously final DDP teardown could kill its asynchronous scorer.
            if world > 1:
                dist.broadcast_object_list(metric_status, src=0)
            if metric_status[0] is not None:
                raise RuntimeError(metric_status[0])
    finally:
        restore_rng(saved_rng)
