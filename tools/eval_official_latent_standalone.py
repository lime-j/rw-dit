#!/usr/bin/env python3
"""Resume-safe EMA evaluation with independent GPU workers, then blocking CPU scoring.

The 32 original rank-local RNG streams, batch size four, and gather order are
preserved on fewer physical GPUs. No optimizer, DataLoader, DDP or NCCL is used.
Training and its original evaluator are intentionally unchanged.
"""
import argparse
import base64
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

FINAL_STEPS = {"lightning": 80000, "sit": 400000}
EVALUATION_PROTOCOLS = ("original", "lightning-nocfg", "lightning-official64-cfg",
                        "sit-sde250-nocfg", "sit-sde250-cfg1p5")


def evaluation_recipe(training_recipe, protocol="original"):
    """Sampling overrides never alter the checkpoint's training contract."""
    if protocol not in EVALUATION_PROTOCOLS:
        raise ValueError(f"Unknown evaluation protocol: {protocol}")
    cfg = deepcopy(training_recipe)
    if protocol.startswith("lightning-") and cfg["family"] != "lightning":
        raise ValueError("Lightning sampling protocols require a Lightning checkpoint")
    if protocol.startswith("sit-") and cfg["family"] != "sit":
        raise ValueError("SiT sampling protocols require a SiT checkpoint")
    if protocol == "lightning-nocfg":
        cfg.update(cfg=1., cfg_interval_start=None, sampling_precision="bf16")
    elif protocol == "lightning-official64-cfg":
        cfg.update(cfg=10., cfg_interval_start=.10, sampling_precision="fp32_tf32")
    elif protocol.startswith("sit-sde250-"):
        cfg.update(cfg=1. if protocol.endswith("nocfg") else 1.5,
                   cfg_interval_start=None, sampling_precision="fp32_tf32",
                   sampler_mode="sde", reuse_drift_score_forward=True,
                   sampler=dict(sampling_method="Euler", num_steps=250,
                                diffusion_form="sigma", diffusion_norm=1.,
                                last_step="Mean", last_step_size=.04))
    return cfg


def reuse_consecutive_forward_pair(model):
    """Reuse SiT SDE's identical drift/score forward, without changing its math.

    The frozen sampler invokes the deterministic eval model twice on the SAME
    x/t tensor objects per update. Consume each cache entry once; never cache
    across solver updates or sampling batches. Mutation invalidates the entry.
    """
    previous = None

    def forward(x, t, **kwargs):
        nonlocal previous
        if (previous is not None and not kwargs and previous[0] is x
                and previous[1] is t and previous[2] == (x._version, t._version)):
            value = previous[3]
            previous = None
            return value
        value = model(x, t, **kwargs)
        previous = (x, t, (x._version, t._version), value) if not kwargs else None
        return value

    return forward


def build_evaluation_sampler(family, cfg):
    from latent_official.model import build_sampler, build_transport
    from latent_official.upstream import transport_module
    if cfg.get("sampler_mode") != "sde":
        return build_sampler(family)
    if family != "sit":
        raise ValueError("The SDE evaluation override is SiT-only")
    sampler = transport_module(family).Sampler(build_transport(family)).sample_sde(**cfg["sampler"])

    def sample(z, forward):
        return sampler(z, reuse_consecutive_forward_pair(forward))

    return sample


def metric_interpreter(path):
    # A venv's python is commonly a symlink. resolve() switches to the base
    # interpreter and silently discards the venv's installed metric packages.
    return Path(os.path.abspath(os.fspath(path)))


def metric_preflight(path):
    executable = metric_interpreter(path)
    command = [str(executable), "-c", (
        "import sys,tensorflow,numpy,scipy; "
        "print('METRIC_RUNTIME_OK',sys.executable,tensorflow.__version__,"
        "numpy.__version__,scipy.__version__,flush=True)"
    )]
    subprocess.run(command, check=True, timeout=120,
                   env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return executable


def score_samples(args):
    executable = metric_preflight(args.metric_python)
    command = [str(executable), str(args.staged / "source/tools/score_official_latent.py"),
               "--samples", str(args.output / "samples.npz"),
               "--reference", str(args.staged / "reference/VIRTUAL_imagenet256_labeled.npz"),
               "--output", str(args.output), "--tensorboard", str(args.output / "tensorboard")]
    with (args.output / "score.log").open("ab") as stream:
        subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "24"})


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def batches(rank, count=50000, world=32, batch=4):
    if not 0 <= rank < world or count < 1 or batch < 1:
        raise ValueError("Invalid sample partition")
    for iteration in range((count + world * batch - 1) // (world * batch)):
        start = iteration * world * batch + rank * batch
        size = min(batch, count - start)
        if size > 0:
            yield iteration, start, size


def validate_checkpoint(payload, cfg, sources, record):
    contract = payload.get("contract", {})
    if payload.get("version") != 1 or payload.get("step") != FINAL_STEPS[cfg["family"]]:
        raise ValueError("Not the complete final checkpoint")
    if "step" in record and record["step"] != payload["step"]:
        raise ValueError("Checkpoint record step mismatch")
    if contract.get("recipe") != cfg or contract.get("source") != sources:
        raise ValueError("Checkpoint recipe/source mismatch")
    if contract.get("s3_contract") != record["contract"] or contract.get("seed") != 0:
        raise ValueError("Checkpoint experiment provenance mismatch")
    if contract.get("world") != 32 or contract.get("smoke_xl") or not payload.get("ema"):
        raise ValueError("Invalid production EMA checkpoint")


def check_manifest(path, expected):
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("Existing evaluation has a different protocol/checkpoint")
    else:
        atomic_json(path, expected)


def initial_inputs(cfg, batch=4, device="cuda", generator=None):
    import torch
    z = torch.randn(batch, cfg["in_channels"], cfg["input_size"], cfg["input_size"],
                    device=device, generator=generator)
    labels = torch.randint(0, 1000, (batch,), device=device, generator=generator)
    return z, labels


def sample_latents(model, sampler, cfg, z, labels):
    """Replay the frozen evaluator's guided/unguided and precision branches."""
    import torch
    precision = cfg.get("sampling_precision", "bf16" if cfg["family"] == "lightning" else "fp32_tf32")
    if precision not in ("bf16", "fp32_tf32"):
        raise ValueError(f"Unknown sampling precision: {precision}")
    guided = cfg["cfg"] > 1
    batch = len(z)
    if guided:
        z = torch.cat([z, z])
        labels = torch.cat([labels, torch.full_like(labels, 1000)])
    nfe = 0

    def forward(x, t, **_):
        nonlocal nfe
        nfe += 1
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            if guided:
                if cfg["family"] == "sit":
                    value = model.forward_with_cfg(x, t, labels, cfg["cfg"])
                else:
                    value = model.forward_with_cfg(x, t, labels, cfg["cfg"], cfg_interval=True,
                                                   cfg_interval_start=cfg["cfg_interval_start"])
            else:
                value = model(x, t, labels)
        return value.float()

    latent = sampler(z, forward)[-1]
    return (latent[:batch] if guided else latent), nfe


def worker(args, cfg, record, fingerprint, training_cfg=None):
    import numpy as np
    import torch
    from latent_official.model import build_model
    from latent_official.upstream import SOURCES
    from latent_official.vae import OnlineVAE
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    step = FINAL_STEPS[args.family]
    payload = torch.load(args.staged / f"{step:09d}.pt", map_location="cpu", mmap=True, weights_only=False)
    validate_checkpoint(payload, training_cfg if training_cfg is not None else cfg, SOURCES, record)
    model = build_model(args.family, cfg["variant"]).eval().requires_grad_(False)
    model.load_state_dict(payload["ema"], strict=True)
    model.cuda()
    del payload
    vae = OnlineVAE(args.family, microbatch=4, sd_path=args.vae_dir,
                    va_path=args.vae_dir / "vavae-imagenet256-f16d32-dinov2.pt",
                    stats_path=args.vae_dir / "latents_stats.pt").cuda()
    sampler = build_evaluation_sampler(args.family, cfg)
    print(f"EMA_LOADED family={args.family} step={step} worker={args.worker_index}", flush=True)
    for rank in range(args.worker_index, 32, len(args.devices)):
        path = args.output / "shards" / f"rank{rank:02d}.npy"
        marker = path.with_suffix(".json")
        parts = list(batches(rank))
        count = sum(size for _, _, size in parts)
        if marker.exists():
            saved = json.loads(marker.read_text())
            if (saved["fingerprint"] != fingerprint or saved["count"] != count
                    or not path.exists() or digest(path) != saved["sha256"]):
                raise ValueError("Completed shard integrity mismatch")
            print("SHARD_REUSED", rank, count, flush=True)
            continue
        temporary = path.with_suffix(".partial")
        pixels = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.uint8,
                                          shape=(count, 256, 256, 3))
        torch.manual_seed(10000 + rank)
        offset, nfe = 0, 0
        started = time.time()
        with torch.no_grad():
            for iteration, _, size in parts:
                z, labels = initial_inputs(cfg)
                latent, batch_nfe = sample_latents(model, sampler, cfg, z, labels)
                nfe += batch_nfe
                images = vae.decode(latent)
                if not torch.isfinite(images).all():
                    raise FloatingPointError("Nonfinite EMA image")
                images = torch.clamp(127.5 * images + 128, 0, 255).permute(0, 2, 3, 1).to(torch.uint8)
                pixels[offset:offset + size] = images[:size].cpu().numpy()
                offset += size
                if iteration % 10 == 0:
                    status = dict(logical_rank=rank, generated=offset, total=count,
                                  elapsed=time.time() - started, nfe=nfe)
                    atomic_json(args.output / f"worker{args.worker_index}.json", status)
                    print(json.dumps(status), flush=True)
        pixels.flush()
        del pixels
        temporary.replace(path)
        atomic_json(marker, dict(fingerprint=fingerprint, count=count, sha256=digest(path), nfe=nfe))
        print("SHARD_COMPLETE", rank, count, flush=True)


def assemble(directory, fingerprint, count=50000, world=32, batch=4):
    import numpy as np
    staging = directory / "samples.npy.partial"
    merged = np.lib.format.open_memmap(staging, mode="w+", dtype=np.uint8, shape=(count, 256, 256, 3))
    for rank in range(world):
        path = directory / "shards" / f"rank{rank:02d}.npy"
        marker = json.loads(path.with_suffix(".json").read_text())
        parts = list(batches(rank, count, world, batch))
        expected = sum(size for _, _, size in parts)
        if marker["fingerprint"] != fingerprint or digest(path) != marker["sha256"]:
            raise ValueError("Shard provenance/checksum mismatch")
        pixels = np.load(path, mmap_mode="r")
        if pixels.shape != (expected, 256, 256, 3) or pixels.dtype != np.uint8:
            raise ValueError("Wrong shard shape/dtype")
        offset = 0
        for _, start, size in parts:
            merged[start:start + size] = pixels[offset:offset + size]
            offset += size
    merged.flush()
    target = directory / "samples.npz"
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as stream:
        np.savez(stream, arr_0=merged)
    temporary.replace(target)
    del merged
    staging.unlink()  # Only this run's redundant, successfully packaged staging file.



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--staged", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--vae-dir", type=Path, required=True)
    p.add_argument("--metric-python", type=Path, required=True)
    p.add_argument("--devices", default="0,1,2,3,4,5,6,7")
    p.add_argument("--family", choices=FINAL_STEPS, default="lightning")
    p.add_argument("--variant", choices=("baseline", "gr-s1", "dual", "e4", "e8"), default="e8")
    p.add_argument("--publication-name", default="local-20260914")
    p.add_argument("--worker-index", type=int)
    p.add_argument("--eval-protocol", choices=EVALUATION_PROTOCOLS, default="original")
    args = p.parse_args()
    step = FINAL_STEPS[args.family]
    if not args.publication_name or "/" in args.publication_name or args.publication_name in (".", ".."):
        raise ValueError("Expected one publication directory name")
    for name in ("staged", "output", "vae_dir"):
        setattr(args, name, getattr(args, name).resolve())
    args.metric_python = metric_interpreter(args.metric_python)
    args.devices = args.devices.split(",")
    if len(set(args.devices)) != len(args.devices) or not 1 <= len(args.devices) <= 32:
        raise ValueError("Expected distinct physical CUDA devices")
    source = args.staged / "source"
    sys.path.insert(0, str(source))
    from latent_official.recipes import recipe
    training_cfg = recipe(args.family, args.variant)
    cfg = evaluation_recipe(training_cfg, args.eval_protocol)
    record = json.loads((args.staged / "checkpoint-record.json").read_text())
    valid_suffixes = tuple(f":{args.family}:{args.variant}:{w}:seed0" for w in (8, 16, 32))
    if record["step"] != step or not record["contract"].endswith(valid_suffixes):
        raise ValueError("Staged checkpoint family/step mismatch")
    manifest = dict(record=record, recipe=training_cfg, samples=50000, logical_world=32,
                    batch_per_logical_rank=4, seed=10000, script_sha256=digest(Path(__file__)))
    if args.eval_protocol != "original":
        manifest.update(evaluation_protocol=args.eval_protocol, evaluation_recipe=cfg)
    # JSON normalization makes tuple-containing recipes round-trip predictably.
    manifest = json.loads(json.dumps(manifest))
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if args.worker_index is not None:
        worker(args, cfg, record, fingerprint, training_cfg)
        return
    if digest(args.staged / f"{step:09d}.pt") != record["sha256"]:
        raise ValueError("Checkpoint checksum mismatch")
    args.output.mkdir(parents=True, exist_ok=True)
    run_lock = (args.output / "driver.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError(f"Another evaluator owns {args.output}") from None
    (args.output / "shards").mkdir(exist_ok=True)
    check_manifest(args.output / "manifest.json", manifest)
    if (args.output / "score.json").exists():
        print((args.output / "score.json").read_text(), flush=True)
        return
    metric_preflight(args.metric_python)  # Fail before expensive GPU generation.
    children, streams = [], []
    try:
        for index, device in enumerate(args.devices):
            stream = (args.output / f"worker{index}.log").open("ab")
            streams.append(stream)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": device, "TORCHDYNAMO_DISABLE": "1",
                   "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4"}
            command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--worker-index", str(index)]
            children.append(subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env))
        print(f"EVAL_STARTED family={args.family} physical_gpus={len(children)} logical_ranks=32 step={step}", flush=True)
        while any(child.poll() is None for child in children):
            bad = [child.returncode for child in children if child.returncode not in (None, 0)]
            if bad:
                raise RuntimeError(f"Evaluation worker failed: {bad}")
            time.sleep(2)
        if any(child.returncode != 0 for child in children):
            raise RuntimeError("Evaluation worker failed")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            child.wait()
        for stream in streams:
            stream.close()
    assemble(args.output, fingerprint)
    rank0 = json.loads((args.output / "shards/rank00.json").read_text())
    metadata = dict(family=args.family, variant=args.variant, step=step, ema=cfg["ema"], count=50000,
                    sampler=cfg["sampler"], cfg=cfg["cfg"], cfg_interval_start=cfg.get("cfg_interval_start"),
                    guidance_channels=3 if cfg["cfg"] > 1 else 0,
                    world_size=32, execution_world_size=len(args.devices), seed=10000,
                    rank0_nfe=rank0["nfe"], evaluator="official_ADM_22e0df8183507e13a7813f8d38d51b072ca1e67c",
                    checkpoint_sha256=record["sha256"], recovery="independent_workers_same_32_rng_streams")
    if args.eval_protocol != "original":
        metadata.update(evaluation_protocol=args.eval_protocol, sampling_precision=cfg["sampling_precision"],
                        conditional_generation=True, guidance_enabled=cfg["cfg"] > 1)
    if cfg.get("sampler_mode") == "sde":
        metadata.update(sampler_mode="sde", reuse_drift_score_forward=True, nfe_per_batch=250)
    atomic_json(args.output / "metadata.json", metadata)
    print(f"EMA_SAMPLES_READY family={args.family} step={step} count=50000", flush=True)
    score_samples(args)
    print((args.output / "score.json").read_text(), flush=True)


if __name__ == "__main__":
    main()
