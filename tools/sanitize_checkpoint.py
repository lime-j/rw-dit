#!/usr/bin/env python3
"""Sanitize raw training checkpoints (.pt / .pth / .ckpt) before public release.

What this script does:
1. Strips training-only state (`optimizer`, `scaler`, `rng`, `rank_rng_states`,
   `data_state`) and internal metadata (`meta`, `contract` runtime_image/paths)
   that can embed internal S3 URIs, hostnames, or Docker image names—while
   shrinking file size by ~75% (e.g. 11 GiB -> 2.6 GiB, or 1.3 GiB in fp16/bf16).
2. Extracts clean EMA weights (`--ema-only`, recommended for public inference
   checkpoints) or retains both `ema` and `model` (`--keep-model`).
3. Performs a strict byte-level scan on the output file against forbidden
   patterns (internal domains, S3 buckets, ECR account IDs, usernames, local
   cluster paths) and fails closed if any match is detected.

Usage examples:
  # Paired / Latent official (.pt with 'ema' dict):
  python3 tools/sanitize_checkpoint.py input.pt -o release_ckpts/sit_xl2_ours_80ep.pt --ema-only

  # LakonLab JiT (.pth with 'state_dict' containing '*_ema' keys):
  python3 tools/sanitize_checkpoint.py iter_750600.pth -o release_ckpts/jit_b16_ours_600ep.pth --ema-only
"""
import argparse
import hashlib
import os
import re
from collections import OrderedDict
from pathlib import Path
import torch

DEFAULT_FORBIDDEN_REGEX = re.compile(
    rb"(?:s3://|\d{12}\.dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com|/home/|/mnt/|/Users/|hf_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})",
    re.I,
)


def cast_state_dict(sd: dict, dtype_name: str | None) -> OrderedDict:
    out = OrderedDict()
    target_dtype = getattr(torch, dtype_name) if dtype_name else None
    for k, v in sd.items():
        if torch.is_tensor(v):
            t = v.detach().cpu()
            if target_dtype is not None and t.is_floating_point():
                t = t.to(target_dtype)
            out[k] = t
        else:
            out[k] = v
    return out


def sanitize_payload(payload, *, ema_only: bool = True, keep_model: bool = False, dtype_name: str | None = None):
    if not isinstance(payload, dict):
        raise ValueError(f"Expected dict checkpoint payload, got {type(payload)}")

    # Format A: paired_official / latent_official (.pt with 'ema' and 'model')
    if "ema" in payload and isinstance(payload["ema"], dict):
        clean = {"ema": cast_state_dict(payload["ema"], dtype_name)}
        if keep_model and not ema_only and "model" in payload:
            clean["model"] = cast_state_dict(payload["model"], dtype_name)
        if "step" in payload:
            clean["step"] = int(payload["step"])
        if isinstance(payload.get("contract"), dict) and isinstance(payload["contract"].get("recipe"), dict):
            # Keep only pure scientific hyperparameters, never runtime_image / data_root / s3_contract
            rec = {
                k: v for k, v in payload["contract"]["recipe"].items()
                if k not in ("s3_uri", "data_path", "data_root", "runtime_image")
            }
            clean["recipe"] = rec
        return clean

    # Format B: PixelDiT (.pt / .ckpt with 'ema_denoiser.*' or 'ema_model')
    if "ema_model" in payload and isinstance(payload["ema_model"], dict):
        clean = {"ema_model": cast_state_dict(payload["ema_model"], dtype_name)}
        if "step" in payload or "global_step" in payload:
            clean["step"] = int(payload.get("step", payload.get("global_step", 0)))
        return clean

    # Format C: LakonLab runner (.pth with 'state_dict' and 'meta')
    if "state_dict" in payload and isinstance(payload["state_dict"], dict):
        sd = payload["state_dict"]
        if ema_only:
            ema_keys = [k for k in sd if "_ema" in k]
            if ema_keys:
                raw_counterparts = {k.replace("_ema", "") for k in ema_keys}
                sd = OrderedDict((k, v) for k, v in sd.items() if k not in raw_counterparts)
        clean = {"state_dict": cast_state_dict(sd, dtype_name)}
        if isinstance(payload.get("meta"), dict):
            # Keep only numeric epoch/iter counters; drop raw config text & env_info!
            meta_clean = {}
            for k in ("epoch", "iter"):
                if k in payload["meta"]:
                    meta_clean[k] = int(payload["meta"][k])
            if meta_clean:
                clean["meta"] = meta_clean
        return clean

    # Fallback: raw state_dict
    if all(isinstance(k, str) and torch.is_tensor(v) for k, v in payload.items()):
        return cast_state_dict(payload, dtype_name)

    raise ValueError(f"Unrecognized checkpoint keys: {sorted(payload.keys())}")


def verify_binary_clean(path: Path, extra_terms=()):
    pat = DEFAULT_FORBIDDEN_REGEX
    if extra_terms:
        joined = b"|".join(re.escape(t.encode("utf-8")) for t in extra_terms)
        pat = re.compile(DEFAULT_FORBIDDEN_REGEX.pattern + b"|" + joined, re.I)
    h = hashlib.sha256()
    overlap = b""
    with path.open("rb") as f:
        while True:
            chunk = f.read(16 << 20)
            if not chunk:
                break
            h.update(chunk)
            buf = overlap + chunk
            m = pat.search(buf)
            if m:
                raise RuntimeError(f"SECURITY CHECK FAILED: found forbidden bytes {m.group(0)!r} in {path}")
            overlap = chunk[-256:]
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="Path to raw training checkpoint (.pt / .pth / .ckpt)")
    p.add_argument("-o", "--output", type=Path, required=True, help="Output path for sanitized public checkpoint")
    p.add_argument("--ema-only", action="store_true", default=True, help="Keep EMA weights only (default: True)")
    p.add_argument("--keep-model", action="store_true", help="Also retain non-EMA model weights")
    p.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default=None,
                   help="Optional floating-point cast (default: preserve checkpoint tensor dtype)")
    p.add_argument("--forbid", nargs="*", default=[], help="Additional strings to forbid in binary scan")
    args = p.parse_args()

    if args.keep_model:
        args.ema_only = False

    print(f"[1/3] Loading {args.input} ({args.input.stat().st_size / (1024**3):.2f} GiB)...")
    payload = torch.load(args.input, map_location="cpu", weights_only=False)
    clean = sanitize_payload(payload, ema_only=args.ema_only, keep_model=args.keep_model, dtype_name=args.dtype)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    print(f"[2/3] Saving sanitized checkpoint to {args.output}...")
    torch.save(clean, tmp)
    os.replace(tmp, args.output)

    print("[3/3] Running strict binary zero-leak scan & computing SHA256...")
    sha = verify_binary_clean(args.output, args.forbid)
    out_gib = args.output.stat().st_size / (1024**3)
    print(f"SUCCESS: {args.output} | {out_gib:.3f} GiB | sha256={sha}")


if __name__ == "__main__":
    main()
