"""Local atomic checkpoints; independent of any cluster storage backend."""
from copy import deepcopy
import os
from pathlib import Path
import random
import tempfile
import numpy as np
import torch


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        # DDP has one active GPU per process. Do not create CUDA contexts on
        # every other GPU just to capture/restore unused generators.
        torch.cuda.set_rng_state(state["cuda"])


def make_ema(model):
    return deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(ema, model, decay=.9999):
    params = dict(model.named_parameters())
    for name, target in ema.named_parameters():
        target.mul_(decay).add_(params[name].detach(), alpha=1 - decay)


def save_checkpoint(path, model, ema, optimizer, *, step, data_state, contract, rank_rng_states=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(version=1, model=model.state_dict(), ema=ema.state_dict(),
                   optimizer=optimizer.state_dict(), step=step, data_state=data_state,
                   contract=contract, rng=rng_state(), rank_rng_states=rank_rng_states)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def restore_checkpoint(path, model, ema, optimizer, *, contract, min_step=0):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"version", "model", "ema", "optimizer", "step", "data_state", "contract", "rng"}
    if not required.issubset(payload) or payload["version"] != 1:
        raise ValueError("Not a complete official-latent checkpoint")
    if payload["contract"] != contract or payload["step"] < min_step:
        raise ValueError("Resume recipe/provenance/step mismatch")
    model.load_state_dict(payload["model"], strict=True)
    ema.load_state_dict(payload["ema"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    rank_states = payload.get("rank_rng_states")
    if torch.distributed.is_initialized():
        if rank_states is None or len(rank_states) != torch.distributed.get_world_size():
            raise ValueError("Missing per-rank RNG or changed resume topology")
        restore_rng(rank_states[torch.distributed.get_rank()])
    else:
        restore_rng(payload["rng"])
    return payload["step"], payload["data_state"]
