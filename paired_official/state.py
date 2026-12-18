"""Atomic checkpoint persistence with EMA, FP16 scaler, and per-rank RNG state."""

import os
from pathlib import Path
import tempfile

import torch

from latent_official.state import make_ema, restore_rng, rng_state, update_ema

__all__ = ['make_ema', 'restore', 'restore_parent', 'rng_state', 'save', 'update_ema']


def save(path, model, ema, optimizer, scaler, *, step, data_state, contract, rank_rng):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        version=2,
        model=model.state_dict(),
        ema=ema.state_dict(),
        optimizer=optimizer.state_dict(),
        scaler=scaler.state_dict(),
        step=step,
        data_state=data_state,
        contract=contract,
        rank_rng_states=rank_rng,
    )
    fd, temp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def restore(path, model, ema, optimizer, scaler, *, contract, rank=0, world=1):
    value = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    required = {
        'version',
        'model',
        'ema',
        'optimizer',
        'scaler',
        'step',
        'data_state',
        'contract',
        'rank_rng_states',
    }
    if not required.issubset(value) or value['version'] != 2 or value['contract'] != contract:
        raise ValueError('Incomplete checkpoint or changed scientific/runtime contract.')
    if len(value['rank_rng_states']) != world or not 0 <= value['step'] <= contract['recipe']['max_steps']:
        raise ValueError('Resume topology or step mismatch.')
    if scaler.is_enabled() and not value['scaler']:
        raise ValueError('Missing FP16 scaler state.')

    model.load_state_dict(value['model'], strict=True)
    ema.load_state_dict(value['ema'], strict=True)
    optimizer.load_state_dict(value['optimizer'])
    scaler.load_state_dict(value['scaler'])
    restore_rng(value['rank_rng_states'][rank])
    return value['step'], value['data_state']


def restore_parent(path, model, ema, optimizer, scaler, *, expected_recipe, expected_step, rank=0):
    """Restore an epoch-boundary parent checkpoint to continue training to higher max_steps."""
    value = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    required = {
        'version',
        'model',
        'ema',
        'optimizer',
        'scaler',
        'step',
        'data_state',
        'contract',
        'rank_rng_states',
    }
    if not required.issubset(value) or value['version'] != 2:
        raise ValueError('Incomplete parent checkpoint.')
    if value['step'] != expected_step:
        raise ValueError(f"Expected parent step {expected_step}, got {value['step']}.")

    parent_recipe = value['contract'].get('recipe', {})
    expected_epoch = expected_step // expected_recipe['steps_per_epoch']
    if value['data_state'] != {'epoch': expected_epoch, 'cursor': 0}:
        raise ValueError(
            f"Parent checkpoint is not at clean epoch boundary {expected_epoch}: {value['data_state']}"
        )
    diffs = {k for k in expected_recipe if parent_recipe.get(k) != expected_recipe[k]}
    if not diffs.issubset({'epochs', 'max_steps'}) or expected_recipe['max_steps'] <= expected_step:
        raise ValueError(f'Parent recipe mismatch: {diffs}')
    if scaler.is_enabled() and not value['scaler']:
        raise ValueError('Missing FP16 scaler in parent checkpoint.')

    model.load_state_dict(value['model'], strict=True)
    ema.load_state_dict(value['ema'], strict=True)
    optimizer.load_state_dict(value['optimizer'])
    scaler.load_state_dict(value['scaler'])
    rng_list = value['rank_rng_states']
    if not rng_list:
        raise ValueError('Empty rank_rng_states in parent checkpoint.')
    restore_rng(rng_list[rank % len(rng_list)])
    return value['step'], value['data_state']
