"""Scoped imports of unchanged, version-pinned upstream modules."""

from functools import lru_cache
from pathlib import Path
import sys
import types

from latent_official.upstream import gr_modules, load_file

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(None)
def jit_modules():
    root = ROOT / 'paired_official/vendor/jit'
    keys = ('util', 'util.model_util', 'model_jit')
    saved = {key: sys.modules.get(key) for key in keys}
    try:
        util = types.ModuleType('util')
        util.__path__ = [str(root / 'util')]
        sys.modules['util'] = util
        sys.modules['util.model_util'] = load_file('_paired_jit_util', root / 'util/model_util.py')
        model = load_file('_paired_jit_model', root / 'model_jit.py')
        sys.modules['model_jit'] = model
        denoiser = load_file('_paired_jit_denoiser', root / 'denoiser.py')
        return model, denoiser
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


@lru_cache(None)
def repa_module(name: str):
    root = ROOT / 'external/REPA-official'
    return load_file('_paired_repa_' + name.replace('/', '_'), root / f'{name}.py')
