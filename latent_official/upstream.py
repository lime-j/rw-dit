"""Load unchanged upstream sources without polluting the global `models` package."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import subprocess
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "sit": ("SiT-official", "cbde832a40b153ccc79603412409da9c9b0c568c"),
    "lightning": ("LightningDiT-official", "f315f25b6aaad600b4d8e50a8167ce06f2e957f3"),
}


def load_file(name, path, package=False):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, path, submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        del sys.modules[name]
        raise
    return module


@lru_cache(None)
def source(family):
    dirname, expected = SOURCES[family]
    path = ROOT / "external" / dirname
    if not path.is_dir():
        raise RuntimeError(f"Missing upstream source directory: {path}")
    if (path / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-c", "core.fsmonitor=false", "-C", str(path), "diff", "HEAD", "--"], text=True)
        if head != expected or dirty:
            raise RuntimeError(f"Upstream source not at clean pinned commit: {family}, {head}")
    return path


@lru_cache(None)
def model_module(family):
    path = source(family)
    if family == "sit":
        return load_file("_latent_official_sit_model", path / "models.py")
    # The official Lightning module uses absolute `models.*` imports. Scope
    # aliases to import time, then restore any pre-existing application package.
    saved = {k: v for k, v in sys.modules.items() if k == "models" or k.startswith("models.")}
    for key in saved:
        del sys.modules[key]
    package = types.ModuleType("models")
    package.__path__ = [str(path / "models")]
    sys.modules["models"] = package
    try:
        return load_file("_latent_official_lightning_model", path / "models/lightningdit.py")
    finally:
        for key in list(sys.modules):
            if key == "models" or key.startswith("models."):
                del sys.modules[key]
        sys.modules.update(saved)


@lru_cache(None)
def transport_module(family):
    return load_file(f"_latent_official_{family}_transport",
                     source(family) / "transport/__init__.py", package=True)


def vae_module():
    return load_file("_latent_official_vavae", source("lightning") / "tokenizer/autoencoder.py")


def gr_modules():
    # Load the actual research implementation, avoiding unrelated registry imports.
    base = ROOT / "lakonlab/models/architectures/lightningdit"
    return (load_file("_latent_official_gr", base / "modules.py"),
            load_file("_latent_official_geometry", base / "residual_geometry.py"))
