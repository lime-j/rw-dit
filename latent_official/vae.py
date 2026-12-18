"""FP32 frozen online VAEs with explicit posterior and normalization contracts."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from .upstream import ROOT, vae_module


def fixed_epsilon(ids, flips, shape, seed=0):
    if len(ids) != len(flips):
        raise ValueError("One flip flag is required for each image ID")
    values = []
    for image_id, flip in zip(ids, flips):
        digest = hashlib.sha256(f"{seed}:{int(image_id)}:{int(flip)}".encode()).digest()
        generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little") % (2**63))
        values.append(torch.randn(shape, generator=generator))
    return torch.stack(values)


class OnlineVAE(nn.Module):
    def __init__(self, family, *, sd_path="stabilityai/sd-vae-ft-ema",
                 va_path=None, stats_path=None, microbatch=4, posterior_seed=0):
        super().__init__()
        self.family, self.microbatch, self.posterior_seed = family, microbatch, posterior_seed
        if microbatch < 1:
            raise ValueError("VAE microbatch must be positive")
        if family == "sit":
            from diffusers import AutoencoderKL
            self.model = AutoencoderKL.from_pretrained(sd_path, local_files_only=Path(sd_path).exists())
            self.register_buffer("mean", torch.zeros(1, 4, 1, 1))
            self.register_buffer("std", torch.full((1, 4, 1, 1), 1 / .18215))
        elif family == "lightning":
            cache = ROOT / ".cache/official-latent/vavae"
            va_path = Path(va_path or cache / "vavae-imagenet256-f16d32-dinov2.pt")
            stats_path = Path(stats_path or cache / "latents_stats.pt")
            self.model = vae_module().AutoencoderKL(embed_dim=32, ch_mult=(1, 1, 2, 2, 4))
            checkpoint = torch.load(va_path, map_location="cpu", weights_only=False)
            state = checkpoint.get("state_dict", checkpoint)
            own = self.model.state_dict()
            missing = set(own) - set(state)
            if missing:
                raise RuntimeError(f"Incomplete VA-VAE checkpoint: {sorted(missing)}")
            # Ignore training-only perceptual/foundation-model weights, but
            # require every inference tensor, with strict shape validation.
            self.model.load_state_dict({k: state[k] for k in own}, strict=True)
            stats = torch.load(stats_path, map_location="cpu", weights_only=True)
            for name in ("mean", "std"):
                value = stats[name].float()
                if value.shape != (1, 32, 1, 1) or not torch.isfinite(value).all():
                    raise ValueError(f"Invalid official latent {name}")
                self.register_buffer(name, value)
            if not (self.std > 0).all():
                raise ValueError("Nonpositive latent standard deviation")
        else:
            raise ValueError(family)
        self.model.float().eval().requires_grad_(False)

    def train(self, mode=True):
        super().train(False)
        return self

    @torch.no_grad()
    def encode(self, images, ids=None, flips=None, epsilon=None):
        if images.ndim != 4 or images.shape[1:] != (3, 256, 256):
            raise ValueError("Expected normalized RGB [B,3,256,256]")
        if self.family == "lightning" and epsilon is None and (ids is None or flips is None):
            raise ValueError("Lightning online encoding requires image IDs and flip flags")
        outputs = []
        with torch.autocast(device_type=images.device.type, enabled=False):
            for start in range(0, len(images), self.microbatch):
                stop = min(start + self.microbatch, len(images))
                posterior = self.model.encode(images[start:stop].float())
                if self.family == "sit":
                    posterior = posterior.latent_dist
                if epsilon is not None:
                    eps = epsilon[start:stop].to(posterior.mean)
                elif self.family == "lightning":
                    eps = fixed_epsilon(ids[start:stop], flips[start:stop], posterior.mean.shape[1:],
                                        self.posterior_seed).to(posterior.mean)
                else:
                    eps = torch.randn_like(posterior.mean)
                latent = posterior.mean + posterior.std * eps
                outputs.append((latent - self.mean) / self.std)
        return torch.cat(outputs)

    @torch.no_grad()
    def decode(self, latents):
        outputs = []
        with torch.autocast(device_type=latents.device.type, enabled=False):
            for chunk in latents.float().split(self.microbatch):
                value = self.model.decode(chunk * self.std + self.mean)
                outputs.append(value.sample if self.family == "sit" else value)
        return torch.cat(outputs)
