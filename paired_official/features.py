"""Official REPA DINOv2-B teacher preprocessing and FP32 online ft-MSE VAE."""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.nn import functional as F


class Features(nn.Module):
    def __init__(self, root, microbatch=4):
        super().__init__()
        root = Path(root)
        self.microbatch = microbatch
        from diffusers import AutoencoderKL

        self.vae = (
            AutoencoderKL.from_pretrained(root / 'vae', local_files_only=True)
            .float()
            .eval()
            .requires_grad_(False)
        )
        self.teacher = torch.hub.load(
            str(root / 'dinov2'), 'dinov2_vitb14', source='local', pretrained=False
        )
        state = torch.load(
            root / 'dinov2_vitb14_pretrain.pth', map_location='cpu', weights_only=True
        )
        self.teacher.load_state_dict(state, strict=True)
        del self.teacher.head
        self.teacher.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
            self.teacher.pos_embed.data, [16, 16]
        )
        self.teacher.head = nn.Identity()
        self.teacher.eval().requires_grad_(False)

        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def train(self, mode=True):
        del mode
        super().train(False)
        return self

    @torch.no_grad()
    def encode(self, raw, *, epsilon=None):
        means, stds = [], []
        with torch.autocast(raw.device.type, enabled=False):
            for x in raw.split(self.microbatch):
                posterior = self.vae.encode(x.float().div(127.5).sub(1.0)).latent_dist
                means.append(posterior.mean)
                stds.append(posterior.std)
            mean, std = torch.cat(means), torch.cat(stds)
            eps = torch.randn_like(mean) if epsilon is None else epsilon.to(mean)
            latent = (mean + std * eps) * 0.18215

        teacher_input = F.interpolate(
            (raw.float() / 255.0 - self.mean) / self.std, 224, mode='bicubic'
        )
        with torch.autocast(raw.device.type, dtype=torch.float16, enabled=raw.is_cuda):
            target = self.teacher.forward_features(teacher_input)['x_norm_patchtokens']
        return latent, target

    @torch.no_grad()
    def decode(self, latent):
        with torch.autocast(latent.device.type, enabled=False):
            return torch.cat(
                [self.vae.decode(x.float() / 0.18215).sample for x in latent.split(self.microbatch)]
            )
