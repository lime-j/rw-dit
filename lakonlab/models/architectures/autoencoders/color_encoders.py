import torch
import torch.nn as nn

try:
    from ...builder import MODULES
except ImportError:
    class _IdentityRegistry:
        @staticmethod
        def register_module():
            return lambda cls: cls

    MODULES = _IdentityRegistry()


@MODULES.register_module()
class OklabColorEncoder(nn.Module):
    def __init__(
        self,
        use_affine_norm=True,
        mean=(0.5, 0.0, 0.0),
        std=0.21,
    ):
        super().__init__()
        self.use_affine_norm = use_affine_norm
        self.register_buffer(
            'lrgb_to_lms',
            torch.tensor(
                [
                    [0.4122214708, 0.5363325363, 0.0514459929],
                    [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005],
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer(
            'lms_to_oklab',
            torch.tensor(
                [
                    [0.2104542553, 0.7936177850, -0.0040720468],
                    [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660],
                ],
                dtype=torch.float32,
            ),
        )
        self.register_buffer('oklab_to_lms', torch.linalg.inv(self.lms_to_oklab))
        self.register_buffer('lms_to_lrgb', torch.linalg.inv(self.lrgb_to_lms))
        if self.use_affine_norm:
            self.register_buffer('affine_mean', torch.tensor(mean, dtype=torch.float32))
            self.register_buffer('affine_std', torch.tensor(std, dtype=torch.float32))

    @property
    def dtype(self):
        return self.lrgb_to_lms.dtype

    @staticmethod
    def srgb_to_lrgb(srgb):
        a = 0.055
        return torch.where(
            srgb <= 0.04045,
            srgb / 12.92,
            ((srgb.clamp(min=0.04045) + a) / (1 + a)) ** 2.4,
        )

    @staticmethod
    def lrgb_to_srgb(lrgb):
        lrgb = lrgb.clamp(min=0)
        a = 0.055
        return torch.where(
            lrgb <= 0.0031308,
            lrgb * 12.92,
            (1 + a) * (lrgb.clamp(min=0.0031308) ** (1 / 2.4)) - a,
        )

    def lrgb_to_oklab(self, lrgb):
        lms = torch.einsum('ij,bj...->bi...', self.lrgb_to_lms, lrgb).clamp(min=0)
        return torch.einsum('ij,bj...->bi...', self.lms_to_oklab, lms.pow(1 / 3))

    def oklab_to_lrgb(self, oklab):
        lms = torch.einsum('ij,bj...->bi...', self.oklab_to_lms, oklab).pow(3)
        return torch.einsum('ij,bj...->bi...', self.lms_to_lrgb, lms).clamp(0, 1)

    def encode(self, img):
        rgb = img / 2 + 0.5
        oklab = self.lrgb_to_oklab(self.srgb_to_lrgb(rgb))
        if self.use_affine_norm:
            n_dim = img.dim() - 2
            mean = self.affine_mean.reshape(-1, *([1] * n_dim))
            std = self.affine_std.reshape(-1, *([1] * n_dim))
            oklab = (oklab - mean) / std
        return oklab

    def decode(self, oklab):
        if self.use_affine_norm:
            n_dim = oklab.dim() - 2
            mean = self.affine_mean.reshape(-1, *([1] * n_dim))
            std = self.affine_std.reshape(-1, *([1] * n_dim))
            oklab = oklab * std + mean
        rgb = self.lrgb_to_srgb(self.oklab_to_lrgb(oklab))
        return rgb * 2 - 1


@MODULES.register_module()
class RGBColorEncoder(nn.Module):
    def __init__(
        self,
        use_affine_norm=False,
        mean=(0.0, 0.0, 0.0),
        std=1.0,
    ):
        super().__init__()
        self.use_affine_norm = use_affine_norm
        if self.use_affine_norm:
            self.register_buffer('affine_mean', torch.tensor(mean, dtype=torch.float32))
            self.register_buffer('affine_std', torch.tensor(std, dtype=torch.float32))

    @property
    def dtype(self):
        return self.affine_mean.dtype if self.use_affine_norm else torch.float32

    def encode(self, img):
        if self.use_affine_norm:
            n_dim = img.dim() - 2
            mean = self.affine_mean.reshape(-1, *([1] * n_dim))
            std = self.affine_std.reshape(-1, *([1] * n_dim))
            img = (img - mean) / std
        return img

    def decode(self, img):
        if self.use_affine_norm:
            n_dim = img.dim() - 2
            mean = self.affine_mean.reshape(-1, *([1] * n_dim))
            std = self.affine_std.reshape(-1, *([1] * n_dim))
            img = img * std + mean
        return img.clamp(min=-1, max=1)
