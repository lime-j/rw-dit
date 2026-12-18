"""Raw ImageNet-256 center-crop dataset and deterministic synthetic fixture."""

import numpy as np
from PIL import Image
import torch
from torchvision.datasets import ImageFolder

from latent_official.data import ResumeBatchSampler, flip_for
from latent_official.upstream import load_file

from .recipes import is_jit
from .upstream import ROOT

__all__ = ['Fixture', 'ImageNet', 'ResumeBatchSampler']


class ImageNet:
    def __init__(self, root, family, seed=0, *, expected_size=1281167):
        self.dataset = ImageFolder(root)
        self.family = family
        self.seed = seed
        if len(self.dataset) != expected_size or len(self.dataset.classes) != 1000:
            raise ValueError('Expected 1,281,167 ImageNet images with 1,000 classes.')
        if self.dataset.classes != [f'{i:04d}' for i in range(1000)]:
            raise ValueError('Unexpected ImageFolder class directory naming (expected 0000..0999).')

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        index, epoch = key
        image, label = self.dataset[index]
        crop = load_file(
            '_paired_crop', ROOT / 'paired_official/vendor/jit/util/crop.py'
        ).center_crop_arr
        image = crop(image.convert('RGB'), 256)
        if is_jit(self.family) and flip_for(self.seed, epoch, index):
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        raw = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1)
        return {'raw': raw, 'labels': label, 'ids': index}


class Fixture:
    """Deterministic synthetic 256x256 RGB fixture for local smoke testing."""

    def __init__(self, count=64):
        generator = torch.Generator().manual_seed(0)
        self.images = torch.randint(
            0, 256, (count, 3, 256, 256), generator=generator, dtype=torch.uint8
        )
        self.labels = torch.arange(count, dtype=torch.long) % 1000

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, key):
        index, _ = key
        return dict(raw=self.images[index], labels=int(self.labels[index]), ids=int(index))
