# Copyright (c) 2026 Hansheng Chen

import numpy as np
import torch
from mmcv.parallel import DataContainer as DC
from torch.utils.data import Dataset

from .builder import DATASETS


@DATASETS.register_module()
class NpyImageNetLatents(Dataset):
    """Memory-map a dense ImageNet latent array and its class labels.

    The expected training files contain ``[N, C, H, W]`` VAE latents and
    ``[N]`` integer labels.  Workers open their own read-only memmaps lazily,
    so the 20+ GB latent array is never copied into process memory.
    """

    def __init__(
            self,
            latents_path,
            labels_path,
            label2name_path='data/imagenet/imagenet1000_clsidx_to_labels.txt',
            latent_scale=0.18215,
            random_flip=True,
            negative_label=1000,
            latent_size=(4, 32, 32),
            test_label_repeat=1,
            test_label_sampling='random',
            test_mode=False,
            num_test_images=50000):
        super().__init__()
        self.latents_path = latents_path
        self.labels_path = labels_path
        self.latent_scale = float(latent_scale)
        self.random_flip = random_flip
        self.negative_label = negative_label
        self.latent_size = tuple(latent_size)
        self.test_label_repeat = test_label_repeat
        self.test_label_sampling = test_label_sampling
        self.test_mode = test_mode
        self.num_test_images = num_test_images
        self._latents = None
        self._labels = None

        self.label2name = {}
        with open(label2name_path, encoding='utf-8') as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                idx, name = line.split(':', 1)
                self.label2name[int(idx.strip())] = name.strip().strip(',').strip('"\'')

        if not self.test_mode:
            latents = np.load(self.latents_path, mmap_mode='r')
            labels = np.load(self.labels_path, mmap_mode='r')
            if latents.ndim != 4 or tuple(latents.shape[1:]) != self.latent_size:
                raise ValueError(
                    f'Expected latent shape [N, {self.latent_size}], got {latents.shape}.')
            if labels.ndim != 1 or labels.shape[0] != latents.shape[0]:
                raise ValueError(
                    f'Latent/label length mismatch: {latents.shape[0]} vs {labels.shape}.')
            if not np.issubdtype(latents.dtype, np.floating):
                raise TypeError(f'Expected floating latents, got {latents.dtype}.')
            if not np.issubdtype(labels.dtype, np.integer):
                raise TypeError(f'Expected integer labels, got {labels.dtype}.')
            self._train_length = int(latents.shape[0])
            del latents, labels

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_latents'] = None
        state['_labels'] = None
        return state

    def _ensure_memmaps(self):
        if self._latents is None:
            self._latents = np.load(self.latents_path, mmap_mode='r')
        if self._labels is None:
            self._labels = np.load(self.labels_path, mmap_mode='r')

    def __len__(self):
        return self.num_test_images if self.test_mode else self._train_length

    def __getitem__(self, idx):
        data = dict(ids=DC(idx, cpu_only=True))
        if self.test_mode:
            label_sample_idx = idx // self.test_label_repeat
            if self.test_label_sampling == 'equal':
                label = torch.tensor(label_sample_idx % 1000, dtype=torch.long)
            elif self.test_label_sampling == 'random':
                label_generator = torch.Generator().manual_seed(label_sample_idx)
                label = torch.randint(0, 1000, (), generator=label_generator).long()
            else:
                raise ValueError(
                    f'Unsupported test_label_sampling: {self.test_label_sampling}')
            noise_generator = torch.Generator().manual_seed(idx + 1000)
            data['noise'] = torch.randn(self.latent_size, generator=noise_generator)
        else:
            self._ensure_memmaps()
            # Copy one small sample out of the read-only memmap before turning
            # it into a writable tensor used by the training pipeline.
            latent = torch.from_numpy(np.array(
                self._latents[idx], dtype=np.float32, copy=True))
            if self.random_flip and torch.rand(()) < 0.5:
                latent = latent.flip(-1)
            data['latents'] = latent.mul_(self.latent_scale)
            label = torch.tensor(int(self._labels[idx]), dtype=torch.long)

        data.update(
            labels=label,
            name=DC(self.label2name[label.item()], cpu_only=True),
        )
        if self.negative_label is not None:
            if not isinstance(self.negative_label, int):
                raise ValueError(f'Unsupported negative label: {self.negative_label}')
            data['negative_labels'] = torch.tensor(self.negative_label, dtype=torch.long)
        return data
