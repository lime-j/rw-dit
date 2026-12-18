"""Official ADM RGB preprocessing and worker-independent resumable sampling."""
import hashlib
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision.datasets import ImageFolder
from .upstream import vae_module


class OnlineImageNet(Dataset):
    def __init__(self, root, seed=0, *, expected_size=1281167, expected_classes=1000):
        self.dataset = ImageFolder(root)
        if len(self.dataset.classes) != expected_classes or len(self.dataset) != expected_size:
            raise ValueError("Production training requires all 1000 classes / 1,281,167 train images")
        self.seed = seed

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        index, epoch = key
        image, label = self.dataset[index]
        # Resolve inside the worker: dynamically loaded upstream functions are
        # not importable by pickle in a freshly spawned DataLoader process.
        image = vae_module().center_crop_arr(image.convert("RGB"), 256)
        flip = flip_for(self.seed, epoch, index)
        if flip:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        # torchvision ToTensor followed by Normalize(.5,.5), including its
        # operation order, instead of the pixel trainer's different transforms.
        array = np.array(image, dtype=np.uint8, copy=True)
        value = torch.from_numpy(array).permute(2, 0, 1).float().div_(255).sub_(.5).div_(.5)
        return dict(images=value, labels=label, ids=index, flips=flip)


def flip_for(seed, epoch, image_id):
    return bool(hashlib.sha256(f"flip:{seed}:{epoch}:{image_id}".encode()).digest()[0] & 1)


class RGBFixture(Dataset):
    """Validation RGB fixtures exclusively for bounded smoke tests."""
    def __init__(self, path):
        self.data = torch.load(path, map_location="cpu", weights_only=False)["calibration"]

    def __len__(self):
        return len(self.data["labels"])

    def __getitem__(self, key):
        index, epoch = key
        flip = flip_for(0, epoch, int(self.data["ids"][index]))
        x = self.data["images"][index].float().div(255).sub(.5).div(.5)
        return dict(images=x.flip(-1) if flip else x, labels=self.data["labels"][index],
                    ids=self.data["ids"][index], flips=flip)


class ResumeBatchSampler(Sampler):
    """DistributedSampler-compatible shuffle/pad/drop-last, with committed cursor.

    The iterator never advances checkpoint state: dataloader prefetch is not
    consumed training data. The trainer commits only after receiving a batch.
    """
    def __init__(self, size, batch_size, rank=0, world=1, seed=0, epoch=0, cursor=0):
        self.size, self.batch_size, self.rank, self.world, self.seed = size, batch_size, rank, world, seed
        self.epoch, self.cursor = epoch, cursor
        if self.batch_count == 0 or not 0 <= cursor < self.batch_count:
            raise ValueError("Invalid dataset size or resume cursor")

    @property
    def batch_count(self):
        return math.ceil(self.size / self.world) // self.batch_size

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.size, generator=generator).tolist()
        total = math.ceil(self.size / self.world) * self.world
        indices += (indices * math.ceil((total - len(indices)) / len(indices)))[:total - len(indices)]
        indices = indices[self.rank:total:self.world]
        epoch, start = self.epoch, self.cursor
        for at in range(start, self.batch_count):
            yield [(idx, epoch) for idx in indices[at * self.batch_size:(at + 1) * self.batch_size]]

    def __len__(self):
        return self.batch_count - self.cursor

    def commit(self):
        self.cursor += 1
        if self.cursor == self.batch_count:
            self.epoch += 1
            self.cursor = 0

    def state_dict(self):
        return dict(epoch=self.epoch, cursor=self.cursor)
