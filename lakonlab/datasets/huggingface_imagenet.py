# Copyright (c) 2026 Hansheng Chen

import bisect
import copy
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import torch
from mmcv.parallel import DataContainer as DC
from PIL import Image
from torch.utils.data import Dataset

from .builder import DATASETS
from .imagenet import image_preproc


@DATASETS.register_module()
class HuggingFaceImageNet(Dataset):
    """Read the Hugging Face ILSVRC/imagenet-1k Parquet export in place.

    The dataset only caches one Parquet row group per DataLoader worker.  This
    keeps random access practical without extracting the images or building a
    second Hugging Face ``datasets`` cache.

    Args:
        data_root: Local Hugging Face repository snapshot. It may point either
            at the repository root or its ``data`` directory.
        split: One of ``train``, ``validation``, or ``test``. The public test
            split has no labels and therefore cannot be used for training.
        label2name_path: Optional legacy LakonLab label-name file. When omitted,
            class names are read from the Hugging Face Parquet metadata.
        bucket_by_row_group: Expose Parquet row groups to LakonLab's distributed
            sampler so each shuffled batch only decodes one row group.
        batch_threads: When positive, decode a row-group-aligned batch with an
            in-process thread pool.  This is useful when multiprocessing shared
            memory is unavailable; the default preserves sequential fetching.
        persistent_batch_threads: Reuse the batch thread pool instead of
            recreating it for every batch. This remains opt-in.
    """

    def __init__(
            self,
            data_root,
            split='train',
            label2name_path=None,
            random_flip=True,
            negative_label=1000,
            image_size=256,
            return_image_bytes=False,
            bucket_by_row_group=True,
            latent_size=(3, 256, 256),
            test_label_repeat=1,
            test_label_sampling='random',
            test_mode=False,
            num_test_images=50000,
            batch_threads=0,
            persistent_batch_threads=False):
        super().__init__()
        if split not in ('train', 'validation', 'test'):
            raise ValueError(f'Unsupported ImageNet split: {split}')
        if split == 'test':
            raise ValueError(
                'ILSVRC/imagenet-1k test labels are not public; use train or validation.')

        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                'HuggingFaceImageNet requires pyarrow. Install the repository requirements '
                '(the datasets dependency includes pyarrow).') from exc

        self.data_root = os.path.abspath(os.path.expanduser(data_root))
        self.split = split
        self.random_flip = random_flip
        self.negative_label = negative_label
        self.image_size = image_size
        self.return_image_bytes = return_image_bytes
        self.bucket_by_row_group = bucket_by_row_group
        self.latent_size = latent_size
        self.test_label_repeat = test_label_repeat
        self.test_label_sampling = test_label_sampling
        self.test_mode = test_mode
        self.num_test_images = num_test_images
        if not isinstance(batch_threads, int) or batch_threads < 0:
            raise ValueError('batch_threads must be a non-negative integer')
        if not isinstance(persistent_batch_threads, bool):
            raise ValueError('persistent_batch_threads must be a boolean')
        self.batch_threads = batch_threads
        self.persistent_batch_threads = persistent_batch_threads
        self._batch_executor = None

        data_dir = self.data_root
        if os.path.isdir(os.path.join(data_dir, 'data')):
            data_dir = os.path.join(data_dir, 'data')
        self.shard_paths = sorted(glob.glob(os.path.join(data_dir, f'{split}-*.parquet')))
        if not self.shard_paths:
            raise FileNotFoundError(
                f'No {split}-*.parquet shards found under {data_dir}. '
                'Pass the local ILSVRC/imagenet-1k repository root or its data directory.')

        self._row_group_ends = []
        if bucket_by_row_group and not test_mode:
            self.bucket_ids = []
        shard_sizes = []
        first_schema_metadata = None
        bucket_id = 0
        for shard_path in self.shard_paths:
            parquet_file = pq.ParquetFile(shard_path)
            if first_schema_metadata is None:
                first_schema_metadata = parquet_file.schema_arrow.metadata
            row_group_ends = []
            rows = 0
            for row_group_idx in range(parquet_file.metadata.num_row_groups):
                row_group_rows = parquet_file.metadata.row_group(row_group_idx).num_rows
                rows += row_group_rows
                row_group_ends.append(rows)
                if bucket_by_row_group and not test_mode:
                    self.bucket_ids.extend([bucket_id] * row_group_rows)
                    bucket_id += 1
            self._row_group_ends.append(row_group_ends)
            shard_sizes.append(rows)

        self._shard_ends = []
        total_rows = 0
        for shard_size in shard_sizes:
            total_rows += shard_size
            self._shard_ends.append(total_rows)

        self.label2name = self._load_label_names(
            label2name_path, first_schema_metadata)
        self._cached_key = None
        self._cached_table = None

    @staticmethod
    def _load_label_names(label2name_path, schema_metadata):
        if label2name_path is not None:
            label2name = {}
            with open(label2name_path, encoding='utf-8') as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    idx, name = line.split(':', 1)
                    label2name[int(idx.strip())] = name.strip().strip(',').strip('"\'')
            return label2name

        if not schema_metadata or b'huggingface' not in schema_metadata:
            raise ValueError(
                'Parquet shards do not contain Hugging Face class-label metadata; '
                'provide label2name_path explicitly.')
        metadata = json.loads(schema_metadata[b'huggingface'])
        label_feature = metadata['info']['features']['label']
        names = label_feature.get('names')
        if names is None:
            names = label_feature.get('names_file')
        if not isinstance(names, list) or len(names) != 1000:
            raise ValueError('Expected 1000 ImageNet class names in Parquet metadata.')
        return dict(enumerate(names))

    def __len__(self):
        return self.num_test_images if self.test_mode else self._shard_ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state['_cached_key'] = None
        state['_cached_table'] = None
        state['_batch_executor'] = None
        return state

    def __del__(self):
        self.close()

    def close(self):
        executor = getattr(self, '_batch_executor', None)
        if executor is not None:
            self._batch_executor = None
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except (AttributeError, RuntimeError):
                # Python may already be tearing down concurrent.futures.
                pass

    def clone_for_thread_worker(self):
        """Return a shallow clone with independent mutable batch caches."""
        clone = copy.copy(self)
        clone._cached_key = None
        clone._cached_table = None
        clone._batch_executor = None
        return clone

    def _read_row(self, idx):
        import pyarrow.parquet as pq

        if idx < 0:
            idx += len(self)
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)

        shard_idx = bisect.bisect_right(self._shard_ends, idx)
        shard_start = 0 if shard_idx == 0 else self._shard_ends[shard_idx - 1]
        row_in_shard = idx - shard_start
        row_group_idx = bisect.bisect_right(
            self._row_group_ends[shard_idx], row_in_shard)
        row_group_start = (0 if row_group_idx == 0
                           else self._row_group_ends[shard_idx][row_group_idx - 1])

        cache_key = (shard_idx, row_group_idx)
        if self._cached_key != cache_key:
            self._cached_table = pq.ParquetFile(self.shard_paths[shard_idx]).read_row_group(
                row_group_idx, columns=['image', 'label'])
            self._cached_key = cache_key
        return self._cached_table.slice(row_in_shard - row_group_start, 1).to_pylist()[0]

    def __getitem__(self, idx):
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
            noise = torch.randn(self.latent_size, generator=noise_generator)
            data = dict(
                ids=DC(idx, cpu_only=True),
                noise=noise,
                labels=label,
                name=DC(self.label2name[label.item()], cpu_only=True),
            )
            if self.negative_label is not None:
                if not isinstance(self.negative_label, int):
                    raise ValueError(
                        f'Unsupported negative label: {self.negative_label}')
                data['negative_labels'] = torch.tensor(
                    self.negative_label, dtype=torch.long)
            return data

        row = self._read_row(idx)
        image_record = row['image']
        image_bytes = image_record['bytes']
        label = torch.tensor(row['label'], dtype=torch.long)
        rel_path = image_record.get('path') or f'{self.split}/{idx}'

        image = Image.open(BytesIO(image_bytes)).convert('RGB')
        image = torch.from_numpy(image_preproc(
            image, self.image_size, random_flip=self.random_flip
        )).float().permute(2, 0, 1) / 255.0

        data = dict(
            ids=DC(idx, cpu_only=True),
            paths=DC(rel_path, cpu_only=True),
            images=image,
            labels=label,
            name=DC(self.label2name[label.item()], cpu_only=True),
        )
        if self.return_image_bytes:
            data['image_bytes'] = DC(image_bytes, cpu_only=True)
        if self.negative_label is not None:
            if not isinstance(self.negative_label, int):
                raise ValueError(f'Unsupported negative label: {self.negative_label}')
            data['negative_labels'] = torch.tensor(self.negative_label, dtype=torch.long)
        return data

    def __getitems__(self, indices):
        """Decode one row-group-aligned batch with an optional thread pool.

        LakonLab's bucket sampler guarantees that a training batch belongs to
        one Parquet row group.  Preloading that group before starting threads
        keeps the mutable row-group cache single-writer while PIL resize and
        tensor conversion run concurrently.  The default remains the original
        sequential behavior.
        """
        indices = list(indices)
        if self.batch_threads <= 1 or self.test_mode or len(indices) <= 1:
            return [self[idx] for idx in indices]

        first_idx = indices[0]
        if first_idx < 0:
            first_idx += len(self)
        first_shard = bisect.bisect_right(self._shard_ends, first_idx)
        first_shard_start = 0 if first_shard == 0 else self._shard_ends[first_shard - 1]
        first_row_in_shard = first_idx - first_shard_start
        first_group = bisect.bisect_right(
            self._row_group_ends[first_shard], first_row_in_shard)

        # Be conservative if a caller bypasses the row-group bucket sampler.
        for idx in indices[1:]:
            normalized = idx + len(self) if idx < 0 else idx
            shard = bisect.bisect_right(self._shard_ends, normalized)
            shard_start = 0 if shard == 0 else self._shard_ends[shard - 1]
            row_in_shard = normalized - shard_start
            group = bisect.bisect_right(self._row_group_ends[shard], row_in_shard)
            if (shard, group) != (first_shard, first_group):
                return [self[item] for item in indices]

        # Load the immutable Arrow table once before worker threads access it.
        self._read_row(first_idx)
        workers = min(self.batch_threads, len(indices))
        if self.persistent_batch_threads:
            if self._batch_executor is None:
                self._batch_executor = ThreadPoolExecutor(max_workers=workers)
            return list(self._batch_executor.map(self.__getitem__, indices))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            return list(executor.map(self.__getitem__, indices))
