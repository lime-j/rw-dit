import platform
import queue
import random
import threading
import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader

from mmcv.parallel import collate
from mmcv.runner import get_dist_info
from mmcv.utils import TORCH_VERSION, Registry, build_from_cfg, digit_version

from .samplers import DistributedSampler

if platform.system() != 'Windows':
    # https://github.com/pytorch/pytorch/issues/973
    import resource
    rlimit = resource.getrlimit(resource.RLIMIT_NOFILE)
    base_soft_limit = rlimit[0]
    hard_limit = rlimit[1]
    soft_limit = min(max(4096, base_soft_limit), hard_limit)
    resource.setrlimit(resource.RLIMIT_NOFILE, (soft_limit, hard_limit))

DATASETS = Registry('dataset')


class _ThreadPrefetchIterator:
    """Prefetch a regular iterator in one in-process background thread."""

    _END = object()
    _VALUE = object()
    _ERROR = object()

    def __init__(self, iterator, prefetch_factor):
        self._iterator = iterator
        self._queue = queue.Queue(maxsize=prefetch_factor)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._produce,
            name='lakonlab-thread-prefetch',
            daemon=True)
        self._thread.start()

    def _put(self, value):
        while not self._stop.is_set():
            try:
                self._queue.put(value, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self):
        try:
            while not self._stop.is_set():
                try:
                    value = next(self._iterator)
                except StopIteration:
                    self._put((self._END, None))
                    return
                if not self._put((self._VALUE, value)):
                    return
        except BaseException as exc:
            self._put((self._ERROR, (exc, exc.__traceback__)))

    def __iter__(self):
        return self

    def __next__(self):
        kind, value = self._queue.get()
        if kind is self._VALUE:
            return value
        self.close()
        if kind is self._END:
            raise StopIteration
        exc, traceback = value
        raise exc.with_traceback(traceback)

    def close(self):
        self._stop.set()

    def __del__(self):
        self.close()


class ThreadPrefetchDataLoader:
    """Add bounded in-process prefetching without multiprocessing or shm."""

    def __init__(self, data_loader, prefetch_factor):
        if not isinstance(prefetch_factor, int) or prefetch_factor <= 0:
            raise ValueError('thread_prefetch_factor must be a positive integer')
        self._data_loader = data_loader
        self.thread_prefetch_factor = prefetch_factor

    def __iter__(self):
        return _ThreadPrefetchIterator(
            iter(self._data_loader), self.thread_prefetch_factor)

    def __len__(self):
        return len(self._data_loader)

    def __getattr__(self, name):
        return getattr(self._data_loader, name)


class _ThreadBatchIterator:
    """Prepare several complete batches concurrently in ordered threads."""

    def __init__(self, data_loader, num_workers, prefetch_factor):
        self._data_loader = data_loader
        self._batch_indices = iter(data_loader.batch_sampler)
        self._thread_local = threading.local()
        self._dataset_clones = []
        self._clone_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(
            max_workers=num_workers,
            thread_name_prefix='lakonlab-batch-worker')
        self._futures = deque()
        self._closed = False
        for _ in range(num_workers * prefetch_factor):
            if not self._submit_next():
                break

    def _get_dataset(self):
        dataset = getattr(self._thread_local, 'dataset', None)
        if dataset is None:
            dataset = self._data_loader.dataset.clone_for_thread_worker()
            self._thread_local.dataset = dataset
            with self._clone_lock:
                self._dataset_clones.append(dataset)
        return dataset

    def _fetch(self, batch_indices):
        dataset = self._get_dataset()
        if hasattr(dataset, '__getitems__'):
            samples = dataset.__getitems__(batch_indices)
        else:
            samples = [dataset[index] for index in batch_indices]
        batch = self._data_loader.collate_fn(samples)
        if self._data_loader.pin_memory:
            from torch.utils.data._utils.pin_memory import pin_memory
            device = getattr(self._data_loader, 'pin_memory_device', '') or None
            batch = pin_memory(batch, device)
        return batch

    def _submit_next(self):
        try:
            batch_indices = next(self._batch_indices)
        except StopIteration:
            return False
        self._futures.append(self._executor.submit(self._fetch, batch_indices))
        return True

    def __iter__(self):
        return self

    def __next__(self):
        if not self._futures:
            self.close()
            raise StopIteration
        future = self._futures.popleft()
        try:
            value = future.result()
        except BaseException:
            self.close()
            raise
        self._submit_next()
        return value

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._executor.shutdown(wait=True, cancel_futures=True)
        except (AttributeError, RuntimeError):
            # Interpreter shutdown may tear down concurrent.futures first.
            pass
        for dataset in self._dataset_clones:
            close = getattr(dataset, 'close', None)
            if close is not None:
                close()

    def __del__(self):
        self.close()


class ThreadBatchDataLoader:
    """Concurrent batch preparation without processes or shared memory."""

    def __init__(self, data_loader, num_workers, prefetch_factor):
        if not isinstance(num_workers, int) or num_workers <= 0:
            raise ValueError('thread_workers_per_gpu must be a positive integer')
        if not isinstance(prefetch_factor, int) or prefetch_factor <= 0:
            raise ValueError('thread_prefetch_factor must be a positive integer')
        if not hasattr(data_loader.dataset, 'clone_for_thread_worker'):
            raise TypeError(
                'thread_workers_per_gpu requires a dataset implementing '
                'clone_for_thread_worker()')
        self._data_loader = data_loader
        self.thread_workers_per_gpu = num_workers
        self.thread_prefetch_factor = prefetch_factor

    def __iter__(self):
        return _ThreadBatchIterator(
            self._data_loader,
            self.thread_workers_per_gpu,
            self.thread_prefetch_factor)

    def __len__(self):
        return len(self._data_loader)

    def __getattr__(self, name):
        return getattr(self._data_loader, name)


def unique_dataloaders(data_loaders):
    """Yield dataloader objects once while preserving order."""
    seen = set()
    for data_loader in data_loaders:
        key = id(data_loader)
        if key in seen:
            continue
        seen.add(key)
        yield data_loader


def build_dataset(cfg, default_args=None):
    """Build dataset.

    Args:
        cfg (dict): Config for the dataset.
        default_args (dict | None, optional): Default arguments.
            Defaults to None.

    Returns:
        Object: Dataset for sampling data batch.
    """
    dataset = build_from_cfg(cfg, DATASETS, default_args)

    return dataset


def build_dataloader(dataset,
                     samples_per_gpu,
                     workers_per_gpu,
                     num_gpus=1,
                     dist=True,
                     shuffle=True,
                     seed=None,
                     persistent_workers=False,
                     thread_workers_per_gpu=0,
                     thread_prefetch_factor=0,
                     sampler=None,
                     **kwargs):
    rank, world_size = get_dist_info()
    if dist:
        assert sampler is None, 'sampler is not supported in distributed mode'
        sampler = DistributedSampler(
            dataset,
            world_size,
            rank,
            shuffle=shuffle,
            samples_per_gpu=samples_per_gpu,
            seed=seed)
        shuffle = False
        batch_size = samples_per_gpu
        num_workers = workers_per_gpu
    else:
        batch_size = num_gpus * samples_per_gpu
        num_workers = num_gpus * workers_per_gpu

    init_fn = partial(
        worker_init_fn, num_workers=num_workers, rank=rank,
        seed=seed) if seed is not None else None

    if (digit_version(TORCH_VERSION) >= digit_version('1.7.0')
            and TORCH_VERSION != 'parrots'):
        kwargs['persistent_workers'] = persistent_workers
    elif persistent_workers is True:
        warnings.warn('persistent_workers is invalid because your pytorch '
                      'version is lower than 1.7.0')

    data_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        collate_fn=partial(collate, samples_per_gpu=samples_per_gpu),
        shuffle=shuffle,
        worker_init_fn=init_fn,
        **kwargs)

    if thread_workers_per_gpu:
        if num_workers != 0:
            raise ValueError(
                'thread_workers_per_gpu is only supported with '
                'workers_per_gpu=0')
        data_loader = ThreadBatchDataLoader(
            data_loader,
            thread_workers_per_gpu,
            thread_prefetch_factor or 1)
    elif thread_prefetch_factor:
        if num_workers != 0:
            raise ValueError(
                'thread_prefetch_factor is only supported with '
                'workers_per_gpu=0')
        data_loader = ThreadPrefetchDataLoader(data_loader, thread_prefetch_factor)

    return data_loader


def worker_init_fn(worker_id, num_workers, rank, seed):
    # The seed of each worker equals to
    # num_worker * rank + worker_id + user_seed
    worker_seed = num_workers * rank + worker_id + seed
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)
