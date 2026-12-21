"""Bounded, process-local tar handles for randomized image access."""

import atexit
from collections import OrderedDict
import os
import tarfile


class TarReaderCache:
    def __init__(self, capacity=64):
        if capacity < 1:
            raise ValueError("tar cache capacity must be positive")
        self.capacity = capacity
        self.pid = os.getpid()
        self.handles = OrderedDict()

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def __call__(self, path):
        # Forked dataloader workers must not share a seekable open-file description.
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        handle = self.handles.pop(path, None)
        if handle is None:
            handle = tarfile.open(path, "r")
        self.handles[path] = handle
        while len(self.handles) > self.capacity:
            _, evicted = self.handles.popitem(last=False)
            evicted.close()
        return handle


def install(capacity=64):
    from mindspeed_mm.data.data_utils.func_utils import mm_plugin

    cache = TarReaderCache(capacity)
    mm_plugin._open_tar_archive = cache
    atexit.register(cache.close)
    return cache
