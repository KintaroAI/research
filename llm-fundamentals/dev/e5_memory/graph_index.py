"""F631 single-threaded append-only label interface to the native HNSW index."""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path
import struct

import numpy as np

from .audit import load, require
from .model import digest

WIDTH, LIMIT = 768, 131072


class _Result(ct.Structure):
    _fields_ = [("calls", ct.c_uint64), ("ns", ct.c_uint64), ("count", ct.c_uint64),
                ("labels", ct.c_size_t*4), ("distances", ct.c_float*4)]

    def unpack(self, n):
        ids, distances = self.labels[:self.count], self.distances[:self.count]
        require(len(set(ids)) == len(ids) == min(n, 4) and all(i < n for i in ids)
                and all(map(math.isfinite, distances)), "invalid native results")
        return ids, distances, self.calls, self.ns


def _check(error):
    if error:
        raise ValueError(error.decode("utf-8", errors="replace"))


@lru_cache(maxsize=4)
def _library(out):
    lib = out/"graph.so"
    require(load(out/"build.json")["sha256"] == digest(lib), "graph library changed")
    # Keep the GIL. A single serial stream owns the handle during each call.
    dll = ct.PyDLL(str(lib))
    ptr, size, path = ct.c_void_p, ct.c_size_t, ct.c_char_p
    result = ct.POINTER(_Result)

    def bind(function, returns, *args):
        function.argtypes = args
        function.restype = returns

    bind(dll.graph_open, path, ct.POINTER(ptr), size, size, path)
    bind(dll.graph_add, path, ptr, size, ptr, result)
    bind(dll.graph_search, path, ptr, ptr, size, result)
    bind(dll.graph_scan, path, ptr, size, ptr, result)
    bind(dll.graph_save, path, ptr, path)
    bind(dll.graph_level, ct.c_int, ptr)
    bind(dll.graph_bytes, size, ptr)
    bind(dll.graph_close, None, ptr)
    return dll


def _integer(x, low, high):
    require(isinstance(x, (int, np.integer)) and not isinstance(x, bool)
            and low <= int(x) <= high, "index integer out of range")
    return int(x)


def _row(x):
    require(isinstance(x, np.ndarray) and x.shape == (WIDTH,) and x.dtype == np.float32
            and x.flags.c_contiguous and x.flags.aligned and np.isfinite(x).all(),
            "expected contiguous finite float32[768]")
    return x.ctypes.data


def _snapshot_count(path, capacity):
    # Only local hnswlib 0.8.0 snapshots from this study are supported.
    # Bound allocations before calling the native loader.
    header = struct.Struct("<6QiI3QdQ")
    with path.open("rb") as fd:
        raw = fd.read(header.size)
    require(len(raw) == header.size, "truncated graph header")
    offset, cap, n, stride, label, data, height, entry, m, m0, degree, mult, ef = header.unpack(raw)
    require(0 < cap <= LIMIT and n <= min(cap, capacity) and
            (offset, stride, label, data, m, m0, degree, ef) == (0,3212,3204,132,16,32,16,200)
            and math.isclose(mult, 1/math.log(16))
            and ((n == 0 and height == -1) or (n > 0 and 0 <= height <= 64 and entry < n)),
            "invalid graph header")
    extra = path.stat().st_size - header.size - n*(stride+4)
    require(0 <= extra <= n*68*max(height, 0) and extra % 68 == 0, "invalid graph size")
    return n


class Index:
    def __init__(self, out, capacity, seed=624, path=None):
        self._handle = None
        self._lib = _library(Path(out))
        self._capacity = _integer(capacity, 1, LIMIT)
        seed = _integer(seed, 0, 2**32-1)
        self._n = 0 if path is None else _snapshot_count(Path(path), self._capacity)
        handle = ct.c_void_p()
        name = None if path is None else os.fsencode(path)
        _check(self._lib.graph_open(ct.byref(handle), self._capacity, seed, name))
        self._handle = handle

    @property
    def _live(self):
        require(self._handle is not None, "closed graph")
        return self._handle

    def add(self, i, row):
        i = _integer(i, self._n, self._n)
        require(i < self._capacity, "graph full")
        result = _Result()
        _check(self._lib.graph_add(self._live, i, _row(row), ct.byref(result)))
        self._n += 1
        return result.calls, result.ns

    def search(self, row, ef):
        ef = _integer(ef, 4, LIMIT)
        result = _Result()
        _check(self._lib.graph_search(self._live, _row(row), ef, ct.byref(result)))
        return result.unpack(self._n)

    @property
    def level(self):
        return self._lib.graph_level(self._live)

    @property
    def size_bytes(self):
        return self._lib.graph_bytes(self._live)

    def save(self, path):
        handle = self._live
        path = Path(path)
        path.touch(exist_ok=False)
        _check(self._lib.graph_save(handle, os.fsencode(path)))
        require(path.stat().st_size == self.size_bytes, "incomplete graph snapshot")

    def close(self):
        if self._handle is not None:
            self._lib.graph_close(self._handle)
            self._handle = None

    def __del__(self):
        self.close()


def scan(out, x, row):
    """Full native reference. Finiteness of each stored dot is checked inside the scan."""
    require(isinstance(x, np.ndarray) and x.ndim == 2 and x.shape[1] == WIDTH and
            x.dtype == np.float32 and x.flags.c_contiguous and x.flags.aligned and
            len(x) <= LIMIT, "invalid scan matrix")
    result = _Result()
    _check(_library(Path(out)).graph_scan(x.ctypes.data, len(x), _row(row), ct.byref(result)))
    require(result.calls == len(x), "incomplete scan")
    return result.unpack(len(x))
