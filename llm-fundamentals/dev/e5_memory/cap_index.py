"""Serial append-only graph, bounded traversal and F631 trace controls."""
import ctypes as ct
from functools import lru_cache
import math
import os
from pathlib import Path

import numpy as np

from .audit import load, require
from .graph_index import LIMIT, WIDTH, _check, _integer, _row, _snapshot_count
from .model import digest

FIELDS = tuple(("reads ns budget bound level upper base repair upper_stops base_stops "
                "repair_stops expansions edge_reads edge_writes queue_checks queue_writes "
                "visit_reads visit_writes visit_resets cache_reads offers accepted evicted "
                "chain_edges entry_updates bytes_written").split())
INFO = ("n capacity seed level entry edges chain_edges size_bytes allocated_bytes "
        "scratch_bytes setup_ns").split()
AUDIT = "n reachable edges checked max_base_degree max_upper_degree chain_edges level ns".split()


def budget(n):
    n = _integer(n, 0, LIMIT)
    return 352 + 94*max(0, n.bit_length()-11) if n else 0


def height(n):
    return max(0, _integer(n, 0, LIMIT).bit_length()-1)//4


def write_bound(n):
    b = budget(n)
    return b + 64*(height(n)+1) if b else 0


class _Trace(ct.Structure):
    _fields_ = [("level",ct.c_int32), ("left",ct.c_int32), ("right",ct.c_int32),
                ("distance",ct.c_float)]


class _Result(ct.Structure):
    _fields_ = [("counts",ct.c_int64*len(FIELDS)), ("size",ct.c_int64),
                ("ids",ct.c_uint32*4), ("distances",ct.c_float*4)]

    def unpack(self, n, stats):
        ids, distances = self.ids[:self.size], self.distances[:self.size]
        require(0 <= self.size <= min(n,4) and len(set(ids)) == self.size and
                all(i < n for i in ids) and all(map(math.isfinite, distances)) and
                distances == sorted(distances), "invalid graph answer")
        return ids, distances, stats


@lru_cache(maxsize=4)
def _library(out):
    lib = out/"cap.so"
    require(load(out/"cap_build.json")["sha256"] == digest(lib), "bounded library changed")
    dll = ct.PyDLL(str(lib))  # Hold the GIL for each call on the serial graph.
    ptr, size, path = ct.c_void_p, ct.c_uint, ct.c_char_p
    result, trace = ct.POINTER(_Result), ct.POINTER(_Trace)

    def bind(function, returns, *args):
        function.argtypes = args
        function.restype = returns

    bind(dll.cap_open, path, ct.POINTER(ptr), size, size, path, ct.c_int)
    bind(dll.cap_run, path, ptr, ptr, ct.c_int, size, result, trace)
    bind(dll.cap_probe, path, ptr, ptr, size, result, result, trace)
    bind(dll.cap_save, path, ptr, path)
    bind(dll.cap_info, path, ptr, ct.POINTER(ct.c_int64))
    bind(dll.cap_audit, path, ptr, ptr, ct.POINTER(ct.c_int64))
    bind(dll.cap_close, None, ptr)
    return dll


class Index:
    """One writer. Stock mode accepts trusted, hash-verified F631 snapshots only."""

    def __init__(self, out, capacity, seed=624, path=None, stock=False):
        self._handle = None
        capacity = _integer(capacity,1,LIMIT)
        seed = _integer(seed,0,2**32-1)
        require(isinstance(stock,bool) and (not stock or path is not None), "stock path required")
        self._stock, self._capacity = stock, capacity
        if stock:
            _snapshot_count(Path(path),capacity)
        self._lib = _library(Path(out))
        handle = ct.c_void_p()
        name = None if path is None else os.fsencode(path)
        _check(self._lib.cap_open(ct.byref(handle),capacity,seed,name,stock))
        self._handle = handle
        self._n = self.stats["n"]
        self.trace = ()

    @property
    def _live(self):
        require(self._handle is not None, "closed graph")
        return self._handle

    @property
    def n(self):
        return self._n

    @property
    def stats(self):
        values = (ct.c_int64*len(INFO))()
        _check(self._lib.cap_info(self._live,values))
        return dict(zip(INFO,values))

    @property
    def level(self):
        return self.stats["level"]

    @property
    def size_bytes(self):
        return self.stats["size_bytes"]

    def _events(self, events, count):
        self.trace = () if events is None else tuple(
            (e.level,e.left,e.right,e.distance) for e in events[:count])

    def _run(self, row, add, limit, trace):
        n = self._n + int(add)
        b = budget(n)
        cap = b if limit is None else _integer(limit,0,b)
        answer = _Result()
        events = (_Trace*write_bound(n))() if trace else None
        _check(self._lib.cap_run(self._live,_row(row),add,cap,ct.byref(answer),events))
        self._n = n
        stat = dict(zip(FIELDS,answer.counts))
        require(stat["budget"] == cap and stat["bound"] == cap+(64*(height(n)+1) if add else 0)
                and stat["upper"]+stat["base"] <= cap
                and stat["upper"]+stat["base"]+stat["repair"] == stat["reads"] <= stat["bound"]
                and stat["visit_writes"] == stat["visit_resets"], "operation accounting")
        self._events(events,stat["reads"])
        return stat if add else answer.unpack(n,stat)

    def add(self, i, row, *, limit=None, trace=False):
        _integer(i,self._n,self._n)
        require(not self._stock and self._n < self._capacity, "read-only or full graph")
        return self._run(row,True,limit,trace)

    def query(self, row, *, limit=None, trace=False):
        return self._run(row,False,limit,trace)

    def stock_probe(self, row, *, limit=None, trace=False):
        """Native H32 and a simulated first-B result. Only the full call is timed."""
        require(self._stock, "stock snapshot required")
        b = budget(self._n)
        cap = b if limit is None else _integer(limit,0,b)
        events = (_Trace*b)() if trace else None
        full, cut = _Result(), _Result()
        _check(self._lib.cap_probe(self._live,_row(row),cap,ct.byref(full),ct.byref(cut),events))
        calls, ns = full.counts[:2]
        clipped = int(calls > cap)
        require(cut.counts[0] == min(calls,cap), "native prefix length")
        self._events(events,cut.counts[0])
        return (full.unpack(self._n,dict(reads=calls,ns=ns)),
                cut.unpack(self._n,dict(reads=cut.counts[0],ns=0,clipped=clipped)))

    def audit(self, x):
        """Untimed against search. Check every record, link and cached score."""
        require(isinstance(x,np.ndarray) and x.dtype == np.float32 and x.shape == (self._n,WIDTH)
                and x.flags.c_contiguous and x.flags.aligned, "audit matrix")
        values = (ct.c_int64*len(AUDIT))()
        _check(self._lib.cap_audit(self._live,x.ctypes.data,values))
        return dict(zip(AUDIT,values))

    def save(self, path):
        handle = self._live
        require(not self._stock, "read-only graph")
        path = Path(path)
        path.touch(exist_ok=False)
        _check(self._lib.cap_save(handle,os.fsencode(path)))
        require(path.stat().st_size == self.size_bytes, "incomplete snapshot")

    def close(self):
        if self._handle is not None:
            self._lib.cap_close(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
