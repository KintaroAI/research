"""F649. Query a frozen CAPG index, check its original prefix and match call counts."""
import ctypes as ct

import numpy as np

from .audit import require
from .cap_index import FIELDS, _Result, _Trace, budget
from .graph_index import _check, _integer, _row

EVENT_FIELDS = ("parent","original_admit","pending_admit","step","before","attempts","size","rank")
EXTRA_FIELDS = ("prefix_reads","prefix_expansions","base_expansions","old_checks","old_writes",
                "pending_checks","pending_writes","result_checks","result_writes")


def query(tree, q, shift=False, limit=None):
    """Return F639's answer tuple, trace, per-call expansion events and extra counters."""
    require(type(shift) is bool and tree.n > 0 and not tree._stock, "bounded snapshot required")
    b = budget(tree.n)
    cap = b if limit is None else _integer(limit,0,b)
    native = tree._lib.cap_pending
    native.argtypes = (ct.c_void_p,ct.c_void_p,ct.c_uint,ct.c_int,ct.POINTER(_Result),
                       ct.POINTER(_Trace),ct.c_void_p,ct.POINTER(ct.c_int64))
    native.restype = ct.c_char_p
    out = _Result()
    trace = (_Trace*max(cap,1))()
    events = np.empty((max(cap,1),len(EVENT_FIELDS)),dtype=np.int32)
    extra = (ct.c_int64*len(EXTRA_FIELDS))()
    _check(native(tree._live,_row(q),cap,shift,ct.byref(out),trace,events.ctypes.data,extra))
    work = dict(zip(FIELDS,out.counts,strict=True))
    details = dict(zip(EXTRA_FIELDS,extra,strict=True))
    n = work["reads"]
    require(work["budget"] == work["bound"] == cap and
            n == work["base"]+work["upper"] <= cap and
            work["upper"] <= details["prefix_reads"] <= n and
            work["base"] == work["visit_writes"] == work["visit_resets"], "similarity work")
    for k in ("checks","writes"):
        require(work["queue_"+k] == sum(details[a+"_"+k] for a in ("old","pending","result")),
                ("queue work",k))
    tree._events(trace,n)
    return out.unpack(tree.n,work), tree.trace, events[:n], details


def top4(trace, reads=None):
    """Reconstruct the answer after charging reads calls including descent."""
    if reads is None:
        reads = len(trace)
    _integer(reads,0,len(trace))
    base = [(d,i) for l,_,i,d in trace[:reads] if l==0]
    require(len({i for _,i in base}) == len(base), "duplicate base score")
    chosen = sorted(base)[:4]
    return [i for _,i in chosen], [d for d,_ in chosen]


def prefix(result):
    return result[1][:result[3]["prefix_reads"]]


def check_prefix(result, original, original_trace):
    answer, trace, events, x = result
    ref = original[2]
    require(prefix(result) == tuple(original_trace) and x["prefix_reads"] == ref["reads"]
            and top4(prefix(result)) == original[:2] and top4(trace) == answer[:2],
            "original trace or answer changed")
    require((ref["upper"],ref["upper_stops"]) ==
            (answer[2]["upper"],answer[2]["upper_stops"]) and
            ref["queue_checks"] == x["old_checks"] and ref["queue_writes"] == x["old_writes"] and
            ref["expansions"] == answer[2]["expansions"]-x["base_expansions"]+x["prefix_expansions"],
            "prefix accounting")
    starts = events[:,EVENT_FIELDS.index("step")]
    used = (starts>=0)&(starts<x["prefix_expansions"])
    require(used.sum() == x["prefix_expansions"] and
            (events[used,EVENT_FIELDS.index("rank")]==0).all() and
            (ref["reads"]<ref["budget"] or ref["reads"]==len(trace)), "prefix expansion order")


def matched(pending, shift):
    """Matched work is an offline paired comparison. Never use this cutoff in either query."""
    begin = pending[3]["prefix_reads"]
    require(begin == shift[3]["prefix_reads"] and prefix(pending) == prefix(shift)
            and pending[0][2]["budget"] == shift[0][2]["budget"], "unmatched starting decisions")
    reads = min(len(pending[1]),len(shift[1]))
    return dict(reads=reads, additional=reads-begin, Pending=top4(pending[1],reads)[0],
                Shift=top4(shift[1],reads)[0])
