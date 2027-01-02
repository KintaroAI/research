"""F652. Chronological edge ordering and semantic-first FIFO rescue on frozen CAPG."""
import ctypes as ct

import numpy as np

from . import pending
from .audit import require
from .cap_index import FIELDS, _Result, _Trace, budget
from .graph_index import _check, _integer, _row
from .pending import top4

POLICIES = ("Pending","Last","Deferred")
EVENT_FIELDS = (*pending.EVENT_FIELDS,"fifo_step")
EXTRA_FIELDS = (*pending.EXTRA_FIELDS,"semantic_attempts","semantic_reads","chain_attempts",
                "chain_reads","fifo_checks","fifo_writes","fifo_skips","fifo_peak",
                "rescues","semantic_prefix_reads")


def query(tree,q,policy,limit=None):
    """Return answer, similarity trace, one event per score, and traversal counts.

    A Deferred rescue records its originating expansion in fifo_step. Pass
    extra['semantic_prefix_reads'] to top4(trace,reads) for the no-rescue result.
    """
    require(policy in POLICIES and tree.n>0 and not tree._stock,"policy or snapshot")
    b = budget(tree.n)
    cap = b if limit is None else _integer(limit,0,b)
    native = tree._lib.cap_deferred
    native.argtypes = (ct.c_void_p,ct.c_void_p,ct.c_uint,ct.c_int,ct.POINTER(_Result),
                       ct.POINTER(_Trace),ct.c_void_p,ct.POINTER(ct.c_int64))
    native.restype = ct.c_char_p
    out = _Result()
    trace = (_Trace*max(cap,1))()
    events = np.empty((max(cap,1),len(EVENT_FIELDS)),dtype=np.int32)
    extra = (ct.c_int64*len(EXTRA_FIELDS))()
    _check(native(tree._live,_row(q),cap,POLICIES.index(policy),ct.byref(out),trace,
                  events.ctypes.data,extra))
    work = dict(zip(FIELDS,out.counts,strict=True))
    x = dict(zip(EXTRA_FIELDS,extra,strict=True))
    n = work["reads"]
    require(work["budget"]==work["bound"]==cap and n==work["base"]+work["upper"]<=cap and
            work["upper"]<=x["prefix_reads"]<=x["semantic_prefix_reads"]<=n and
            work["base"]==work["visit_writes"]==work["visit_resets"] and
            work["base"]==x["semantic_reads"]+x["chain_reads"]+int(work["base"]>0),
            "similarity ledger")
    for key in ("checks","writes"):
        require(work["queue_"+key]==sum(x[a+"_"+key] for a in ("old","pending","result","fifo")),
                ("queue ledger",key))
    require(x["fifo_skips"]+x["rescues"]==x["fifo_checks"]<=x["fifo_writes"] and
            x["fifo_peak"]<=x["fifo_writes"]<=2*x["base_expansions"] and
            (x["semantic_prefix_reads"]==n)==(x["rescues"]==0) and
            work["visit_reads"]==1+x["semantic_attempts"]+x["chain_attempts"]-
            x["fifo_writes"]+x["fifo_checks"],"FIFO ledger")
    if policy=="Deferred":
        require(x["chain_attempts"]==x["fifo_writes"] and x["chain_reads"]==x["rescues"],
                "deferred links")
    else:
        require(x["fifo_writes"]==0,"unexpected FIFO activity")
    tree._events(trace,n)
    return out.unpack(tree.n,work),tree.trace,events[:n],x


def check_pending(result,ref):
    """Check the complete F649 Pending behavior except elapsed nanoseconds."""
    answer,trace,events,extra = result
    old,original,log,counts = ref
    require(trace==original and answer[:2]==old[:2] and
            all(answer[2][k]==old[2][k] for k in FIELDS if k!="ns") and
            np.array_equal(events[:,:-1],log) and np.all(events[:,-1]==-1) and
            all(extra[k]==counts[k] for k in pending.EXTRA_FIELDS),"F649 Pending changed")
