"""F639/F640. Independent CPU conservation checks for the serial graph work log."""
import math
import numpy as np

from .audit import require

# Duplicate the on-disk schema explicitly. No graph binding or production budget code.
FIELDS = tuple(("reads ns budget bound level upper base repair upper_stops base_stops "
                "repair_stops expansions edge_reads edge_writes queue_checks queue_writes "
                "visit_reads visit_writes visit_resets cache_reads offers accepted evicted "
                "chain_edges entry_updates bytes_written").split())
LIMIT = 131072


def draws(n):
    """libstdc++ default_random_engine and canonical doubles used for random levels."""
    state = 624
    width = 2147483646.
    for _ in range(n):
        state = 16807*state % 2147483647
        first = state-1
        state = 16807*state % 2147483647
        uniform = (first+(state-1)*width)/(width*width)
        yield int(-math.log(uniform)*(1/math.log(16)))


def caps(sizes):
    bits = np.searchsorted(1 << np.arange(18), sizes, side="right")-1
    return 352+94*np.maximum(0,bits-10), bits//4


def check(valid, name):
    if not np.all(valid):
        raise ValueError((name, "first bad operation", int(np.flatnonzero(~valid)[0])))


def verify(t, sizes, levels, top, write, stock=False):
    """top is the maximum existing height before a write or during a read."""
    def col(k):
        return t[:,FIELDS.index(k)]
    b, h = caps(sizes)
    prior = sizes-int(write)
    full = b+64*(h+1) if write else b
    require(np.all(t>=0) and np.all(t[:,1]>0) and np.all(t[:,2:]<2**31)
            and np.all(t[:,0]<2**31), "invalid counters")
    check((col("level")==levels) & (col("bound")==full) & (col("budget")==b), "schedule")
    up, base, repair = map(col,("upper","base","repair"))
    search = up+base
    check((col("reads")==search+repair) & (search<=b) & (col("reads")<=full)
          & (base<=prior) & (base>=np.minimum(prior,4 if stock else 32)), "distance counts")
    # Seed 624 leaves room for all upper entries and a full base beam.
    check(b>=64*top+32, "upper reservation")
    active = (prior>0).astype(np.int64)
    joined = np.minimum(levels,top) if write else np.zeros_like(top)
    greedy = top-joined
    lists = active+joined
    visits = col("visit_writes")
    scans, expansions = col("edge_reads"), col("expansions")
    # At an explored level, an entry and every scanned ID test the visited flag.
    # At greedy levels every scanned ID costs one call, except a blocked final ID.
    greedy_calls = search-visits
    greedy_stops = scans-(col("visit_reads")-lists)-(greedy_calls-greedy)
    joined_stops = col("upper_stops")-greedy_stops
    check((greedy_stops>=0) & (greedy_stops<=greedy)
          & (greedy_calls>=greedy+63*greedy_stops) & (greedy_calls<=64*greedy)
          & (joined_stops>=0) & (joined_stops<=joined)
          & (visits-base>=joined+63*joined_stops) & (visits-base<=64*joined), "upper calls")
    stop = col("base_stops")
    check((stop<=1) & ((stop==0) | ((search==b) & (base<prior)))
          & (visits==col("visit_resets")) & (col("visit_reads")>=visits+joined_stops+stop)
          & (col("visit_reads")<=scans+lists), "visited accounting")
    check((expansions>=top+active) & (expansions<=search)
          & (scans<=32*expansions-16*top)
          & (col("queue_checks")>=visits) & (col("queue_checks")<=64*visits+32*lists)
          & (col("queue_writes")>=np.minimum(base,32)+joined+lists)
          & (col("queue_writes")<=33*visits), "adjacency and frontier work")
    if not write:
        for k in ("repair","repair_stops","cache_reads","offers","accepted","evicted",
                  "chain_edges","entry_updates","edge_writes","bytes_written"):
            check(col(k)==0,"query "+k)
        return

    offers, accepted, evicted = map(col,("offers","accepted","evicted"))
    check((repair<=64*lists) & (64*col("repair_stops")<=repair)
          & ((repair==0) | (visits>=16))
          & (offers<=16*lists) & (offers<=visits) & (offers>=joined+(prior>1))
          & (evicted<=accepted) & (accepted<=offers)
          & (col("edge_writes")==offers+accepted), "diversity and links")
    # Exactly the rejected and replacing offers inspected a full reverse list.
    saturated = offers-accepted+evicted
    extra = col("cache_reads")-16*saturated
    bottom = extra//14
    upper = saturated-bottom
    check((extra%14==0) & (bottom>=0) & (bottom<=16) & (upper>=0) & (upper<=16*joined)
          & ((prior>=32) | (bottom==0)), "reciprocal cache reads")
    added = col("edge_writes")-evicted
    raised = (levels>top) | (prior==0)
    check((col("chain_edges")==2*active) & (col("entry_updates")==raised)
          & (np.cumsum(added)<=30*sizes+16*np.cumsum(levels))
          & (col("bytes_written")==3864+8*raised+8*col("edge_writes")+12*added),
          "published links and bytes")


def summary(a):
    reads = a[:,0]
    result = dict(count=len(a), reads=int(reads.sum()), max=int(reads.max()),
                  p95=float(np.percentile(reads,95)), seconds=sum(map(int,a[:,1]))/1.e9)
    if a.shape[1]==len(FIELDS):
        totals = {k:int(v.sum()) for k,v in zip(FIELDS,a.T)}
        totals["ns"] = sum(map(int,a[:,1]))
        result.update(totals=totals, maxima=dict(zip(FIELDS,a.max(0).tolist())),
                      bound=totals["bound"], max_bound=int(a[:,3].max()))
    return result


def check_cost(stats, rows, n):
    """Audit an arrival stream and either all prefix queries or only the endpoint."""
    require(type(n) is int and 1<=n<=LIMIT and isinstance(stats,np.ndarray)
            and stats.dtype==np.int64 and stats.shape==(n,len(FIELDS)) and len(rows)>0,
            "operation schema")
    sizes = np.arange(1,n+1)
    raw = np.fromiter(draws(n),dtype=np.int64,count=n)
    level = np.minimum(raw,caps(sizes)[1])
    peak = np.maximum.accumulate(level)
    verify(stats,sizes,level,np.r_[0,peak[:-1]],True)
    prior, index = 0, 0
    for r in rows:
        m = r["n"]
        require(type(m) is int and 1<=m<=n and m>=prior, "query prefix")
        if m!=prior:
            prior, index = m, 0
        require(type(r["i"]) is int and r["i"]==index, "query order")
        index += 1
    require(prior==n, "missing endpoint")
    visible = np.array([r["n"] for r in rows])
    b = caps(visible)[0]

    def table(arm, keys):
        data = [[r[arm][k] for k in keys] for r in rows]
        require(all(type(v) is int and 0<=v<2**63 for row in data for v in row), arm)
        return np.asarray(data,dtype=np.int64)

    native = table("H32",("reads","ns"))
    cut = table("Cut",("reads","ns","clipped"))
    stock = np.maximum.accumulate(raw)[visible-1]
    check((native[:,0]>=np.minimum(visible,4)) & (native[:,0]<=1+visible*(1+16*stock))
          & (native[:,1]>0) & (cut[:,0]==np.minimum(b,native[:,0]))
          & (cut[:,1]==0) & (cut[:,2]==(native[:,0]>b)), "stock trace")
    same, bound = table("Same",FIELDS), table("Bound",FIELDS)
    verify(same,visible,stock,stock,False,stock=True)
    current = peak[visible-1]
    verify(bound,visible,current,current,False)
    insert, query = summary(stats), summary(bound)
    totals = insert["totals"]
    edges = totals["edge_writes"]-totals["evicted"]
    lists = n+totals["level"]
    storage = dict(n=n,level=int(peak[-1]),semantic_edges=edges,chain_edges=2*(n-1),
                   lists=lists,vector_bytes=3072*n,cache_bytes=4*edges,
                   snapshot_bytes=32+3076*n+4*lists+8*edges,
                   allocated_at_n=5264+3849*n,scratch_at_n=5120+n)
    return dict(insert=insert, query=query, same=summary(same), native=summary(native),
                cut=dict(summary(cut),clipped=int(cut[:,2].sum())), storage=storage,
                reads=insert["reads"]+query["reads"], bound=insert["bound"]+query["bound"])
