"""F652. Offline replay of each base offer and FIFO rescue, using only scores and edges.

The upper neighbor lists are outside this interface. Check the seeded entry,
greedy descent and counters here. The caller also compares the full upper trace
with F649 and independently recomputes the AVX distances.
"""
from collections import Counter

import numpy as np

from .audit import require
from .cap_cost import FIELDS, LIMIT, draws
from .pending_verify import COLUMNS, EXTRA, UNUSED, Queue


POLICIES = ("Pending","Last","Deferred")
COUNTERS = EXTRA+("semantic_attempts","semantic_reads","chain_attempts","chain_reads",
                  "fifo_checks","fifo_writes","fifo_skips","fifo_peak","rescues",
                  "semantic_prefix_reads")


def descent(levels,ids,dist,work,entry,heights,n):
    """A strict running minimum at each upper layer determines the next entry."""
    cursor = low = high = skipped = saturated = 0
    top = work["level"]
    upper = work["upper"]
    known = {}
    for layer in range(top,0,-1):
        allowance = min(64,max(0,work["budget"]-cursor-min(n,4)))
        if not allowance:
            skipped += 1
            continue
        start = cursor
        require(cursor<upper and ids[cursor]==entry and levels[cursor]==layer,"upper entry")
        best = dist[cursor]
        moves = 0
        while cursor<upper and levels[cursor]==layer:
            i,d = ids[cursor],dist[cursor]
            require((heights is None or heights[i]>=layer) and known.setdefault(i,d)==d,
                    "upper address or score")
            if d<best:
                moves += 1
                entry,best = i,d
            cursor += 1
        size = cursor-start
        require(size<=allowance,"upper cap")
        saturated += size==allowance
        low += max(1+(moves>0 and size<allowance),(size-1+15)//16)
        high += 1+moves
    blocked = work["upper_stops"]-skipped
    require(0<=blocked<=saturated and cursor==upper and not any(levels[cursor:]) and
            (cursor==len(ids) or ids[cursor]==entry) and
            all(known.get(i,d)==d for i,d in zip(ids[upper:],dist[upper:])), "greedy descent")
    return low,high,upper-(top-skipped)+blocked


def walk(ids,dist,events,upper,limit,adjacency,policy):
    """Generate the next discovery from the graph, checking each recorded event."""
    old,active,result = Queue(32),Queue(32),Queue(4)
    seen,expanded = set(),set()
    fifo = []
    head = peak = rescues = steps = 0
    first_rescue = len(ids)
    n = len(adjacency)
    cursor = upper
    prefix = None
    stopped = cursor==limit
    attempts = [0,0]  # semantic, chronological
    reads = [0,0]

    def offer(j,parent,origin=-1):
        nonlocal cursor
        if cursor>=len(ids) or ids[cursor]!=j:
            raise ValueError(("next score",cursor,j,parent))
        item = dist[cursor],j,cursor
        previous = old.offer(item) if prefix is None else -1
        waiting = active.offer(item)
        result.offer(item)
        e = events[cursor]
        if e[0]!=parent or e[1]!=previous or e[2]!=waiting or e[8]!=origin:
            raise ValueError(("parent, queue or FIFO origin",cursor,parent,previous,waiting,origin))
        seen.add(j)
        cursor += 1

    if not stopped:
        offer(ids[cursor],-1)
    while not stopped:
        if prefix is None:
            chosen = old.original(expanded)
            if chosen is None:
                prefix = cursor,steps
                if cursor==limit:
                    break
            else:
                require(active.items and active.items[0]==chosen,"original candidate dropped")
        if not active.items:
            if cursor==limit:
                break
            while head<len(fifo):
                j,node,origin = fifo[head]
                head += 1
                if j in seen:
                    continue
                first_rescue = min(first_rescue,cursor)
                offer(j,node,origin)
                reads[1] += 1
                rescues += 1
                break
            else:
                break
        size = len(active.items)
        _,node,call = active.items.pop(0)
        active.writes += size-1
        expanded.add(node)
        before = cursor
        chain = ([node-1] if node else [])+([node+1] if node+1<n else [])
        semantic = adjacency[node].tolist()
        order = ((1,chain),(0,semantic)) if policy=="Pending" else ((0,semantic),(1,chain))
        count = 0
        for kind,neighbors in order:
            for j in neighbors:
                if j<0:
                    break
                attempts[kind] += 1
                count += 1
                if kind and policy=="Deferred":
                    # Even an already seen ID is appended. No visited test until removal.
                    fifo.append((j,node,steps))
                elif j not in seen:
                    if cursor==limit:
                        stopped = True
                        break
                    offer(j,node)
                    reads[kind] += 1
            if stopped:
                break
        peak = max(peak,len(fifo)-head)
        require(events[call][3:8]==[steps,before,count,size,0],("pop",call,steps))
        steps += 1
    prefix_reads,prefix_steps = prefix or (cursor,steps)
    require(cursor==len(ids) and len(seen)==cursor-upper and len(expanded)==steps and
            sum(v[3]!=-1 for v in events)==steps and len(fifo)<=2*steps<=2*limit,
            "unconsumed calls or pops")
    require(old.items==sorted((dist[j],ids[j],j) for j in range(upper,prefix_reads))[:32],
            "original beam")
    extra = dict(prefix_reads=prefix_reads,prefix_expansions=prefix_steps,base_expansions=steps,
                 old_checks=old.checks,old_writes=old.writes,pending_checks=active.checks,
                 pending_writes=active.writes,result_checks=result.checks,result_writes=result.writes,
                 semantic_attempts=attempts[0],semantic_reads=reads[0],
                 chain_attempts=attempts[1],chain_reads=reads[1],
                 fifo_checks=head,fifo_writes=len(fifo),fifo_skips=head-rescues,
                 fifo_peak=peak,rescues=rescues,semantic_prefix_reads=first_rescue)
    return extra,int(stopped),result.items


def check_one(levels,ids,dist,events,record,adjacency,policy,entry,heights,top):
    work,extra = record["answer"],record["extra"]
    n = len(adjacency)
    full = 352+94*max(0,n.bit_length()-11)
    require(all(type(work[k]) is int and 0<=work[k]<2**63 for k in FIELDS) and
            work["ns"]>0 and all(not work[k] for k in UNUSED) and
            all(type(extra[k]) is int for k in COUNTERS), "counter schema")
    upper,base,limit = work["upper"],work["base"],work["budget"]
    require(limit==work["bound"]<=full and (n!=LIMIT or limit==full) and
            work["level"]==top and len(ids)==work["reads"]==base+upper<=limit and
            min(n,32,limit-upper)<=base<=n, "budget or height")
    low,high,upper_edges = descent(levels,ids,dist,work,entry,heights,n)
    require(all(e==[-1]*9 for e in events[:upper]),"upper event fields")
    actual,stopped,selected = walk(ids,dist,events,upper,limit,adjacency,policy)
    require(extra==actual,("base accounting",actual,extra))
    attempts = actual["semantic_attempts"]+actual["chain_attempts"]
    visits = 1+attempts-actual["fifo_writes"]+actual["fifo_checks"]
    require(low<=work["expansions"]-actual["base_expansions"]<=high and
            work["edge_reads"]==upper_edges+attempts and work["base_stops"]==stopped and
            work["visit_reads"]==visits and work["visit_writes"]==work["visit_resets"]==base,
            "edge, visit or expansion bill")
    for counter in ("checks","writes"):
        require(work["queue_"+counter]==sum(actual[k+"_"+counter]
                for k in ("old","pending","result","fifo")),("queue",counter))
    best = sorted(zip(dist[upper:],ids[upper:]))[:4]
    require(best==[(d,i) for d,i,_ in selected] and
            all(type(i) is int for i in work["ranking"]) and
            work["ranking"]==[i for _,i in best] and work["distances"]==[d for d,_ in best],
            "top four over all scored base addresses")
    return dict(queries=1,rescued=int(actual["rescues"]>0),underfilled=int(len(ids)<limit),
                **{k:work[k] for k in ("reads","upper","base","upper_stops","base_stops","expansions",
                   "edge_reads","visit_reads","visit_writes","visit_resets","queue_checks","queue_writes")},
                **actual)


def verify(trace,records,adjacency,*,policy):
    """Check a complete snapshot and policy. Small synthetic fixtures may set a lower cap."""
    n = len(adjacency)
    require(policy in POLICIES and len(records)>0 and 0<n<=LIMIT and adjacency.shape==(n,30)
            and adjacency.dtype==np.int32 and adjacency.min()>=-1 and adjacency.max()<n and
            not np.any((adjacency[:,:-1]<0)&(adjacency[:,1:]>=0)), "policy or adjacency")
    offsets,levels,ids,dist,events = (trace[k] for k in COLUMNS)
    require(all(trace[k].dtype==t for k,t in COLUMNS.items()) and
            offsets.shape==(len(records)+1,) and offsets[0]==0 and
            np.all(offsets[1:]>=offsets[:-1]) and levels.shape==ids.shape==dist.shape==
            (int(offsets[-1]),) and events.shape==(len(ids),9) and np.isfinite(dist).all() and
            np.all((0<=ids)&(ids<n)) and (events[events[:,3]==-1,4:8]==-1).all(),
            "walk trace schema")
    if n==LIMIT:
        heights = [min(h,(i.bit_length()-1)//4) for i,h in enumerate(draws(n),1)]
        top = max(heights)
        entry = heights.index(top)
        require(len(records)==934,"query coverage")
    else:
        heights = None
        top = records[0]["answer"]["level"]
        entry = int(ids[0]) if len(ids) else 0
        require(0<=top<=(n.bit_length()-1)//4,"height")
    totals = Counter()
    peak = 0
    for i,record in enumerate(records):
        s = slice(int(offsets[i]),int(offsets[i+1]))
        try:
            counts = check_one(levels[s].tolist(),ids[s].tolist(),dist[s].tolist(),
                               events[s].tolist(),record,adjacency,policy,entry,heights,top)
        except ValueError as exc:
            raise ValueError(("F652 walk",policy,i,exc.args)) from exc
        peak = max(peak,counts.pop("fifo_peak"))
        totals.update(counts)
    return dict(totals,max_fifo_peak=peak)
