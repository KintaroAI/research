"""F649. Reconstruct both base search queues from logged scores and frozen edges.

No reader or graph binary is loaded. The adjacency supplied by edge_geometry
contains only base edges. For upper levels check entry, descent, distances and
accounting. A separate original-trace comparison checks the exact upper route.
"""
from bisect import bisect_left
from collections import Counter

import numpy as np

from .audit import require
from .cap_cost import FIELDS, LIMIT, draws


EXTRA = ("prefix_reads","prefix_expansions","base_expansions","old_checks","old_writes",
         "pending_checks","pending_writes","result_checks","result_writes")
UNUSED = ("repair","repair_stops","edge_writes","cache_reads","offers","accepted","evicted",
          "chain_edges","entry_updates","bytes_written")
COLUMNS = {"offsets":np.int64,"levels":np.int8,"ids":np.int32,
           "distances":np.float32,"events":np.int32}


class Queue:
    """Count the logged insertion work from the insertion index, without the native loop."""
    def __init__(self,width):
        self.width = width
        self.items = []
        self.checks = self.writes = 0

    def offer(self,item):
        data = self.items
        n = len(data)
        p = bisect_left(data,item)
        # A test for each larger item and, if present, the first smaller one.
        self.checks += n-p+(p>0)
        if p == self.width:
            return 0
        if n == self.width:
            data.pop()
        self.writes += len(data)-p+1
        data.insert(p,item)
        return 1

    def original(self,expanded):
        for i,item in enumerate(self.items,1):
            if item[1] not in expanded:
                self.checks += i
                self.writes += 1
                return item
        self.checks += len(self.items)
        return None


def descent(levels,ids,dist,work,entry,heights):
    """Validate the greedy descent and bound pops using strict running improvements."""
    top,upper = work["level"],work["upper"]
    current,start = entry,0
    low = high = saturated = 0
    for layer in range(top,0,-1):
        end = start
        while end<upper and levels[end]==layer:
            end += 1
        size = end-start
        require(1<=size<=64 and ids[start]==current, ("upper entry",layer))
        saturated += size==64
        best = dist[start]
        moves = 0
        for j in range(start+1,end):
            if dist[j]<best:
                moves += 1
                current,best = ids[j],dist[j]
        low += max(1+(moves>0 and size<64),(size-1+15)//16)
        high += moves+1
        start = end
    require(start==upper and not any(levels[upper:]) and work["upper_stops"]<=saturated and
            ids[upper]==current, "descent or base entry")
    if upper:
        unique = {}
        for j in range(upper):
            require((heights is None or heights[ids[j]]>=levels[j]) and
                    unique.setdefault(ids[j],dist[j])==dist[j], "upper address or score")
        require(all(unique.get(i,d)==d for i,d in zip(ids[upper:],dist[upper:])),
                "repeated upper and base scores")
    return low,high,upper-top+work["upper_stops"]


def base_walk(ids,dist,events,upper,limit,adjacency,shift):
    """Replay discovery and termination. Only scores come from the trace."""
    n = len(adjacency)
    beam,active,result = Queue(32),Queue(32),Queue(4)
    seen,expanded = set(),set()
    cursor = upper
    prefix = True
    stopped = False
    attempts = steps = 0

    def offer(j,parent):
        nonlocal cursor
        if cursor>=len(ids) or ids[cursor]!=j:
            raise ValueError(("discovery order",cursor,parent,j))
        item = dist[cursor],j,cursor
        old = beam.offer(item) if prefix else -1
        new = active.offer(item)
        result.offer(item)
        ev = events[cursor]
        if ev[0]!=parent or ev[1]!=old or ev[2]!=new:
            raise ValueError(("parent or admission",cursor,parent,old,new))
        seen.add(j)
        cursor += 1

    offer(ids[upper],-1)
    while not stopped:
        if prefix:
            original = beam.original(expanded)
            if original is None:
                prefix_reads,prefix_steps = cursor,steps
                prefix = False
                if cursor==limit:
                    break
            else:
                require(active.items and active.items[0]==original, "lost original candidate")
        size = len(active.items)
        if size==0:
            break
        rank = size//2 if shift and not prefix else 0
        _,node,call = active.items.pop(rank)
        active.writes += size-rank-1
        expanded.add(node)
        before = cursor
        edges = ([node-1] if node else [])+([node+1] if node+1<n else [])
        edges.extend(adjacency[node].tolist())
        count = 0
        for j in edges:
            if j==-1:
                break
            count += 1
            if j in seen:
                continue
            if cursor==limit:
                stopped = True
                break
            offer(j,node)
        require(events[call][3:]==[steps,before,count,size,rank], ("pop",call,steps))
        steps += 1
        attempts += count
    if prefix:
        prefix_reads,prefix_steps = cursor,steps
    require(cursor==len(ids) and len(expanded)==steps and len(seen)==cursor-upper and
            sum(e[3]!=-1 for e in events)==steps,"unconsumed calls or pops")
    require(beam.items==sorted((dist[j],ids[j],j) for j in range(upper,prefix_reads))[:32],
            "prefix beam")
    extra = dict(prefix_reads=prefix_reads,prefix_expansions=prefix_steps,base_expansions=steps,
                 old_checks=beam.checks,old_writes=beam.writes,pending_checks=active.checks,
                 pending_writes=active.writes,result_checks=result.checks,result_writes=result.writes)
    return extra,attempts,int(stopped),result.items


def check_one(levels,ids,dist,events,record,adjacency,shift,entry,heights,top,budget):
    answer,claimed = record["answer"],record["extra"]
    require(all(type(answer[k]) is int and answer[k]>=0 for k in FIELDS) and
            all(not answer[k] for k in UNUSED) and answer["ns"]>0 and
            all(type(claimed[k]) is int for k in EXTRA), "read-only counters")
    upper,base = answer["upper"],answer["base"]
    require(upper+base==len(ids)==answer["reads"]<=answer["budget"]==answer["bound"]==budget
            and answer["level"]==top and min(len(adjacency),32)<=base<=len(adjacency),
            "read budget")
    lo,hi,upper_edges = descent(levels,ids,dist,answer,entry,heights)
    require(all(e==[-1]*8 for e in events[:upper]),"upper event fields")
    extra,attempts,stop,selected = base_walk(ids,dist,events,upper,budget,adjacency,shift)
    require(extra==claimed,("prefix or queue counts",extra,claimed))
    require(lo<=answer["expansions"]-extra["base_expansions"]<=hi and
            answer["edge_reads"]==attempts+upper_edges and answer["base_stops"]==stop and
            answer["visit_reads"]==attempts+1 and answer["visit_writes"]==answer["visit_resets"]==base,
            "neighbor or visitation counts")
    for field in ("checks","writes"):
        require(answer["queue_"+field]==sum(extra[q+"_"+field] for q in ("old","pending","result")),
                ("queue",field))
    best = sorted(zip(dist[upper:],ids[upper:]))[:4]
    require(best==[(d,i) for d,i,_ in selected] and
            answer["ranking"]==[i for _,i in best] and answer["distances"]==[d for d,_ in best],
            "top four over all observed base vertices")
    extra_reads = len(ids)-extra["prefix_reads"]
    return dict(queries=1,reads=len(ids),prefix_reads=extra["prefix_reads"],additional=extra_reads,
                continued=int(extra_reads>0),upper=upper,base=base,base_stops=stop,
                prefix_expansions=extra["prefix_expansions"],base_expansions=extra["base_expansions"],
                edge_reads=answer["edge_reads"],queue_checks=answer["queue_checks"],
                queue_writes=answer["queue_writes"])


def verify(trace,records,adjacency,*,shift=False):
    """Check one order and policy, including rows where the prefix used all calls."""
    n = len(adjacency)
    require(type(shift) is bool and 0<n<=LIMIT and adjacency.shape==(n,30) and
            adjacency.dtype==np.int32 and adjacency.min()>=-1 and adjacency.max()<n,
            "base adjacency")
    arrays = {k:trace[k] for k in COLUMNS}
    offsets,levels,ids,dist,events = arrays.values()
    require(all(arrays[k].dtype==dtype for k,dtype in COLUMNS.items()) and len(records)>0 and
            offsets.shape==(len(records)+1,) and offsets[0]==0 and np.all(offsets[1:]>offsets[:-1])
            and levels.shape==ids.shape==dist.shape==(int(offsets[-1]),)
            and events.shape==(len(ids),8) and np.isfinite(dist).all() and
            ids.min()>=0 and ids.max()<n,"trace schema")
    inactive = events[:,3]==-1
    require((events[inactive,4:]==-1).all(),"unexpanded events")
    budget = 352+94*max(0,n.bit_length()-11)
    # Production snapshots all use F639's seeded height stream.
    if n==LIMIT:
        heights = [min(h,(i.bit_length()-1)//4) for i,h in enumerate(draws(n),1)]
        top = max(heights)
        entry = heights.index(top)
        require(len(records)==934, "query coverage")
    else:
        heights = None
        top = records[0]["answer"]["level"]
        entry = int(ids[0])
        require(0<=top<=(n.bit_length()-1)//4,"height")
    totals = Counter()
    for i,record in enumerate(records):
        s = slice(int(offsets[i]),int(offsets[i+1]))
        try:
            totals.update(check_one(levels[s].tolist(),ids[s].tolist(),dist[s].tolist(),
                                    events[s].tolist(),record,adjacency,shift,entry,heights,top,budget))
        except ValueError as exc:
            raise ValueError(("F649 walk",i,exc.args)) from exc
    return dict(totals)
