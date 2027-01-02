"""F649. Explain frozen exact-hit failures from base calls and queue events only.

IDs are arrival indices. A semantic predecessor has a *directed* base arc
to the target. The two implicit chronological neighbors are counted separately.
Each miss gets its furthest reached stage. Counts at earlier stages overlap.
"""
from bisect import bisect_left
from collections import Counter
from heapq import nsmallest

import numpy as np

from .audit import require

REVIEWS = ("prefix","pending")
REASONS = ("no_incoming","unseen","rejected","purged","queued_at_cap",
           "partial_at_cap","target_read_omitted")
EDGES = ("entry","chain","semantic")


def _incoming(adj,targets):
    """One scan per graph. Save the 1-based attempt number of each relevant arc."""
    n = len(adj)
    wanted = np.zeros(n+1,dtype=bool)  # -1 padding maps to the extra false entry.
    incoming = {int(t):{} for t in targets}
    require(adj.ndim==2 and adj.dtype.kind=="i" and np.all((adj>=-1)&(adj<n)) and
            all(0<=t<n for t in incoming),"base adjacency or targets")
    wanted[list(incoming)] = True
    rows,cols = np.nonzero(wanted[adj])
    for src,col in zip(rows.tolist(),cols.tolist(),strict=True):
        target = int(adj[src,col])
        require(abs(src-target)>1 and src not in incoming[target],"invalid semantic arc")
        incoming[target][src] = 1+(src>0)+(src+1<n)+col
    return incoming


def _queue(ids,dist,events,pops,upper,reads,original):
    """Replay offers and removals at the recorded call boundaries.

    The original queue retains expanded entries. Pending removes them on pop.
    Rejection records the blocking cutoff. Purge records the displacing offer.
    """
    q,expanded,rejected,purged = [],set(),{},{}
    step = replaced = 0
    for call in range(upper,reads+1):
        while step<len(pops) and events[pops[step]][4]==call:
            j = pops[step]
            size,rank = events[j][6:]
            require(upper<=j<call and rank==0 and ids[j] not in expanded,"pending expansion")
            if original:
                selected = next((v for _,v in q if v not in expanded),None)
            else:
                require(size==len(q)>0,"pending queue size")
                selected = q.pop(0)[1]
            require(selected==ids[j],"wrong expansion order")
            expanded.add(selected)
            step += 1
        if call==reads:
            break
        v = ids[call]
        item = dist[call],v
        pos = bisect_left(q,item)
        require(events[call][1 if original else 2]==int(pos<32),"admission bit")
        if pos==32:
            rejected[v] = q[-1][1]
            continue
        if len(q)==32:
            victim = q.pop()[1]
            if victim in expanded:
                replaced += 1
            else:
                purged[victim] = v,call
        q.insert(pos,item)
    waiting = {v for _,v in q if v not in expanded}
    counts = dict(scored=reads-upper,admitted=reads-upper-len(rejected),rejected=len(rejected),
                  purged=len(purged),expanded=len(expanded),waiting=len(waiting),
                  replaced_expanded=replaced)
    require(step==len(pops) and counts["admitted"]==step+len(purged)+len(waiting),"queue accounting")

    def status(v):
        if v in rejected:
            return "rejected",rejected[v]
        if v in purged:
            return "purged",purged[v][0]
        return ("expanded",None) if v in expanded else ("waiting",None)

    return counts,status


def _edge(parent,target,incoming):
    if parent<0:
        return "entry"
    if abs(parent-target)==1:
        return "chain"
    require(parent in incoming,"missing directed discovery edge")
    return "semantic"


def _describe(target,incoming,ids,dist,events,where,upper,reads,pops,budget,blocked,original):
    queue,status = _queue(ids,dist,events,pops,upper,reads,original)
    require((not blocked or reads==budget) and (not queue["waiting"] or reads==budget),
            "unexpected early termination")
    stop = ("interrupted" if blocked else "exhausted_at_cap" if reads==budget else "exhausted")
    ranking = nsmallest(4,((dist[j],ids[j]) for j in range(upper,reads)))
    selected = [v for d,v in ranking]
    hit = target in selected
    call = where.get(target,reads)
    read = call<reads
    event = dict(scored=read,upper=target in ids[:upper],rank=None,edge=None)
    if read:
        parent = events[call][0]
        rank = 1+sum((dist[j],ids[j])<(dist[call],target) for j in range(upper,reads))
        require((rank<=4)==hit and ((call==upper)==(parent==-1)),"target ranking or entry")
        if parent>=0:
            j = where[parent]
            require(j<call and 0<=events[j][3]<len(pops) and events[j][4]<=call,"target parent")
        event.update(rank=rank,call=call,parent=parent,edge=_edge(parent,target,incoming),
                     distance=dist[call])
    counts = dict(incoming=len(incoming),unseen=0,scored=0,admitted=0,
                  rejected=0,purged=0,expanded=0,waiting=0,partial=0,blocked_target=0)
    details = []
    for v,attempt in incoming.items():
        j = where.get(v,reads)
        if j>=reads:
            counts["unseen"] += 1
            continue
        state,competitor = status(v)
        counts["scored"] += 1
        counts["admitted"] += int(state!="rejected")
        counts[state] += 1
        detail = dict(id=v,status=state,call=j,distance=dist[j],target_attempt=attempt)
        if competitor is not None:
            k = where[competitor]
            detail.update(competitor=competitor,competitor_distance=dist[k],decision_call=max(j,k))
        if state=="expanded":
            step,before,attempts = events[j][3:6]
            partial = blocked and step==len(pops)-1
            counts["partial"] += int(partial)
            counts["blocked_target"] += int(not read and partial and attempts==attempt)
            require(read or (partial and attempts<=attempt),"expanded incoming edge skipped target")
            detail.update(step=step,before=before,attempts=attempts)
        if not hit:
            details.append(detail)
    if hit:
        reason = "hit"
    elif read:
        reason = "target_read_omitted"
    elif counts["partial"]:
        reason = "partial_at_cap"
    elif counts["waiting"]:
        reason = "queued_at_cap"
    elif counts["purged"]:
        reason = "purged"
    elif counts["rejected"]:
        reason = "rejected"
    else:
        reason = "unseen" if incoming else "no_incoming"
    row = dict(hit=hit,reason=reason,reads=reads,stop=stop,queue=queue,ranking=selected,
               target=event,predecessors=counts,details=details)
    return row,status


def _one(i,target,incoming,ids,dist,events,record):
    answer,x = record["answer"],record["extra"]
    upper,limit,cut = answer["upper"],answer["budget"],x["prefix_reads"]
    shared,total = x["prefix_expansions"],x["base_expansions"]
    require(0<=upper<cut<=len(ids)==answer["reads"]<=limit and 0<=shared<=total and
            (cut<limit or shared==total),"trace cutoff")
    where = {v:j for j,v in enumerate(ids) if j>=upper}
    require(len(where)==len(ids)-upper,"duplicate base score")
    pops = sorted((j for j,r in enumerate(events) if r[3]>=0),key=lambda j:events[j][3])
    require([events[j][3] for j in pops]==list(range(total)) and
            answer["base_stops"] in (0,1),"expansion steps")
    args = target,incoming,ids,dist,events,where,upper
    blocked = bool(answer["base_stops"])
    pre,status = _describe(*args,cut,pops[:shared],limit,blocked and shared==total,True)
    post,_ = _describe(*args,len(ids),pops,limit,blocked,False)
    require(post["ranking"]==answer["ranking"] and
            [dist[where[v]] for v in post["ranking"]]==answer["distances"],"final trace answer")
    row = dict(i=i,target=target,prefix=pre,pending=post,
               outcome=("retained" if pre["hit"] else "gained") if post["hit"] else
                       ("lost" if pre["hit"] else "missed"))
    if row["outcome"]=="gained":
        # Walk back to the previously scored vertex that seeded this recovery.
        # It could have been displaced or rejected by the old queue.
        require(not pre["target"]["scored"],"a previously omitted result cannot improve")
        j = where[target]
        chain = depth = 0
        while j>=cut:
            parent = events[j][0]
            require(parent in where and where[parent]<j,"recovery path")
            chain += int(abs(parent-ids[j])==1)
            depth += 1
            j = where[parent]
        state,_ = status(ids[j])
        require(state in ("rejected","purged"),"invalid recovery seed")
        row["recovery"] = dict(seed=ids[j],prefix_status=state,depth=depth,chain_edges=chain,
                               semantic_edges=depth-chain)
    return row


def _summary(rows):
    misses = [r for r in rows if not r["hit"]]
    reasons = Counter(r["reason"] for r in misses)
    edges = Counter(r["target"]["edge"] for r in rows if r["hit"])
    keys = rows[0]["predecessors"]
    return dict(n=len(rows),hits=len(rows)-len(misses),misses=len(misses),
                reasons={k:reasons[k] for k in REASONS},hit_edges={k:edges[k] for k in EDGES},
                miss_predecessors={k:sum(r["predecessors"][k] for r in misses) for k in keys},
                miss_queries={k:sum(r["predecessors"][k]>0 for r in misses) for k in keys},
                queue={k:sum(r["queue"][k] for r in rows) for k in rows[0]["queue"]},
                stops=dict(Counter(r["stop"] for r in rows)),
                miss_stops=dict(Counter(r["stop"] for r in misses)))


def analyze(trace,records,adjacency,targets):
    """Use only archived Pending traces and a target map in this snapshot's ID space.

    Event call and step indices are zero-based within a query. An attempt and
    target rank are one-based. A competitor is the blocking 32nd entry on
    rejection or the later replacement on purge. No counterfactual is inferred.
    """
    offsets = trace["offsets"]
    ids,levels,dist,events = (trace[k] for k in ("ids","levels","distances","events"))
    require(len(offsets)==len(records)+1 and offsets[0]==0 and (np.diff(offsets)>=0).all() and
            offsets[-1]==len(ids)==len(levels)==len(dist) and events.shape==(len(ids),8) and
            np.isfinite(dist).all() and len(targets)>0 and
            all(0<=i<len(records) for i in targets),"trace layout")
    incoming = _incoming(adjacency,targets.values())
    rows = []
    for key in sorted(targets):
        i,t = int(key),int(targets[key])
        part = slice(offsets[i],offsets[i+1])
        upper = records[i]["answer"]["upper"]
        layer = levels[part]
        require((layer[:upper]>0).all() and (layer[upper:]==0).all(),"base boundary")
        rows.append(_one(i,t,incoming[t],ids[part].tolist(),dist[part].tolist(),
                         events[part].tolist(),records[i]))
    gains = [r for r in rows if r["outcome"]=="gained"]
    via = Counter(r["pending"]["target"]["edge"] for r in gains)
    return dict(n=len(rows),distinct_targets=len(incoming),
                prefix=_summary([r["prefix"] for r in rows]),
                pending=_summary([r["pending"] for r in rows]),gained=len(gains),
                lost=sum(r["outcome"]=="lost" for r in rows),
                recovery_edges={k:via[k] for k in EDGES},
                recovery_seeds=dict(Counter(r["recovery"]["prefix_status"] for r in gains)),
                recovery_reasons=dict(Counter(r["prefix"]["reason"] for r in gains)),rows=rows)
