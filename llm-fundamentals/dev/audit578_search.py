"""F578. Full posting reconstruction and independent path length formulas."""
from bisect import bisect_left
from collections import defaultdict
from itertools import combinations

import numpy as np

NAMES = ('Original','Stop','Compact','Both')
eq = np.testing.assert_array_equal


def rows(tags):
    postings = defaultdict(list)
    for i,t in enumerate(tags):
        for a,b in combinations(sorted(k for k in t if k<10000),2):
            postings[a*10000+b].append(i)
    distinct = defaultdict(list)
    repeated = defaultdict(list)
    for h in sorted(postings):
        a,b = divmod(h,10000)
        distinct[a].append(b)
        repeated[(a,b//625)].extend([b]*len(postings[h]))
    n = sum(len(v) for v in postings.values())
    d = len(postings)
    size = [dict(rows=40004,col=2*d,ptr=4*(d+1),slots=4*n),
            dict(rows=640004,col=2*n,slots=3*n)]
    return (postings,distinct,repeated),size


def calls(column,word,length,compact):
    # Infer the address range independently. Count how many probes are needed
    # to reach that position using the two registered comparison routines.
    target = bisect_left(column,word)
    n = len(column)
    assert target+(length if compact else int(length>0))<=n
    cost = left = 0
    right = n
    while left<right:
        p = (right+left)//2
        cost += 1
        if p==target and length and not compact:
            return cost
        if target<=p:
            right = p
        else:
            left = p+1
    if not compact:
        assert length==0
    if length==0:
        return cost
    # After the left endpoint, try positions 1, 3, 7, etc.
    ceiling = n-target
    filled = 1
    while filled<ceiling:
        edge = min(2*filled,ceiling)
        cost += 1
        if length<edge:
            ceiling = edge-1
            break
        filled = edge
    while filled<ceiling:
        cost += 1
        mid = (filled+ceiling)//2
        if mid>=length:
            ceiling = mid
        else:
            filled = mid+1
    assert length==filled
    return cost


def check(state,terms,budget,weights):
    lists,distinct,repeated = state
    order = []
    for a,b in combinations(sorted(terms),2):
        code = a*10000+b
        values = lists.get(code,())
        order.append((float(-weights[a]-weights[b]),len(values),a,b,values))
    order.sort()
    hits = []
    last = float('-inf')
    for weight,n,a,b,values in order:
        keep = min(budget-len(hits),n)
        if keep:
            hits.extend(values[(2*j+1)*n//(2*keep)] for j in range(keep))
            last = weight
    work = {}
    paired = [calls(distinct.get(a,()),b,n,False) for _,n,a,b,_ in order]
    compact = [calls(repeated.get((a,b//625),()),b,n,True) for _,n,a,b,_ in order]
    if len(hits)<budget:
        last = float('inf')
    for k in NAMES:
        early,small = k in ('Stop','Both'),k in ('Compact','Both')
        length = sum(v[0]<=last for v in order) if early else len(order)
        served = order[:length]
        m = sum(n>0 for _,n,_,_,_ in served)
        read = 2*(length if small else len(set(v[2] for v in served)))
        probes = sum((compact if small else paired)[:length])
        work[k] = [len(order) if early else 0,length,m,read,probes,
                   0 if small else 2*m,len(hits),sum(v[1] for v in served)]
    return hits+[-1]*(64-len(hits)),work
