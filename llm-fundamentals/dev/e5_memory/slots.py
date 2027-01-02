"""F659. Choose the replaceable slot before the second source arrives."""
from time import perf_counter_ns

from .audit import require
from .expand import READS, ARMS as OLD, allocation, scan
from .links import choose


ARMS = (*OLD, *("Free"+a+s for a in READS for s in ("","Shift","Rank","Rotate")))


def release(titles, order, first):
    """Transfer first-pass evidence to same-title incumbents. Retain separate IDs."""
    anchor = order[0]
    peers = first["ranking"]["Link"][1:]
    supported = {titles[i-1] for i in (anchor,*first["asked"],*first["linked"])} - {""}
    credit = [i for i in peers if titles[i-1] in supported]
    rank = {i:j for j,i in enumerate(order)}
    drop = min(peers,key=lambda i:(i in credit,-rank[i]))
    other = peers[(peers.index(drop)+1)%3]
    return dict(credit=credit,drop=drop,other=other)


def nominate(pool, matches):
    """The same fresh cue is available even if the original return is locked."""
    if not matches or len(pool)<2:
        return dict(pick=None,shift=None,rank=None)
    pick = matches[0]
    return dict(pick=pick,shift=pool[(pool.index(pick)+len(pool)//2)%len(pool)],rank=pool[0])


def select(prepared, question, order, reverse=False):
    require(len(order)>=4 and sorted(order)==list(range(1,len(prepared)+1)),"E5 order")
    start = perf_counter_ns()
    first = choose(prepared,question,order)
    stamp = perf_counter_ns()
    link = first["ranking"]["Link"]
    titles = [name for name,_ in prepared]
    old = allocation(titles,order,first)
    sources = dict(Follow=old["entrant"] or order[1],Parallel=order[1])
    ready = perf_counter_ns()
    free = release(titles,order,first)
    times = dict(first=stamp-start,pool=ready-stamp,credit=perf_counter_ns()-ready,free=0)
    ranking = dict(Link=link)
    row = dict(order=order,eligible=first["eligible"],asked=first["asked"],linked=first["linked"],
               **old,**free,offers={})
    for arm in (READS[::-1] if reverse else READS):
        start = perf_counter_ns()
        src = sources[arm]
        trace,locked = scan(titles,prepared[src-1][1],src,first["eligible"],link,
                            old["pool"],old["victim"])
        row[arm] = trace
        ranking.update({arm+suffix:hits for suffix,hits in locked.items()})
        stamp = perf_counter_ns()
        times[arm] = stamp-start
        offer = row["offers"][arm] = nominate(old["pool"],trace["matches"])
        for suffix,field in (("","pick"),("Shift","shift"),("Rank","rank"),("Rotate","pick")):
            victim = free["other" if suffix=="Rotate" else "drop"]
            goal = offer[field]
            ranking["Free"+arm+suffix] = [goal if i==victim and goal is not None else i for i in link]
        times["free"] += perf_counter_ns()-stamp
        require(all(trace[k]==(v if old["victim"] is not None else None)
                    for k,v in offer.items()),"F645 nomination drift")
        if offer["pick"] is not None:
            require(offer["shift"]!=offer["pick"] and set(offer.values()).isdisjoint(link),
                    "unmatched fresh destination")
    if old["entrant"] is None:
        require(row["Follow"]==row["Parallel"] and row["offers"]["Follow"]==row["offers"]["Parallel"],
                "fallback mismatch")
    require(set(ranking)==set(ARMS) and all(len(set(v))==len(v)==4 and v[0]==order[0]
            for v in ranking.values()),"incomplete or duplicate return")
    row["ranking"] = {k:ranking[k] for k in ARMS}
    return row,times
