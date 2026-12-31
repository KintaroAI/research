"""Immutable schedule versions for F599. Archive lookup takes an ID and time only."""
from collections import defaultdict
import random

from memory_avl import Archive
from memory_cities import CITIES
from memory_covariance import WORDS, ORIGINAL

DAYS = ("Monday", "Friday")
WIDE = {"wide", "wide_oracle"}


def check_event(e, day, city, owner, reference, latest):
    assert reference == latest and e["name"] == owner
    assert e["cities"][e["days"].index(day)] == city


def calendars(rows, single, fresh, pilot):
    rng = random.Random((1599 if fresh else 599) + (10000 if pilot else 0))
    names = (WORDS if fresh else ORIGINAL)[1]
    encode = {w:single(w) for w in names}
    spaced = {w:single(" "+w) for w in (*CITIES,*DAYS)}
    visits = defaultdict(list)
    for i, r in enumerate(rows):
        visits[r["cutoff"]].append(i)
    cases, events = [None]*(len(rows)*4), []
    tree = Archive()
    live, cost = {}, defaultdict(list)
    for _, ix in sorted(visits.items()):
        pair = rows[ix[0]]["names"]
        assert len(ix)==4 and all(rows[i]["names"]==pair for i in ix)
        cities = rng.sample(CITIES,2)
        assignment = rng.randrange(2)
        old = len(events)+9
        for phase in (0,1):
            actors = rng.sample(pair,2)+rng.sample([w for w in names if w not in pair],8)
            for name in actors:
                bit = assignment^phase^pair.index(name) if name in pair else rng.randrange(2)
                d,f = rng.sample(range(2),2)
                u,v = cities[d^bit],cities[f^bit]
                ids = [encode[name],spaced[DAYS[d]],spaced[u],spaced[DAYS[f]],spaced[v]]
                t = len(events)
                events.append(dict(name=name,days=[d,f],cities=[u,v],ids=ids))
                tree.add(ids[0],t)
                cost["write"].append(tree.last_visits)
                live[name] = t
                assert tree.before(ids[0],t)==t
            cutoff = len(events)-1
            if not phase:
                earlier = live.copy()

            def read(arm,name,stale=False):
                if name is None:
                    return None
                key = encode[name] if name in encode else single(name)
                j = tree.before(key,old if stale else cutoff)
                cost[arm].append(tree.last_visits)
                assert j==(earlier if stale else live).get(name)
                return j

            for i in ix:
                r = rows[i]
                assert not (set(r["left"].replace(".","").split()) & set(pair))
                choice = r["first"]
                refs = {arm:read(arm,name) for arm,name in choice.items()}
                refs["stale"] = read("stale",choice["teacher"],True)
                available = r["refs"]["peak"] is not None
                recent = cutoff-8 if available else None
                truth = refs["oracle"]
                refs.update(unrelated=cutoff if available else None,recent=recent,
                            wide=recent,wide_oracle=truth)
                assert all(j is None or 0<=j<=cutoff for j in refs.values())
                for day in (0,1):
                    gold = assignment^phase^day^r["gold"]
                    name = pair[r["gold"]]
                    check_event(events[truth],day,cities[gold],name,truth,live[name])
                    cases[4*i+2*phase+day] = dict(i=i,day=day,phase=phase,old=old,cutoff=cutoff,
                                                cities=cities,gold=gold,truth=truth,refs=refs,answers={})
    assert tree.validate() and tree.size==len(events)
    costs = {k:dict(n=len(v),mean=sum(v)/len(v),maximum=max(v)) for k,v in cost.items()}
    costs["height"] = tree.height
    return events,cases,costs


def sentence(e,style):
    text = ""
    for day,city in zip(e["days"],e["cities"],strict=True):
        name,d = e["name"], DAYS[day]
        if style=="city":
            text += f"{name} is in {city} on {d}.\n"
        else:
            text += f"{name} on {d} is in {city}.\n"
    return text


def declaration(ids,style,t):
    n,d,x,f,y = ids
    seq = []
    for day,place in ((d,x),(f,y)):
        on = [t[" on"],day]
        where = [t[" is"],t[" in"],place]
        seq += [n]+(where+on if style=="city" else on+where)+[t[".\n"]]
    return seq


def prompt(question,day,ids,style,t):
    """No histories, gold fields, rendered English facts or scene identifiers."""
    head = [ids[0],t[" has"],t[" the"],t[" "+question],t[".\n"]]
    tail = [t["Where"],t[" is"],t[" the"],t[" "+question],t[" on"],t[" "+DAYS[day]]]
    return head, declaration(ids,style,t), tail

