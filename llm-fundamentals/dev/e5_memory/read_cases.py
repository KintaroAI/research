"""F627 write transfers once. Generate questions and new facts only after writing."""
from itertools import product
import random

import memory_boxes as boxes
from memory_cities import CITIES
from memory_roles import cases
from .audit import require

POSITIONS = (0,1,3,5,6)
CONST = {2:279,4:3745,7:624}
BASIC = ("Text","Empty","ReverseText")
SOFT = ("Soft","Reverse","Fixed","Unrelated","Constant","Nearest")
TASKS = ("owner","city")


def training():
    for a,b in boxes.partition(boxes.PEOPLE,"train"):
        for color in boxes.COLORS:
            for x,y in ((a,b),(b,a)):
                yield f"{x} gave the {color} box to {y}."
                yield f"{x} received the {color} box from {y}."


def events(split):
    if split=="train":
        return list(training())
    require(split in ("pilot","test"), split)
    return [r["event"] for r in cases("known",split=="pilot")]


def unique(events):
    return list(dict.fromkeys(events))


def grammar(event):
    x,verb,the,_,box,prep,y = event.removesuffix(".").split()
    require(the=="the" and box=="box" and event.endswith(".") and x!=y
            and (verb,prep) in (("gave","to"),("received","from")), "grammar")
    return (x,y) if prep=="to" else (y,x)


def queries(split,task):
    pilot = split=="pilot"
    require(task in TASKS and split in ("pilot","test"),"test request")
    source = list(cases("known",pilot))
    address = {e:i for i,e in enumerate(unique([r["event"] for r in source]))}
    names = [sorted((r["x"],r["y"])) for r in source[::4]]
    n = len(names)
    rng = random.Random(1627 if pilot else 2627)
    for panel,people in enumerate(names):
        cities = rng.sample(CITIES,2)
        other = next(i%n for i in range(panel+1,panel+n) if set(people).isdisjoint(names[i%n]))
        for order,verb,role in product(range(2), repeat=3):
            i = panel*4+2*order+verb
            cur = source[i]
            current = address[cur["event"]]
            reverse = address[source[i^2]["event"]]
            fixed = address[source[panel*4+verb]["event"]]
            unrelated = address[source[other*4+2*order+verb]["event"]]
            owner = (cur["x"],cur["y"])[role^verb]
            when = ("before","after")[role]
            ask = f"Who had the box {when} the transfer? "
            for assignment,display in (product(range(2),repeat=2) if task=="city" else [(0,0)]):
                if task=="city":
                    lines = "".join(f"{people[j]} visited {cities[j^assignment]}.\n"
                                    for j in (display,1-display))
                    suffix = lines+ask+"Which city did that person visit? Reply with just the city name."
                    gold = cities[people.index(owner)^assignment]
                else:
                    suffix, gold = ask+"Reply with just the person's name.",owner
                yield dict(panel=panel,order=order,verb=verb,role=role,assignment=assignment,
                           display=display,event=cur["event"],suffix=suffix,gold=gold,
                           address=dict(Text=current, Empty=None, ReverseText=reverse,
                                        Soft=current,Reverse=reverse,Fixed=fixed,Unrelated=unrelated,
                                        Constant=0,Nearest=current))


def validate(rows,split,task):
    width = 8 if task=="owner" else 32
    panels = 16 if split=="pilot" else 128
    require(len(rows)==width*panels and task in TASKS, "row count")
    e = unique(events(split))
    coords = ("panel","order","verb","role","assignment","display")
    order = product(range(panels),range(2),range(2),range(2),
                    range(1 if task=="owner" else 2),range(1 if task=="owner" else 2))
    for i,(r,coord) in enumerate(zip(rows,order,strict=True)):
        require(tuple(r[c] for c in coords)==coord,"panel coverage")
        opposite = rows[i^(width//2)]
        inv = rows[i^(width//4)]
        require(opposite["suffix"]==inv["suffix"]==r["suffix"] and
                opposite["gold"]==inv["gold"]!=r["gold"],"actor and verb swap")
        adr = r["address"]
        require(e[adr["Text"]]==r["event"] and adr["ReverseText"]==opposite["address"]["Text"]
                and adr["Fixed"]==rows[i & ~(width//2)]["address"]["Soft"]
                and set(grammar(e[adr["Unrelated"]])).isdisjoint(grammar(r["event"])), "address")
        truth = grammar(r["event"])[r["role"]]
        if task=="city":
            mapping = {s.split()[0]:s.split()[2][:-1] for s in r["suffix"].splitlines()[:2]}
            truth = mapping[truth]
            require(rows[i^1]["gold"]==truth and rows[i^2]["gold"]!=truth,"city flip")
        require(truth==r["gold"] and rows[i^(width//8)]["gold"]!=truth,"role truth")
    return len(rows)
