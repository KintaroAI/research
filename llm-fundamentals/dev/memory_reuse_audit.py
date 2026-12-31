"""F595. CPU audit from English facts and saved logits. Standard library only."""
from itertools import combinations, product
import json
import math
from pathlib import Path
import random
import re
import sys


ARMS = "soft hard oracle cosine position english compact hold_a hold_b hold_c".split()
HOLDS = {"hold_a": 4, "hold_b": 2, "hold_c": 1}


def check(ok, label):
    if not ok:
        raise ValueError(label)


def scenes(n):
    """Rebuild the held-out draw independently, including the otherwise unused order bit."""
    def held(words):
        pairs = list(combinations(words.split(), 2))
        random.Random(590 + ord(words[0])).shuffle(pairs)
        return pairs[96:]

    objects = held("key coin book hat pen ball ring card toy cup bell leaf doll sock drum stone")
    owners = held("Alice Bob Tom Jane Jack Kate Sam Ben Amy Max Tim John Rose Emma Grace Mark")
    colors = "red blue green yellow white black orange pink".split()
    cities = "Paris Berlin London Boston Miami Dallas Austin Chicago Denver Toronto Atlanta Houston Seattle".split()
    early, late, used = random.Random(59502), random.Random(59501), set()
    while len(used) < n:
        key = early.choice(objects), early.choice(owners), tuple(sorted(early.sample(colors, 2)))
        if key in used:
            continue
        used.add(key)
        values = [early.sample(pair, 2) for pair in key]
        origin = early.randrange(2)
        early.randrange(2)
        yield (*values, origin, late.sample(cities, 2))


def parse(text, pattern):
    match = re.fullmatch(pattern + r"\. " + pattern + r"\.", text)
    check(match, text)
    a, b, c, d = match.groups()
    check(a != c and b != d, text)
    return {a: b, c: d}


def validate(old, rows, n):
    check(len(old) == 8*n and len(rows) == 64*n, "coverage")
    aligned, opposite = [], []
    for s, (objects, people, colors, origin, cities) in enumerate(scenes(n)):
        joins = {}
        for ob, a, b in product(range(2), repeat=3):
            ref = 8*s + 4*ob + 2*a + b
            o = old[ref]
            check((o["scene"], o["order_a"], o["order_b"], o["a"], o["b"]) == (s, origin, ob, a, b)
                  and (o["objects"], o["names"], o["colors"]) == (objects, people, colors), ("old", ref))
            left = parse(o["left"], r"The (\w+) is in the (\w+) box")
            right = parse(o["right"], r"The (\w+) box is with (\w+)")
            check(list(left.values()) == colors[::1-2*origin] and list(right) == colors[::1-2*ob]
                  and [left[x] for x in objects] == colors[::1-2*a]
                  and [right[x] for x in colors] == people[::1-2*b], ("bindings", ref))
            joins[ref] = {x: right[left[x]] for x in left}
        for j, bits in enumerate(product(range(2), repeat=6)):
            ob, oc, q, a, b, c = bits
            i = 64*s + j
            r = rows[i]
            ref = 8*s + 4*ob + 2*a + b
            check(tuple(r[k] for k in ("ob","oc","q","a","b","c")) == bits and
                  (r["scene"], r["ref"], r["origin"], r["query"], r["cities"])
                  == (s, ref, origin, objects[q], cities), ("late", i))
            places = parse(r["text"], r"(\w+) is in (\w+)")
            check(list(places) == people[::1-2*oc] and [places[x] for x in people] == cities[::1-2*c],
                  ("locations", i))
            check(r["gold"] == cities.index(places[joins[ref][r["query"]]]), ("answer", i))
            aligned.append(list(joins[ref].values()) == list(places))
            if j % 16 == 0:
                opposite.append(origin != ob)
            check(set(r["arms"]) == set(ARMS), ("arms", i))
            for arm, bit in HOLDS.items():
                check(r["arms"][arm] == rows[i & ~bit]["arms"]["soft"], (arm, i))
    return aligned, opposite


def audit(old, rows, result, n=128):
    aligned, opposite = validate(old, rows, n)
    check(set(result["arms"]) == set(result["gains"]) == set(ARMS), "arm coverage")
    complete = {}
    for arm in ARMS:
        ok, positions, free = [], 0, 0
        for r in rows:
            t, gold = r["arms"][arm], r["gold"]
            x, y = t["logits"]
            check(math.isfinite(x) and math.isfinite(y) and t["positions"] > 0, arm)
            ok.append(x > y if gold == 0 else y > x)
            free += t["top"] == r["cities"][gold]
            positions += t["positions"]
        groups = [all(ok[i:i+16]) for i in range(0, len(ok), 16)]
        complete[arm] = [sum(groups[i:i+4])/4 for i in range(0, len(groups), 4)]
        count = sum(a and hit for a, hit in zip(aligned, ok, strict=True))
        expected = dict(rows=sum(ok), n=len(ok), groups=sum(groups), scenes=complete[arm].count(1),
                        opposite=sum(a and g for a, g in zip(opposite, groups, strict=True)),
                        aligned=count, unaligned=sum(ok)-count, unrestricted=free, positions=positions/len(ok),
                        flips=[sum(hit and ok[i+bit] for i, hit in enumerate(ok) if not i & bit)
                               for bit in HOLDS.values()])
        for key, value in expected.items():
            check(result["arms"][arm][key] == value, (arm, key))
        if arm in HOLDS:
            check(not any(groups) and sum(ok) <= len(ok)//2, (arm, "shortcut"))
    for arm, rates in complete.items():
        delta = [a-b for a, b in zip(complete["soft"], rates, strict=True)]
        point, low, high = result["gains"][arm]
        check(point == sum(delta)/n and min(delta) <= low <= point <= high <= max(delta), (arm, "paired"))


def self_test():
    """One perfect scene, one tied arm and three damaged controls, then corrupt each layer."""
    objects, people, colors, origin, cities = next(scenes(1))
    old, rows = [], []
    for ob, a, b in product(range(2), repeat=3):
        left = " ".join(f"The {objects[i^a]} is in the {colors[i]} box." for i in (origin, 1-origin))
        right = " ".join(f"The {colors[i]} box is with {people[i^b]}." for i in (ob, 1-ob))
        old.append(dict(scene=0, objects=objects, names=people, colors=colors, order_a=origin,
                        order_b=ob, a=a, b=b, left=left, right=right))
    for ob, oc, q, a, b, c in product(range(2), repeat=6):
        text = " ".join(f"{people[i]} is in {cities[i^c]}." for i in (oc, 1-oc))
        gold = q ^ a ^ b ^ c
        arms = {}
        for arm in ARMS:
            choice = -1 if arm == "position" else gold ^ {"hold_a": a, "hold_b": b, "hold_c": c}.get(arm, 0)
            arms[arm] = dict(logits=[int(choice==0), int(choice==1)], top=cities[choice] if choice>=0 else "", positions=1)
        rows.append(dict(scene=0, ref=4*ob+2*a+b, origin=origin, ob=ob, oc=oc, q=q, a=a, b=b, c=c,
                         cities=cities, query=objects[q], text=text, gold=gold, arms=arms))
    results, gains = {}, {}
    for arm in ARMS:
        perfect = int(arm not in HOLDS and arm != "position")
        hits = 64*perfect + 32*(arm in HOLDS)
        results[arm] = dict(rows=hits, n=64, groups=4*perfect, scenes=perfect, opposite=2*perfect,
                            aligned=hits//2, unaligned=hits//2, unrestricted=hits, positions=1,
                            flips=[0 if arm==k else hits//2 for k in HOLDS])
        gains[arm] = [1-perfect]*3
    data = dict(arms=results, gains=gains)
    audit(old, rows, data, 1)
    for target, key, bad in [(old[0], "right", old[1]["right"]), (rows[0], "gold", 1),
                             (rows[4]["arms"]["hold_a"], "top", "wrong"),
                             (results["soft"], "groups", 3), (gains, "hard", [1]*3)]:
        saved, target[key] = target[key], bad
        try:
            audit(old, rows, data, 1)
        except ValueError:
            target[key] = saved
        else:
            raise AssertionError(("accepted corruption", key))
    print("PASS synthetic F595 scores and five corruptions")


if __name__ == "__main__":
    if sys.argv[1] == "--self-test":
        self_test()
    else:
        audit(*(json.loads((Path(sys.argv[1])/f"{name}.json").read_text()) for name in ("old","rows","results")))
        print("PASS F595 held-out facts, 8192 answers per arm, held records and paired point estimates")
