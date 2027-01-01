"""Render F604 evidence with ordered, time-labeled roles."""
from collections import Counter, defaultdict
import random
import re

from continuous import Hit
from memory_policy import caption, response_prompt

ARMS = ("sentence", "labels", "reverse", "swapped")
KINDS = ("initial","middle","current","city","missing","conflict")
FAMILIES = ("original","novel")


def format_fact(hit, arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm == "sentence" or hit.key[1] != "transfer" or hit.status != "ok":
        return caption(hit)
    _, _, color, step = hit.key
    names = hit.value[::-1] if arm == "swapped" else hit.value
    lines = [f"Owner {side} round {step}: {name or '[unreadable]'}."
             for side, name in zip(("before","after"),names,strict=True)]
    if arm == "reverse":
        lines.reverse()
    return f"The {color} box.\n" + "\n".join(lines)


def render(question, hits, arm="labels"):
    text = response_prompt(question,hits)
    for h in hits:
        text = text.replace(caption(h),format_fact(h,arm),1)
    return text


def fields(text):
    matches = re.findall(r"^Owner (before|after) round ([12]): (\w+|\[unreadable\])\.$",text,re.M)
    result = {}
    for side, step, name in matches:
        if (step,side) in result:
            raise ValueError("duplicate field")
        result[step,side] = "" if name=="[unreadable]" else name
    return result


def extract(case, arm):
    hits = [Hit(**h) for h in case["oracle"]]
    return render(case["question"],hits,arm)


def flipped(case):
    """Target the recorded values independently of whether the writer was right."""
    if case["kind"] not in ("initial","current"):
        return None
    a,b = case["oracle"][1]["value"]
    if not a or not b or a==b:
        return None
    return (a,b) if case["kind"]=="initial" else (b,a)


def checks(cases):
    counts = Counter()
    for c in cases:
        hits = [Hit(**t) for t in c["oracle"]]
        assert all(h.at == c["at"] and max(h.stamps,default=0)<=h.at for h in hits)
        assert render(c["question"],hits,"sentence")==response_prompt(c["question"],hits)
        expected, contrary = {}, {}
        for h in hits:
            if h.key[1]=="transfer" and h.status=="ok":
                for i, side in enumerate(("before","after")):
                    expected[h.key[-1],side] = h.value[i]
                    contrary[h.key[-1],side] = h.value[1-i]
        for arm in ("labels","reverse","swapped"):
            text = render(c["question"],hits,arm)
            assert fields(text) == (contrary if arm=="swapped" else expected)
            assert c["question"] in text
            assert sorted(text.split()) == sorted(extract(c,"labels").split())
        counts["fields"] += len(expected)
        if c["kind"] in ("missing","conflict"):
            assert hits[-1].status == c["kind"] and not expected and c["gold"]=="Unknown"
        counts[c["kind"]] += 1
        if flipped(c):
            a,b = flipped(c)
            key = ("1","before") if c["kind"]=="initial" else ("2","after")
            assert expected[key] == a != b == contrary[key]
            counts["flip"] += 1
    ref = extract(cases[0],"labels")
    for old, new in [("before","until"),("after","later"),("Owner ","Who "),("round 1:", "round 2:")]:
        assert fields(ref.replace(old,new)) != fields(ref)
        counts["damaged"] += 1
    return counts


def metrics(cases, tokens):
    counts = defaultdict(Counter)
    outcomes = defaultdict(lambda:defaultdict(list))
    flip = Counter()
    for c,r in zip(cases,tokens,strict=True):
        kind = c["kind"]
        valid = kind in KINDS[:4]
        baseline = r["sentence"]["answer"] == c["gold"]
        for arm in ARMS:
            pred = r[arm]["answer"]
            ok = pred==c["gold"]
            for key in (kind,"valid" if valid else "adverse"):
                counts[arm,key].update(n=1, right=ok, unknown=pred=="Unknown", tie=pred=="",
                       gain=ok and not baseline, loss=baseline and not ok, positions=r[arm]["width"])
            if valid:
                outcomes[c["family"],c["pair"]][arm].append(int(ok))
        if flipped(c):
            a,b = flipped(c)
            flip.update(n=1,correct=r["labels"]["answer"]==a,changed=r["swapped"]["answer"]==b,
                        both=r["labels"]["answer"]==a and r["swapped"]["answer"]==b)
    complete, points = defaultdict(Counter), defaultdict(Counter)
    for (fam,pair), arms in sorted(outcomes.items()):
        complete[fam]["n"]+=1
        for arm,wins in arms.items():
            assert len(wins)==16
            complete[fam][arm]+=int(all(wins))
            points[pair][arm]+=sum(wins)
    rng = random.Random(6050)
    effects = {}
    for arm in ("labels","reverse"):
        d = [x[arm]-x["sentence"] for x in points.values()]
        samples = sorted(sum(rng.choices(d,k=len(d))) for _ in range(5000))
        effects[arm] = [k/(32*len(d)) for k in (sum(d),samples[124],samples[4875])]
    return dict(cells={f"{a}-{k}":v for (a,k),v in counts.items()},complete=dict(complete),
                reversal=flip,effects=effects)
