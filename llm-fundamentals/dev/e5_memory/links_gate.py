"""Qualify the linked-title intervention without evaluating it on MuSiQue."""
from collections import Counter
from pathlib import Path
import random
import sys

from memory_eval import musique, probes, metrics, example

from .audit import log, require
from .campaign import Setup, verify
from .flat import Flat, cache
from .inputs import damaged
from .links import choose, prepare
from .model import digest

HASH = dict(cache="0ce282ae8a0500238fc17d068711587fc43765954eef557ecbed5a41317732ee",
            flat="c86082f32c4ec2f9fa29730c630ddcd05513b57f939a836917672dc148da15e3",
            raw="15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b")


def inputs(vectors, flat, sources):
    path = sources/"musique"/"musique_ans_v1.0_dev.jsonl"
    require(HASH == dict(cache=digest(vectors/"meta.json"), flat=digest(flat),
                         raw=digest(path)), "changed source or encoder")
    return path


def build(bank, records):
    system = Flat(bank)
    for record in records:
        system.observe(record)
    system.flush()
    return system


def replay(bank, path, flat, gate):
    counts, totals = Counter(), Counter()
    original = [v for v in log(flat) if v["dataset"] == "musique"]
    for case, row in zip(musique.load(path), original, strict=True):
        q, = case.queries
        gold = list(q.support)
        group = len(gold)
        system = build(bank, case.records)
        test = system.ask(q.text, 4)
        score = metrics.score(q, test["ranking"], {})
        require(case.id == row["case"] and q.at == row["at"] == len(case.records)
                and row["support"] == gold and test["reads"] == row["reads"]
                and row["ranking"] == test["ranking"] and score == row["scores"], case.id)
        require(metrics.score(q, gold, {})["all"] and
                not metrics.score(q, gold[1:], {})["all"], "support deletion")
        counts[group] += 1
        totals[group] += score["all"]
        totals.update(any=score["any"], addresses=q.at, other=q.at-1, windows=test["reads"])
    require(counts == {2:1252, 3:760, 4:405} and
            totals == {2:524, 3:104, 4:5, "any":2273, "addresses":48315,
                       "other":45898, "windows":48320}, "published totals")
    for n, label in enumerate(("two","three","four"), 2):
        for metric in ("published_order","complete_drop"):
            gate.passed(metric, label, counts[n])
    for group, key in zip(("all","windows","other"), ("addresses","windows","other")):
        gate.passed("addresses", group, totals[key])
    gate.passed("known", "all", len(original))


def swap(gate):
    rng = random.Random(626)
    for reverse in (False, True):
        for _ in range(128):
            names = ["name" + str(n) for n in rng.sample(range(10000), 13)]
            order = list(range(1,14))
            rng.shuffle(order)
            if reverse:
                order.reverse()
            anchor = order[0]
            x, y = rng.sample(order[4:], 2)
            old = None
            for goal, other in ((x,y),(y,x)):
                records = [t+"\nA record" for t in names]
                records[anchor-1] = names[anchor-1]+"\nVisit "+names[goal-1]+"."
                result = choose(prepare(records), "Where next?", order)
                ranks = result["ranking"]
                a, b = ranks["Link"], ranks["Shift"]
                require(a == [anchor, goal, *order[1:3]] and other not in a
                        and ranks["Question"] == ranks["Flat"] == order[:4], "exclusive switch")
                require(a[0]==b[0] and a[2:]==b[2:] and b[1] in order[4:]
                        and b[1] != goal, "damaged promotion")
                if old:
                    require(set(old)^set(a)=={x,y}, "wrong intervention")
                old = a
        gate.passed("swap", "reverse" if reverse else "forward", 128)
    gate.passed("preserve", "paired", 512)


def unchanged(records, text, order):
    event = choose(prepare(records, titled=False), text, order)
    require(not event["eligible"] and all(r == order[:4] for r in event["ranking"].values()),
            "title-free fallback")
    return event["ranking"]["Link"]


def controls(bank, sources, gate):
    exact, dense = 0, 0
    for size in (16, 256, 4096):
        case, = probes.build("mqar",size,610)
        for q in case.queries:
            records = case.records[:q.at]
            first = [i for i,r in enumerate(records,1) if r.split()[0] == q.text]
            rest = [i for i in range(1,q.at+1) if i not in first]
            e5 = build(bank, records).ask(q.text,4)["ranking"]
            def copied(order):
                hits = unchanged(records, q.text, order)
                answer = example.answer(q.text, [(i,records[i-1]) for i in hits])
                return metrics.score(q,hits,answer)["em_all"]
            exact += copied(first + rest)
            dense += copied(e5)
    require((exact,dense) == (24,20), (exact,dense))
    gate.passed("literal", "mqar", exact)
    results = {16:[0,0], 256:[0,0]}
    n = 0
    for case, other in damaged(sources):
        q, = case.queries
        sys = build(bank, case.records)
        for j, text in enumerate((q.text, other)):
            ranking = sys.ask(text,4)["ranking"]
            reply = unchanged(case.records, text, ranking)
            results[q.at][j] += int(q.support[0] in reply)
        n += 1
    require(n == 116 and results == {16:[16,1], 256:[5,0]}, results)
    gate.passed("literal", "rotated", n)
    return dict(exact=exact, e5=dense, fixed=results)


def run(task, vectors, flat, sources, out, spec):
    path = inputs(vectors, flat, sources)
    if task == "verify":
        require(verify(out, spec)["inputs"] == HASH, "changed inputs")
        return
    require(task == "check", task)
    out.mkdir(exist_ok=True, parents=True)
    gate = Setup(out, spec)
    bank = cache(str(vectors))
    replay(bank, path, flat, gate)
    swap(gate)
    details = controls(bank, sources, gate)
    gate.finish(inputs=HASH, title_free=details)


if __name__ == "__main__":
    run(sys.argv[1], *map(Path,sys.argv[2:]))
