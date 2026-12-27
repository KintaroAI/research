"""Rescore Column 23 by filtering episodes and counting labels directly on raw patches."""

from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random
import sys


ORDERS = sorted("".join(p) for p in permutations("ABCDEF"))
TEMPORAL = sorted(a+b for a in "ABCDEF" for b in "ABCDEF" if a < b)
SPATIAL = list(combinations(range(6), 2))


def require(cond, what):
    if not cond:
        raise ValueError(what)


def side(s, cue):
    return int(s.index(cue[0]) > s.index(cue[1]))


def target(order, bits, hidden):
    if side(order, "AB"):
        return int(not all(bits[2:4]))
    return int(bits[0] and bits[-1 if hidden else 1])


def regenerate(seed, hidden, saved):
    rng = Random(seed)
    bins = defaultdict(list)
    for p in ORDERS:
        bins[side(p, "AB"), side(p, "EF")].append(p)
    require(len(saved) == 1792 and all(len(v) == 180 for v in bins.values()), "Scene dimensions")
    rows = []
    for i, line in enumerate(saved):
        order = line[:6]
        gaps, bits, answer = list(map(int, line[6:11])), tuple(map(int, line[11:18])), int(line[18:])
        if i < 1280:
            first = rng.randint(0, 1)
            second = first if rng.randint(0, 7) else 1-first
            choices = bins[first, second]
        else:
            choices = ORDERS
        require(order == choices[rng.randrange(len(choices))], "Permutation mismatch")
        require(gaps == [rng.randint(0, 4) for _ in range(5)], "Gap mismatch")
        require(bits == tuple(rng.randint(0, 1) for _ in range(7)), "Input mismatch")
        require(answer == target(order, bits, hidden), "Target mismatch")
        rows.append((order, bits[:6], answer))
    return rows[:1024], rows[1024:1280], rows[1280:]


def independent_channel(fit, axes):
    # Encounter order determines the serialized symbol IDs only.
    buckets = defaultdict(Counter)
    for x, y in fit:
        patch = tuple(x[i] for i in axes)
        buckets[patch][y] += 1
    require(len(buckets) == 2**len(axes), "Missing pattern")
    diffs = [labels[1]-labels[0] for labels in buckets.values()]
    pooled = sum(diffs)
    raw = {}
    for p, labels in buckets.items():
        raw[p] = int(labels[1] > labels[0] or (labels[1] == labels[0] and pooled > 0))
    state = dict(axes=list(axes), symbols=[list(buckets).index(p) for p in sorted(buckets)],
                 votes=diffs, pooled=pooled, fallback=int(pooled > 0), table=list(raw.values()))

    def read(x):
        return raw[tuple(x[i] for i in axes)]

    return state, read


def bank(fit, rank, serialized, summary, compare_single):
    models, singles, signals, functions = [], [], [], []
    reduced = [independent_channel(fit, (i,)) for i in range(6)] if compare_single else []
    for pair in SPATIAL:
        state, predict = independent_channel(fit, pair)
        models.append(state)
        functions.append(predict)
        signals.append("".join("1" if predict(x) == y else "0" for x, y in rank))
        if compare_single:
            singles.append([reduced[k][0] for k in pair])
    require(serialized == dict(models=models, projections=singles, rewards=signals),
            "Counts, dictionary or correctness stream changed")
    scores = [sum(map(int, x)) for x in signals]
    tied = [i for i in range(15) if scores[i] == max(scores)]
    k = min(tied)
    require(summary == dict(trials=len(rank), scores=scores, tied=tied, winner=models[k],
                            projections=singles[k] if compare_single else []), "Pair competition")
    return dict(axes=SPATIAL[k], raw=functions[k],
                one=[reduced[j][1] for j in SPATIAL[k]] if compare_single else [],
                constant=models[k]["fallback"], wins=scores[k])


def nominate(fit, rank, summary, audit):
    control = bank([v[1:] for v in fit], [v[1:] for v in rank], audit["pooled"], summary["pooled"], False)
    winners = {}
    scores = {}
    for comparison in TEMPORAL:
        wins = []
        for i in (0, 1):
            training = [v[1:] for v in fit if side(v[0], comparison) == i]
            held = [v[1:] for v in rank if side(v[0], comparison) == i]
            wins.append(bank(training, held, audit["banks"][comparison][i],
                             summary["banks"][comparison][i], True))
        winners[comparison] = wins
        scores[comparison] = sum(x["wins"] for x in wins)
    best = sorted(c for c, value in scores.items() if value == max(scores.values()))
    require(summary["scores"] == list(scores.values()) and summary["tied"] == best and
            summary["cue"] == best[0], "Temporal competition")
    return best[0], winners[best[0]], control


def check_validation(episodes, cue, winners, control, trace, gate):
    votes = [[0]*5 for _ in range(2)]
    for (order, x, y), bits in zip(episodes, trace, strict=True):
        i = side(order, cue)
        model = winners[i]
        correct = [int(fn(x) == y) for fn in (model["raw"], *model["one"], control["raw"])]
        require([i, correct] == bits, "Wrong validation outputs")
        for k, v in enumerate([1]+correct):
            votes[i][k] += v
    gain = sum(v[1] for v in votes)-sum(v[4] for v in votes)
    checks = []
    for n, wins, a, b, base in votes:
        complete = wins >= a+4 and wins >= b+4
        checks.append(dict(n=n, pair=wins, left=a, right=b, pooled=base, complete=complete))
    require(gate == dict(gain=gain, split=gain >= 4, branches=checks), "Validation gates")
    return gain >= 4, [c["complete"] for c in checks]


def check_frozen(saved, cue, winners, control, hidden, split, complete, reported):
    width = 6+int(hidden)
    cells = [tuple(map(int, format(i, f"0{width}b"))) for i in range(2**width)]
    require(set(saved) == set(ORDERS), "Permutation coverage")
    n = 360*len(cells)
    for variant in ("split", "both"):
        kept = [split and (variant == "split" or x) for x in complete]
        counts = [0, 0]
        joint = flips = diff = same_joint = 0
        for order in ORDERS:
            truth = "".join(str(target(order, x, hidden)) for x in cells)
            i = side(order, cue)
            if not split:
                answers = "".join(str(control["raw"](x[:6])) for x in cells)
            elif kept[i]:
                answers = "".join(str(winners[i]["raw"](x[:6])) for x in cells)
            else:
                answers = str(winners[i]["constant"])*len(cells)
            if hidden:
                require(answers[::2] == answers[1::2], "Hidden input leaked")
            require(saved[order]["target"] == truth and saved[order][variant] == answers, "Test predictions")
            counts[side(order, "AB")] += sum(x == y for x, y in zip(answers, truth))
            if order.index("A") == 1+order.index("B"):
                reverse = saved[order.replace("BA", "AB")]
                for u, v, p, q in zip(truth, reverse["target"], answers, reverse[variant], strict=True):
                    if u == v:
                        same_joint += int(p == u and q == v)
                    else:
                        diff += 1
                        flips += p != q
                        joint += int(p == u and q == v)
        require(diff == 4800*(1+hidden), "Wrong swap count")
        pass_ab = (not kept[0] and 4*counts[0] == 3*n if hidden else
                   kept[0] and winners[0]["axes"] == (0, 1) and counts[0] == n)
        pass_ba = kept[1] and winners[1]["axes"] == (2, 3) and counts[1] == n
        passed = cue == "AB" and pass_ab and pass_ba
        expected = dict(counts=counts, n=n, flips=flips, joint=joint, different=diff,
                        keep=kept, passed=passed)
        require(reported[variant] == expected, "Wrong result or decision")
        print(variant, "correct on both adjacent orders when answers differ", joint, "of", diff,
              "and when equal", same_joint, "of", 120*len(cells)-diff)


def verify(path):
    files = ("summary.json", "evidence.json", "comparison.html")
    digests = "".join(f"{sha256((path/k).read_bytes()).hexdigest()}  {k}\n" for k in files)
    require((path/"SHA256SUMS").read_text() == digests, "Checksums")
    payload, raw, html = ((path/k).read_text(encoding="utf-8") for k in files)
    source = Path(__file__).with_name("find_cue.html.in").read_text(encoding="utf-8")
    require(source.count("__RESULTS__") == 1 and source.replace("__RESULTS__", payload.strip()) == html,
            "Different interactive data")
    summary, evidence = json.loads(payload), json.loads(raw)
    runs = summary["runs"]
    require(len(runs) == len(evidence) == 4, "Run count")
    for k, (run, trace) in enumerate(zip(runs, evidence)):
        seed, hidden = k//2, bool(k%2)
        require((run["seed"], run["hidden"]) == (seed, hidden), "Condition")
        fit, rank, test = regenerate(seed, hidden, trace["scenes"])
        cue, winners, control = nominate(fit, rank, run["proposal"], trace)
        split, complete = check_validation(test, cue, winners, control, trace["validation"], run["gate"])
        print("Seed", seed, "hidden" if hidden else "visible", "cue", cue)
        check_frozen(trace["test"], cue, winners, control, hidden, split, complete, run["results"])
        pair = 16*15*1280 + 2*512
        one = 15*15*2*1024 + 2*512
        require(run["messages"] == dict(single=one, pair=pair, returns=one+pair, bits=one+2*pair), "Costs")
    for key in ("both", "split"):
        require(summary["passes"][key] == all(x["results"][key]["passed"] for x in runs), "Overall decision")
    print("Verified 7,168 scenes, 5,460 fitted channels, 552,960 frozen answers, ties, gates and checksums.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]))
