"""F604 independent CPU recount. Use raw F603 histories and logged decisions.

No model or scorer imports. Token widths and logits are observations, checked
for consistency. Exact reproduction of the inference is a separate GPU test.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import math
import random
import sys

PROMPTS = {
    "initial": "Who originally owned the {} before round 1?",
    "middle": "Who owned the {} between rounds? Confirm using both rounds.",
    "current": "Who owns the {} after round 2?",
    "city": "In what city is the original owner of the {} now?"
}
ORDER = ("initial", "conflict", "middle", "current", "missing", "city")


def lines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def depths(journal):
    """Independent immutable AVL insertion. Count comparisons on the final tree."""
    def node(x, left=(), right=()):
        return (1 + max(height(left), height(right)), x, left, right)

    def height(t):
        return t[0] if t else 0

    def rotate(t, left):
        _, k, a, b = t
        _, pivot, c, d = b if left else a
        return node(pivot, node(k, a, c), d) if left else node(pivot, c, node(k, d, b))

    def put(t, key):
        if not t:
            return node(key)
        _, k, a, b = t
        if key < k:
            a = put(a, key)
        else:
            b = put(b, key)
        balance = height(a) - height(b)
        if balance == 2:
            return rotate(node(k, a if key < a[1] else rotate(a, True), b), False)
        if balance == -2:
            return rotate(node(k, a, b if key > b[1] else rotate(b, False)), True)
        return node(k, a, b)

    tree = ()
    for i, (version, stamp, key, *_) in enumerate(journal, 1):
        assert version == 1 and i == stamp
        tree = put(tree, (key, i))

    def count(key, cutoff):
        t, visits = tree, 0
        while t:
            visits += 1
            if t[1] == (key, cutoff):
                break
            t = t[2 if (key, cutoff) < t[1] else 3]
        return visits
    return count


def trial(i, row, src, book, count):
    kind = ORDER[i % 6]
    box = i // 6 % 2
    lookup = {"missing":"current", "conflict":"initial"}.get(kind, kind)
    q = src["questions"][4*box + list(PROMPTS).index(lookup)]
    at = src["base"] + (16 if kind == "conflict" else 12)
    day, item = src["activity"], q["item"]
    valid = kind in PROMPTS
    gold = q["gold"] if valid else "Unknown"
    for key in ("activity", "pair", "family"):
        assert src[key] == row[key]
    assert (row["kind"], row["item"], row["at"], row["gold"]) == (kind, item, at, gold)
    assert row["question"] == PROMPTS[lookup].format(item)
    if valid:
        assert row["scripted"] == q["arms"]["record"]["answer"]

    def read(*parts):
        address = [day, *parts]
        seen = [(s, v) for _, s, k, v, *_ in book if s <= at and k == address]
        if not seen or (kind == "missing" and parts[0] == "transfer" and parts[-1] == "2"):
            status, ids, values = "missing", [], []
        elif parts[0] == "transfer" and len(seen) > 1 and seen[-1][1] != seen[-2][1]:
            status, ids, values = "conflict", [a[0] for a in seen[-2:]], []
        else:
            status, ids, values = "ok", [seen[-1][0]], seen[-1][1]
        return dict(key=address, at=at, status=status, stamps=ids, value=values,
                    visits=count(address, at))

    start = read("contains", item)
    color, = start["value"]
    rounds = [read("transfer", color, str(t)) for t in (1, 2)]
    required = [start]
    if lookup != "current":
        required.append(rounds[0])
    if lookup in ("middle", "current"):
        required.append(rounds[1])
    if lookup == "city":
        required.append(read("visit", src["questions"][4*box]["gold"]))
    assert required == row["oracle"]
    assert required[-1]["status"] == ("ok" if valid else kind)
    assert row["required"] == [s for h in required for s in h["stamps"]]
    if valid:
        assert row["required"] == q["path"]

    trace = [start]
    menu = ["finish", "transfer 1", "transfer 2"]
    decisions = row["choices"]
    assert 1 <= len(decisions) <= 2
    for t, step in enumerate(decisions):
        labels = menu.copy()
        public = sha256(f"{day}\n{item}".encode()).hexdigest()
        random.Random(604 + 2*int(public[:8],16) + t).shuffle(labels)
        scores = step["scores"]
        assert labels == step["options"] and len(scores) == len(labels)
        assert all(map(math.isfinite, scores))
        leaders = [n for n, z in enumerate(scores) if z >= max(scores)]
        tied = len(leaders) > 1
        letter = "" if tied else chr(65 + leaders[0])
        move = None if tied else labels[leaders[0]]
        assert step["letter"] == letter and step["action"] == move
        if step["raw"] in "ABCDEFGH"[:len(labels)] and len(step["raw"]) == 1:
            assert step["raw"] == letter
        if tied or move == "finish":
            assert len(decisions) == t+1
            break
        menu.remove(move)
        if move.startswith("transfer"):
            hit = rounds[int(move[-1])-1]
            menu += ["visit "+v for v in dict.fromkeys(hit["value"]) if v]
        else:
            hit = read("visit", move[6:])
        trace.append(hit)
    else:
        assert len(decisions) == 2
    assert trace == row["trace"]
    has = all(h in trace for h in required)
    hit = row["selected"]["answer"] == gold
    passed = has and hit and not tied
    supplied = row["supplied"]["answer"] == gold
    return Counter(
        n=1, strict=passed, answer=hit, exact=has and len(trace)==len(required), sufficient=has,
        invalid=tied, lucky=hit and not passed, fixed=supplied and not passed, harm=passed and not supplied,
        misread=has and not hit, miss=not has, early=not has and move=="finish",
        unknown=row["selected"]["answer"]=="Unknown", scripted=valid and row["scripted"]==gold,
        supplied=supplied, off=row["off"]["answer"]==gold, lookups=len(trace),
        visits=sum(h["visits"] for h in trace), decisions=len(decisions),
        constrained=sum(a["raw"] != a["letter"] for a in decisions),
        positions=sum(a["width"] for a in decisions)+row["selected"]["width"],
        oracle_positions=row["supplied"]["width"], off_positions=row["off"]["width"])


def corrupt(args):
    row = args[1]
    for obj, key, bad in [(row,"gold","invalid"), (row,"required",[]),
                          (row["trace"][0],"at",row["at"]+1), (row["trace"][0],"stamps",[0]),
                          (row["oracle"][-1],"status","invalid"),
                          (row["choices"][0],"action","bad"), (row["choices"][0],"options",[])]:
        original, obj[key] = obj[key], bad
        try:
            trial(*args)
        except AssertionError:
            pass
        else:
            raise ValueError("accepted damaged "+key)
        finally:
            obj[key] = original


def audit(src, out, pairs):
    journal = lines(src/"journal.jsonl")
    count = depths(journal)
    histories, rows = lines(src/"rows.jsonl"), lines(out/"rows.jsonl")
    assert len(histories) == 4*pairs and len(journal) == 64*pairs and len(rows) == 48*pairs
    cells, complete = defaultdict(Counter), defaultdict(Counter)
    results, by_pair = defaultdict(list), [Counter() for _ in range(pairs)]
    words = {}
    for i, row in enumerate(rows):
        day = i//12
        family, pair = ("original", "novel")[day//2%2], day//4
        assert row["pair"] == pair and row["family"] == family
        for arm in ("selected", "supplied", "off"):
            v = row[arm]
            high, low = v["logits"]
            assert math.isfinite(high) and math.isfinite(low) and high >= low
            assert len(set(v["ids"])) == 2
            if high == low:
                assert v["answer"] == ""
            else:
                assert words.setdefault(v["ids"][0],v["answer"]) == v["answer"]
        assert all(type(v["width"]) is int and v["width"] > 0
                   for v in row["choices"]+[row[k] for k in ("selected", "supplied", "off")])
        args = (i, row, histories[day], journal[16*day:16*day+16], count)
        m = trial(*args)
        if row["kind"] in ("missing","conflict"):
            other = rows[i-1]
            assert row["question"] == other["question"]
            for field in ("options","action"):
                assert row["choices"][0][field] == other["choices"][0][field]
            for field in ("key","status","value","stamps"):
                assert row["trace"][0][field] == other["trace"][0][field]
        if i < 6:
            corrupt(args)
        kind = row["kind"]
        group = "valid" if kind in PROMPTS else "adverse"
        for key in (kind, group, family+"-"+kind):
            cells[key].update(m)
        if group == "valid":
            by_pair[pair].update(m)
            results[family,pair].append(m)
    for (family,_), group in results.items():
        assert len(group)==16
        complete[family]["n"] += 1
        for metric in ("answer","strict","sufficient","supplied","scripted","off"):
            complete[family][metric] += all(g[metric] for g in group)
    rng = random.Random(6040)
    deltas = {}
    for key in ("strict-supplied","answer-off","strict-scripted"):
        a,b = key.split("-")
        diff = [x[a]-x[b] for x in by_pair]
        draws = sorted(sum(rng.choices(diff,k=pairs)) for _ in range(5000))
        deltas[key] = [x/(pairs*32) for x in (sum(diff),draws[124],draws[4875])]
    observed = json.loads((out/"scores.json").read_text())
    assert {k:dict(v) for k,v in cells.items()} == observed["cells"]
    assert {k:dict(v) for k,v in complete.items()} == observed["complete"]
    assert deltas == observed["deltas"]
    valid, adverse = cells["valid"], cells["adverse"]
    print(out.name, len(rows), "trials,", valid["strict"], "strict valid,",
          valid["decisions"]+adverse["decisions"]+3*len(rows), "logical prompts,",
          valid["lookups"]+adverse["lookups"], "policy reads, scores and intervals matched,",
          "42 corruptions rejected")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    src, out = map(Path,sys.argv[1:])
    for split, n in [("pilot",8),("run",64)]:
        audit(src/split, out/split, n)
