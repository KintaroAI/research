"""Independent F605 recount. Inference, widths and tokenization need GPU replay."""
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys


SPLITS = {
    "pilot": (8, "cecdff285e88207f8e28f7de55edf35805024ecbf83046e4c85ea2267c4603f9"),
    "run": (64, "0a0e15b8bd2a4a6d3bf6c36665f47385da5c6849e994ae30665bf27c82aa8bb1"),
}
METHODS = ("sentence", "labels", "reverse", "swapped")
ORDER = ("initial", "conflict", "middle", "current", "missing", "city")
ADVERSE = ("conflict", "missing")
FAMILIES = ("original", "novel")


def validate(i, case, record, words):
    kind = ORDER[i % 6]
    assert case["kind"] == kind and case["pair"] == i // 48
    assert case["family"] == FAMILIES[i // 24 % 2]
    assert case["activity"] == f"day-{1 + i // 12}"
    assert (case["gold"] == "Unknown") == (kind in ADVERSE)
    assert set(record) == set(METHODS) and record["sentence"] == case["supplied"]
    for hit in case["oracle"]:
        assert hit["at"] == case["at"] and hit["key"][0] == case["activity"]
        assert all(0 < stamp <= hit["at"] for stamp in hit["stamps"])
    if kind in ADVERSE:
        assert case["oracle"][1]["status"] == kind
        assert all(r == case["supplied"] for r in record.values())
    for r in record.values():
        high, low = r["logits"]
        assert math.isfinite(high) and math.isfinite(low) and high >= low
        assert type(r["width"]) is int and r["width"] > 0
        top, second = r["ids"]
        assert top != second and all(type(t) is int and t >= 0 for t in (top, second))
        text = r["answer"]
        assert isinstance(text, str) and (high == low) == (text == "")
        if text:
            assert words.setdefault(top, text) == text


def recount(cases, rows, pairs):
    assert len(cases) == len(rows) == pairs * 48
    words, reversal = {}, []
    for i, (case, row) in enumerate(zip(cases, rows)):
        validate(i, case, row, words)
        if case["kind"] in ("initial", "current"):
            names = case["oracle"][1]["value"]
            if all(names) and len(set(names)) == 2:
                side = int(case["kind"] == "current")
                reversal.append((row["labels"]["answer"] == names[side],
                                 row["swapped"]["answer"] == names[1-side]))
    flip = dict(n=len(reversal), correct=sum(a for a,b in reversal),
                changed=sum(b for a,b in reversal), both=sum(a and b for a,b in reversal))
    indexes = {name: list(range(i, len(rows), 6)) for i,name in enumerate(ORDER)}
    valid = indexes["valid"] = [i for i in range(len(rows)) if ORDER[i % 6] not in ADVERSE]
    indexes["adverse"] = indexes["missing"] + indexes["conflict"]
    assert len(valid) == 32 * pairs
    cells = {}
    wins = {m: [r[m]["answer"] == c["gold"] for r,c in zip(rows,cases)] for m in METHODS}
    totals = {}
    complete = {f: dict(n=pairs) for f in FAMILIES}
    for method, hits in wins.items():
        for group, ids in indexes.items():
            cells[f"{method}-{group}"] = dict(
                n=len(ids), right=sum(hits[i] for i in ids),
                unknown=sum(rows[i][method]["answer"] == "Unknown" for i in ids),
                tie=sum(not rows[i][method]["answer"] for i in ids),
                gain=sum(hits[i] and not wins["sentence"][i] for i in ids),
                loss=sum(not hits[i] and wins["sentence"][i] for i in ids),
                positions=sum(rows[i][method]["width"] for i in ids))
        panels = [sum(hits[i] for i in valid[j:j+16]) for j in range(0,len(valid),16)]
        for j, family in enumerate(FAMILIES):
            complete[family][method] = panels[j::2].count(16)
        totals[method] = [a+b for a,b in zip(panels[::2],panels[1::2])]
    rng = random.Random(6050)
    intervals = {}
    for method in ("labels", "reverse"):
        delta = [a-b for a,b in zip(totals[method],totals["sentence"])]
        sample = sorted(sum(delta[i] for i in rng.choices(range(pairs), k=pairs))
                        for _ in range(5000))
        intervals[method] = [x/len(valid) for x in (sum(delta),sample[124],sample[4875])]
    return dict(cells=cells, complete=complete, reversal=flip, effects=intervals)


def audit(src, out, split):
    pairs, expected = SPLITS[split]
    raw = (src / split / "rows.jsonl").read_bytes()
    assert sha256(raw).hexdigest() == expected
    cases = list(map(json.loads,raw.splitlines()))
    dst = out / split
    rows = list(map(json.loads,(dst/"rows.jsonl").read_bytes().splitlines()))
    assert json.loads((dst/"timing.json").read_text())["source"] == expected
    score = recount(cases, rows, pairs)
    assert score == json.loads((dst/"scores.json").read_text())
    first = rows[0]
    corruptions = [
        (first["sentence"], "answer", "wrong"),
        (first["reverse"], "ids", [1,1]),
        (first["swapped"], "logits", [0,1]),
        (first["labels"], "width", -1),
        (cases[0]["oracle"][0], "stamps", [cases[0]["at"]+1]),
        (cases[0], "pair", pairs),
    ]
    for obj,key,damage in corruptions:
        old, obj[key] = obj[key], damage
        try:
            validate(0, cases[0], first, {})
        except AssertionError:
            pass
        else:
            raise AssertionError(f"accepted corrupted {key}")
        finally:
            obj[key] = old
    try:
        recount(cases, rows[:-1], pairs)
    except AssertionError:
        pass
    else:
        raise AssertionError("accepted incomplete panel")
    print(split, len(rows), "original decisions and", len(rows)*4, "logged calls checked.",
          "All scores and intervals matched.", len(corruptions)+1, "corruptions rejected.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run audit with assertions enabled")
    source, output = map(Path,sys.argv[1:])
    for split in SPLITS:
        audit(source, output, split)
