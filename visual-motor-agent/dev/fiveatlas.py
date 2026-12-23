"""Task 00402. Compare open readings and actual assignments across vm-00367–386."""
import argparse
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

MODELS = ("First", "Second", "Third", "Fourth", "Fifth")
FIELDS = ("A", "D", "joint", "Discs", "poison")
WORLDS = ("A", "D", "Discs")
METHODS = {
    367: "A first", 368: "D first", 369: "Alarm on unexpected error",
    370: "240k Discs visit", 371: "Five different checkpoints",
    372: "Every tick", 373: "Every tick", 374: "Alarm over 240k Discs ticks",
    375: "Pause after a switch", 376: "Pause after high loss",
    377: "One update per decision", 378: "Random, every tick",
    379: "Pause after high loss", 381: "One update per decision",
    382: "Update eight ticks later", 383: "One update per decision",
    384: "Random, one update per decision", 385: "One update every eight ticks",
    386: "Prefer unused challengers",
}
STREAMS = {324: (309, "stream.npz"), 321: (306, "stream.npz"), 395: (380, "stream/stream.npz")}
GROUPS = {367: ("Greedy", "Quarter"), 369: ("Quarter", "Alarm"), 374: ("Quarter", "Ten"),
          378: ("Shuffle", "Hold"), 380: ("Quarter", "Cool"), 384: ("Shuffle", "Hold"),
          386: ("Fresh", "Half")}


def require(test, message):
    if not test:
        raise ValueError(message)


class Source:
    """Read only data covered by the release manifest. Never read weights or held-out data."""
    def __init__(self, base):
        self.base = Path(base)
        self.loaded = {}
        self.inputs = {}

    def directory(self, n):
        return self.base / f"exp_{n:05}"

    def read(self, n, filename):
        folder = self.directory(n)
        if n not in self.loaded:
            raw = (folder/"SHA256RESULT").read_bytes()
            rows = [r.split("  ", 1) for r in raw.decode().splitlines()]
            self.loaded[n] = {k:v for v,k in rows}
            require(len(rows) == len(self.loaded[n]), "Duplicate result filename")
        expected = self.loaded[n][filename]
        raw = (folder/filename).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == expected, f"Invalid archived input {n}/{filename}")
        self.inputs[f"exp_{n:05}/{filename}"] = expected
        return raw


def values(row):
    scores = [row["pct"][k] for k in FIELDS]
    require(all(math.isfinite(x) and 0 <= x <= 100 for x in scores), "Invalid percentage")
    return scores


def triples(distinct, models):
    pairs, food = distinct["pairs"], distinct["food"]
    require(food == [i for i,r in enumerate(models) if r[3] >= 45], "Wrong eligible motion models")
    for a, d in pairs:
        require(a != d and min(a,d) >= 0 and max(a,d) < 5 and models[a][0] >= 80
                and models[d][1] >= 80, "Unqualified letter specialist")
    # Pairwise joint eligibility came from the original pixel-level audit.
    eligible = {(a,d,f) for a,d in pairs for f in food if f != a and f != d}
    require(bool(eligible) == distinct["all_three"], "Incorrect distinct-model flag")
    return eligible


def readings(arm, late, saves):
    require(sorted(int(t) for t in arm["rows"]) == list(saves), "Unexpected checkpoints")
    require(late in saves, "Missing acquisition deadline")
    fixed, keep = [], set(range(5))
    rows, old, failed, good = [], [], [], []
    for t in saves:
        row = arm["rows"][str(t)]
        auto = values(row["Auto"])
        models = [values(row[k]) for k in MODELS]
        choices = row["Auto"]["choice"]
        selections = [[choices[w][i] for w in WORLDS] for i in range(5)]
        require([sum(x) for x in zip(*selections)] == [896,896,1024]
                and min(map(min, selections)) >= 0, "Open choices are incomplete")
        qualified = triples(arm["distinct"][str(t)], models)
        if t >= late:
            fixed.append(qualified)
        keep &= {i for i,q in enumerate(models) if q[0] >= 80}
        if auto[0] < 80 or auto[3] < 45:
            old.append(t)
        elif auto[1] >= 80 and auto[2] >= 60:
            good.append(t)
        if t >= late and t not in good:
            failed.append(t)
        ok = t not in old and (t < late or (t in good and bool(qualified)))
        rows.append(dict(t=t, auto=auto, models=models, selections=selections,
                         distinct=len(qualified), ok=ok))
    first = good[0] if good else None
    require((old, failed, first, all(fixed)) == (arm["old_failures"], arm["late_failures"],
             arm["first_pass"], arm["all_three"]), "Disagreement with archived thresholds")
    return {"pass": all(r["ok"] for r in rows), "first": first,
            "persistent": sorted(i+1 for i in keep), "trios": len(set.intersection(*fixed)),
            "scores": rows}


def visits(labels, ends, suppliers, writers):
    """Group only completed 24-to-8 forecasts fully contained in one visit."""
    require(np.isin(labels, [0,1,2]).all(), "Unknown world")
    runs = np.r_[0, np.cumsum(np.diff(labels) != 0)]
    starts = np.r_[0, 1+np.flatnonzero(np.diff(labels))]
    members = [[] for _ in starts]
    for i, t in enumerate(ends):
        if runs[t-31] == runs[t]:
            members[runs[t]].append(i)
    result = {}
    for k, world in enumerate(("D","Discs","A")):
        groups = [members[j] for j in np.flatnonzero(labels[starts] == k)]
        keep = [g for g in groups if g]
        sole = [int(suppliers[g[0]]) for g in keep if np.all(suppliers[g] == suppliers[g[0]])]
        result[world] = dict(total=len(groups), eligible=len(keep), mixed=len(keep)-len(sole),
                             single=np.bincount(sole, minlength=5).tolist(),
                             pairs=sum(len(g)-1 for g in keep),
                             switches=sum(int(np.count_nonzero(np.diff(writers[g]))) for g in keep))
    return result


def forecast_trace(arm, log, labels, stride):
    ends = np.arange(31, len(labels), stride)
    ids, active, updates = (log[k] for k in ("chosen", "active", "writes"))
    require(len(ids) == len(active) == len(ends) and active[0] == 0
            and np.array_equal(active[1:], ids[:-1]), "Forecast supplier is not causal")
    require(len(updates) == len(labels)-31 and int(updates.max()) <= 5
            and np.bincount(updates, minlength=6).tolist() == arm["updates"], "Wrong update totals")
    require(np.all((updates == 5) | (updates == np.repeat(ids, stride)[:len(updates)])),
            "Writer and decision disagree")
    boundaries = np.r_[0, np.cumsum(np.diff(labels) != 0)]
    within = int(np.count_nonzero((np.diff(ids) != 0) & (np.diff(boundaries[ends]) == 0)))
    require(within == arm["within"] and boundaries[-1] == arm["changes"], "Wrong change count")
    stats = [arm["by_world"][w] for w in WORLDS]
    return dict(trace="".join("DMA"[int(i)] for i in labels[ends]), clips=sequence(active),
                visits=visits(labels, ends, active, ids),
                within=within, changes=int(boundaries[-1]), updates=int((updates < 5).sum()),
                pure=[100*r["hits"]/r["cells"] for r in stats[:2]],
                mse=[r["mse"]*1000 for r in stats], copy=[r["copy_mse"]*1000 for r in stats])


def sequence(indices):
    require(indices.ndim == 1 and 0 <= indices.min() <= indices.max() < 5, "Invalid model ID")
    return "".join(str(int(k)+1) for k in indices)


def extract(source, n):
    data = json.loads(source.read(n, "summary.json"))
    live = "stride" in data
    seed = data.get("seed", 1)
    end, stride = data["end"], data.get("stride", 500)
    late = 24000 if live or n == 368 else 48000
    if live:
        with np.load(BytesIO(source.read(*STREAMS[seed]))) as z:
            labels = z["labels"]
        require(len(labels) == end == 48000, "Incorrect live recording")
    rows = []
    require(tuple(data["arms"]) == GROUPS.get(n, GROUPS[367]), "Missing policy")
    for name, arm in data["arms"].items():
        method = METHODS[n] if n != 380 else ("Pause after high loss" if name == "Cool" else "Every tick")
        with np.load(BytesIO(source.read(n, f"{name}/training.npz"))) as f:
            ids = f["chosen"]
            if live:
                detail = forecast_trace(arm, f, labels, stride)
            else:
                parts = arm["visits"]
                trace = "".join(("M" if p["world"] == "Discs" else p["world"]) *
                                ((p["end"]-p["start"])//stride) for p in parts)
                require(len(trace) == end//500 and f["losses"].shape == (len(ids), 469, 2),
                        "Episode length mismatch")
                detail = dict(trace=trace, clips=None, pure=None, mse=None, copy=None,
                              changes=sum(a!=b for a,b in zip(trace, trace[1:])),
                              within=sum(p["switches"] for p in parts), updates=len(ids)*469)
        changes = np.diff(ids) != 0
        require(len(detail["trace"]) == len(ids) and changes.sum() == arm["switches"],
                "Incorrect assignments")
        rows.append(dict(n=n, arm=name, method=method, end=end, seed=seed, live=live,
                         late=late, stride=stride, switches=arm["switches"], writers=sequence(ids),
                         **detail, **readings(arm, late, data["saves"])))
    return rows


def collect(base, out):
    source = Source(base)
    records = [record for n in range(367,387) for record in extract(source, n)]
    summary = dict(arms={}, records=records, inputs=source.inputs)
    (out/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=1)+"\n")


def page(records, target):
    raw = Path(__file__).with_suffix(".html").read_text()
    require(raw.count("__FIVE_RECORDS__") == 1, "Template needs one JSON slot")
    payload = json.dumps(records, allow_nan=False, separators=(",",":")).replace("<", r"\u003c")
    target.write_text(raw.replace("__FIVE_RECORDS__", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("collect", "media"))
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.stage == "collect":
        collect(args.base, args.out)
    else:
        from fiveatlas_media import render
        records = json.loads((args.out/"summary.json").read_text())["records"]
        page(records, args.out/"comparison.html")
        render(records, args.out)
