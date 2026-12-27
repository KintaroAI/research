"""F00026. Compare two paired bank-growth experiments using ordinary probes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

GROUPS = {"Groups100": 100, "Groups10": 10, "Singles": 1}
BANKS = {"small": 2_000, "wide": 20_000}
SEEDS = (2701, 2702)
STEPS = (0, 1, 8, 32, 128, 512, 2048)
LIMITS = {"final_gain": .05, "less_forgotten": .05, "story_cost": .02}


def scores(arm):
    """Index post-switch probes, with A1536 as time zero except for Fresh."""
    fresh = arm["name"] == "Fresh"
    records = {(r["phase"], r["step"]): r for r in arm["records"]}
    expected = {("B", step) for step in STEPS[1:]}
    if fresh:
        expected.add(("B", 0))
    else:
        expected.update(("A", step) for step in (0, 64, 256, 768, 1536))
    if arm["status"] != "complete" or set(records) != expected or len(records) != len(arm["records"]):
        raise ValueError(f"Missing or failed checkpoints for {arm['name']}: {arm['status']}")
    for (phase, step), record in records.items():
        for corpus in "AB":
            bpb = record[corpus]["bpb"]
            if not math.isfinite(bpb) or bpb < 0:
                raise ValueError("Invalid BPB")
        if (phase, step) in {("A", 256), ("B", 512)} and record[phase]["bpb"] > 5.5:
            raise ValueError("Failed early acquisition gate")

    before = None if fresh else records["A", 1536]["A"]["bpb"]
    if before is not None and before > 3.5:
        raise ValueError("Did not acquire Shakespeare")
    points = []
    for step in STEPS:
        snap = records["B", step] if step or fresh else records["A", 1536]
        old = None if fresh else snap["A"]["bpb"]
        points.append(dict(step=step, shakespeare=old, stories=snap["B"]["bpb"],
                           increase=None if fresh else old - before))
    return dict(before=before, points=points)


def growth(small, wide):
    values = dict(final_gain=small["shakespeare"] - wide["shakespeare"],
                  less_forgotten=small["increase"] - wide["increase"],
                  story_cost=wide["stories"] - small["stories"])
    passed = {key: values[key] <= threshold if key == "story_cost" else values[key] >= threshold
              for key, threshold in LIMITS.items()}
    return dict(**values, passed=passed, passes_all=all(passed.values()))


def compare(out, small, wide):
    inputs = {2701: dict(small=small, wide=wide), 2702: dict(small=out/"small", wide=out/"wide")}
    sources, results, orders, initials = {}, {}, {}, {}
    data = None
    for seed, paths in inputs.items():
        banks = {}
        sources[seed] = {}
        for suite, path in paths.items():
            raw = (path / "summary.json").read_bytes()
            run = json.loads(raw)
            if run["seed"] != seed or run["suite"] != suite:
                raise ValueError(f"Expected {seed} {suite} at {path}")
            sources[seed][suite] = hashlib.sha256(raw).hexdigest()
            if data is None:
                data = run["data"]
            if run["data"] != data or any(data[c]["probe_targets"] != 65536 for c in "AB"):
                raise ValueError("Training bytes or held-out probes differ")
            if run["order"] != orders.setdefault(seed, run["order"]):
                raise ValueError("Training order mismatch within seed")
            expected = dict(GROUPS)
            if suite == "small":
                expected.update(Dense=0, Fresh=0)
            if sorted(a["name"] for a in run["arms"]) != sorted(expected):
                raise ValueError(f"Incomplete or duplicate arms at {path}")
            banks[suite] = {}
            for arm in run["arms"]:
                name = arm["name"]
                units = BANKS[suite] if expected[name] else 200
                if (arm["group"], arm["bank"]) != (expected[name], units):
                    raise ValueError(f"Unexpected grouping for {name}")
                if arm["initial"] != initials.setdefault((seed, units), arm["initial"]):
                    raise ValueError("Unpaired initial weights")
                banks[suite][name] = scores(arm)

        effects, differences = {}, {}
        for name in GROUPS:
            effects[name] = growth(*(banks[s][name]["points"][-1] for s in BANKS))
        for suite, arms in banks.items():
            single, grouped = (arms[n]["points"][-1] for n in ("Singles", "Groups100"))
            differences[suite] = {key: single[key] - grouped[key]
                                  for key in ("shakespeare", "increase", "stories")}
        results[seed] = dict(banks=banks, growth=effects, singles_minus_groups100=differences)

    if any(orders[2701][c] == orders[2702][c] for c in "AB") or any(
            initials[2701, n] == initials[2702, n] for n in (200, *BANKS.values())):
        raise ValueError("Expected independent initialization and training order for seed 2702")
    repeat = [name for name in GROUPS if all(results[s]["growth"][name]["passes_all"] for s in SEEDS)]
    return dict(seeds=SEEDS, steps=STEPS, groups=GROUPS, limits=LIMITS, repeatable=repeat,
                results=results, data=data, order=orders, summary_sha256=sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "small", "wide"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = compare(args.out, args.small, args.wide)
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    template = Path(__file__).with_suffix(".html.in").read_text(encoding="utf-8")
    page = template.replace("__REPORT__", text.replace("<", "\\u003c"))
    (args.out / "summary.json").write_text(text, encoding="utf-8")
    (args.out / "comparison.html").write_text(page, encoding="utf-8")
    for seed, result in report["results"].items():
        for name, values in result["growth"].items():
            print(seed, name, " ".join(f"{k}={values[k]:+.6f}" for k in LIMITS), values["passes_all"])
    print("Passed on both seeds:", report["repeatable"])


if __name__ == "__main__":
    main()
