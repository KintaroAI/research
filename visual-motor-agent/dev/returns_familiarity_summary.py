"""Task 00212. Summarize paired probes on copies of the two terminal Feedback models."""
import argparse
from decimal import Decimal
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean


LAST = {1: "discs", 2: "court"}
TICKS = (158000, 160000, 198000, 200000, 238000, 240000)
EXPOSURES = ("seen", "unseen")
STEPS = (0, 1, 8, 32, 64)
FIELDS = ("slow_rmse", "live_rmse", "fast_rms", "slow_move", "slow_extra", "fast_extra")
THRESHOLD = 1.10


def require(ok, message):
    if not ok:
        raise ValueError(message)


def numbers(row, fields):
    for key in fields:
        v = row[key]
        require(type(v) in (int, float) and math.isfinite(v) and v >= 0, f"Invalid {key}")


def validate(raw, seed, domain):
    """Index matched probes by exposure and segment, independent of JSON row order."""
    require(raw["seed"] == seed and type(raw["seed"]) is int and raw["domain"] == domain
            and raw["last"] == LAST[seed], "Wrong run or final phase")
    history = raw["history"]
    require(isinstance(history, list) and len(history) == len(TICKS), "Missing phase")
    for i, row in enumerate(history):
        require(type(row["tick"]) is int and row["tick"] == TICKS[i], "Wrong tick")
        numbers(row, ("slow_rms", "fast_rms"))
        require(row["slow_rms"] > 0, "Zero slow RMS")
        if i % 2:
            numbers(row, ("slow_block_move",))
        else:
            require(row["slow_block_move"] is None, "Unexpected block movement")
    require(isinstance(raw["probes"], list) and len(raw["probes"]) == 8, "Expected four pairs")
    probes = {}
    for probe in raw["probes"]:
        j, exposure = probe["segment"], probe["exposure"]
        require(type(j) is int and j in range(4) and exposure in EXPOSURES, "Wrong segment or exposure")
        require((j, exposure) not in probes, "Duplicate probe")
        expected = 118000 - 2000*j if exposure == "seen" else 120000 + 2000*j
        require(type(probe["start"]) is int and probe["start"] == expected, "Wrong segment start")
        rows = probe["timeline"]
        require(isinstance(rows, list) and len(rows) == len(STEPS), "Incomplete timeline")
        for step, row in zip(STEPS, rows):
            require(type(row["step"]) is int and row["step"] == step, "Wrong update index")
            numbers(row, FIELDS)
        require(all(rows[0][field] == 0 for field in ("slow_move", "slow_extra", "fast_extra")),
                "Nonzero initial displacement")
        probes[j, exposure] = rows
    return history, probes


def trajectory(timelines):
    """Average scalar readings over segments. The input already contains vector-difference RMS."""
    result = []
    for i, step in enumerate(STEPS):
        row = {key: fmean(t[i][key] for t in timelines) for key in FIELDS}
        for key in ("slow_rmse", "live_rmse"):
            row[key+"_change"] = row[key] - (result[0][key] if i else row[key])
        result.append(dict(step=step, **row))
    return result


def comparison(seen, unseen):
    def ratio(i, key):
        denominator = seen[i][key]
        # Preserve the inclusive decimal boundary even for means such as 3.3 and 3.
        return float(Decimal(str(unseen[i][key])) / Decimal(str(denominator))) if denominator else None

    error, movement = ratio(0, "slow_rmse"), ratio(-1, "slow_extra")
    return dict(initial_slow_rmse_ratio=error, slow_extra_ratio=movement,
                passes=all(r is not None and r >= THRESHOLD for r in (error, movement)))


def summarize(folder):
    groups, history = {}, {}
    by_visit = {mode: {e: [] for e in EXPOSURES} for mode in ("stay", "switch")}
    for seed, domain in product(LAST, ("court", "discs")):
        label = f"{domain}_s{seed}"
        path = folder / f"{label}.json"
        try:
            states, probes = validate(json.loads(path.read_text()), seed, domain)
            require(history.setdefault(seed, states) == states, "History differs between worlds")
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        visit = "stay" if domain == LAST[seed] else "switch"
        means = {}
        for exposure in EXPOSURES:
            timelines = [probes[j, exposure] for j in range(4)]
            by_visit[visit][exposure].extend(timelines)
            means[exposure] = trajectory(timelines)
        pairs = [dict(segment=j, **comparison(probes[j, "seen"], probes[j, "unseen"])) for j in range(4)]
        groups[label] = dict(seed=seed, domain=domain, visit=visit, pairs=pairs,
                             passing_pairs=sum(p["passes"] for p in pairs),
                             **means, **comparison(**means))
    profiles = {mode: {e: trajectory(rows) for e, rows in subset.items()} for mode, subset in by_visit.items()}
    phases = {}
    for seed, states in history.items():
        first = "court" if seed == 1 else "discs"
        phases[str(seed)] = [dict(row, last=LAST[seed] if i % 2 else first,
                                  fast_to_slow=row["fast_rms"] / row["slow_rms"])
                             for i, row in enumerate(states)]
    passing = sum(g["passes"] for g in groups.values())
    return dict(consistent_novelty=passing == 4, passing_groups=passing, threshold=THRESHOLD,
                groups=groups, by_visit=profiles, history=phases)


def table(headers, rows):
    def fmt(value):
        if value is None:
            return "—"
        return f"{value:.5g}" if isinstance(value, float) else str(value)

    print("| " + " | ".join(headers) + " |")
    print("|" + "---|" * len(headers))
    for row in rows:
        print("| " + " | ".join(map(fmt, row)) + " |")
    print()


def report(result):
    print("# Familiarity and consolidation\n")
    status = "met" if result["consistent_novelty"] else "did not meet"
    print(f"The probes {status} the consistency rule. {result['passing_groups']} of 4 groups "
          "reached 1.10 for both ratios of unseen to seen means.\n")
    print("Error is held-out eight-frame forecast RMSE in grey levels. Extra movement is RMS distance "
          "from the path with zero optimizer displacements. The rule uses initial slow error and slow "
          "extra movement after 64 updates. Pair counts show how many individual pairs met both thresholds. "
          "An undefined ratio cannot pass.\n")
    table(["Probe", "Visit", "Seen error", "Unseen error", "Error ratio", "Seen extra", "Unseen extra", "Extra ratio",
           "Pairs", "Group passes"],
          [[label, g["visit"], g["seen"][0]["slow_rmse"], g["unseen"][0]["slow_rmse"], g["initial_slow_rmse_ratio"],
            g["seen"][-1]["slow_extra"], g["unseen"][-1]["slow_extra"], g["slow_extra_ratio"],
            f"{g['passing_pairs']}/4", g["passes"]] for label, g in result["groups"].items()])
    print("## Staying in the last world and switching to the other\n")
    print("Each row averages eight segments across two groups. Changes are relative to step zero. "
          "Staying and switching are descriptive since seed, starting order and world are confounded. "
          "All segments come from familiar dynamics.\n")
    table(["Visit", "Exposure", "Step", "Slow error", "Slow Δ", "Live error", "Live Δ",
           "Fast RMS", "Slow move", "Slow extra", "Fast extra"],
          [[visit, exposure, r["step"], r["slow_rmse"], r["slow_rmse_change"], r["live_rmse"],
            r["live_rmse_change"], r["fast_rms"], r["slow_move"], r["slow_extra"], r["fast_extra"]]
           for visit, group in result["by_visit"].items() for exposure, rows in group.items() for r in rows])
    print("## Saved training states\n")
    print("Slow movement spans each captured 2,000-tick block. The ratio is fast RMS divided by slow RMS.\n")
    table(["Seed", "Tick", "Last world", "Slow RMS", "Fast RMS", "Ratio", "Slow movement"],
          [[seed, r["tick"], r["last"], r["slow_rms"], r["fast_rms"], r["fast_to_slow"], r["slow_block_move"]]
           for seed, rows in result["history"].items() for r in rows])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    folder = parser.parse_args(argv).out / "familiarity"
    result = summarize(folder)
    tmp = folder / "summary.json.tmp"
    tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    tmp.replace(folder / "summary.json")
    report(result)


if __name__ == "__main__":
    main()
