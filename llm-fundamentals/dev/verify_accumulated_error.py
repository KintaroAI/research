"""F00093 CPU audit. Reconstruct from the two original losses, independently of either detector."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


BASES = {"64": (8176, 8176), "67": (8165, 8177), "72": (8109, 8117)}
ORDERS = ("SG", "GS")
QUIET = (*BASES, "68", "85H", "H")
EARLY = ("85ae", "ae")
STRESS = ("io", "nt", "bp", "mw", "ck", "qz")
CUTS = ("0.03", "0.15")
KEYS = {f"{k}-{o}" for k in (*QUIET, *EARLY, *STRESS) for o in ORDERS}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def source_data(folder):
    names = ("summary.json", "traces.npz", "comparison.html")
    hashes = {name: digest(folder/name) for name in names}
    expected = "".join(f"{hashes[k]}  {k}\n" for k in names)
    require(expected == (folder/"SHA256SUMS").read_text(), "F90 checksum mismatch")
    src = json.loads((folder/"summary.json").read_bytes())
    require(set(src["cases"]) == KEYS and src["fields"][:5] ==
            ["live", "saved", "pooled_limit", "live_limit", "saved_limit"], "F90 schema")
    with np.load(folder/"traces.npz", allow_pickle=False) as data:
        require(set(data.files) == KEYS and len(data.files) == len(KEYS), "F90 cases")
        raw = {k: data[k] for k in KEYS}
    for name, x in raw.items():
        case, order = name.split("-")
        n = BASES[case][ORDERS.index(order)] if case in BASES else 6144 if case == "68" else 512
        require(x.shape == (n, 10) and x.dtype == np.float64 and src["cases"][name]["n"] == n,
                "F90 length "+name)
        require(np.isfinite(x).all() and x[:, :2].min() >= 0, "F90 loss "+name)
    for order in ORDERS:
        np.testing.assert_array_equal(raw["H-"+order], raw["68-"+order][:512])
    return src, raw, hashes


def reconstruct(loss):
    """Gather windows by binary search on win positions. Reflect an unrestricted running sum."""
    winner = loss.argmin(axis=1)  # Live is first, including on ties.
    value = loss.min(axis=1)
    result = np.zeros((len(value), 6), dtype=np.float64)
    t = np.arange(131, len(value))
    # References end strictly before t-3. For each step t the newest eligible win is t-4.
    end = t-3
    columns = np.arange(-128, 0)
    index = end[:, None] + columns
    cold = np.ones(len(t), dtype=bool)
    for expert in (0, 1):
        wins = np.flatnonzero(winner == expert)
        stops = np.searchsorted(wins, end, side="left")
        use = (winner[t] == expert) & (stops >= 128)
        index[use] = wins[stops[use, None] + columns]
        cold[use] = False
    past = value[index]
    center = past.mean(axis=1)
    scale = np.maximum(np.std(past, axis=1, ddof=0), .1/3)
    score = np.clip((value[t]-center)/scale, -4, 4)
    # C[t] = S[t] - min(0, S[1], ..., S[t]), with S[t] the unrestricted cumulative sum.
    total = np.cumsum(score-.5, dtype=np.longdouble)
    counter = total - np.minimum(0, np.minimum.accumulate(total))
    result[t] = np.column_stack((center, scale, score, counter, winner[t], cold))
    return result


def classify(delay, damage):
    if delay is None:
        timing = "silent"
    elif delay <= 0:
        timing = "preempted"
    elif delay > 16:
        timing = "late"
    else:
        timing = "early"
    grades = {}
    if damage is not None:
        for cut in CUTS:
            if timing == "preempted":
                verdict = timing
            elif damage <= float(cut):
                verdict = "quiet" if delay is None else "false"
            elif timing == "late":
                verdict = "delayed"
            else:
                verdict = "hit" if timing == "early" else "miss"
            grades[cut] = verdict
    return timing, grades


def examine(key, old, raw, actual, case):
    label, order = key.split("-")
    # Only the two error columns enter the reconstruction. No F90 decisions or window statistics.
    x = raw[key][:, :2]
    if label not in BASES:
        start = ("67" if label.startswith("85") else "64")+"-"+order
        x = np.vstack((raw[start][:, :2], x))
    offset = len(x)-len(raw[key])
    require(old["offset"] == offset, "F90 clock "+key)
    reference = reconstruct(x)
    rows = reference[offset:]
    require(actual.shape == rows.shape and actual.dtype == np.float64 and np.isfinite(actual).all(),
            "F93 trace "+key)
    warmup = max(131-offset, 0)
    require(not actual[:warmup].any(), "Nonzero warmup "+key)
    np.testing.assert_array_equal(actual[:, 4:], rows[:, 4:], err_msg=key)
    np.testing.assert_array_equal(actual[:, 3] >= 16, rows[:, 3] >= 16, err_msg=key)
    np.testing.assert_allclose(actual[:, :4], rows[:, :4], rtol=0, atol=1e-10, err_msg=key)

    # A separate consistency check, after estimating the mean and scale from scratch.
    times = np.arange(warmup, len(rows))
    expert = rows[times, 4].astype(int)
    saved_limit = raw[key][times, 3+expert]
    np.testing.assert_allclose(rows[times, 0]+3*rows[times, 1], saved_limit,
                               atol=1e-12, rtol=0, err_msg="F90 limit "+key)
    alarms = np.flatnonzero(reference[:, 3] >= 16)
    first = int(alarms[0])+1-offset if len(alarms) else None
    timing, grades = classify(first, old["damage"])
    peak = float(rows[:, 3].max())
    local = np.flatnonzero(rows[:, 3] >= 16)
    expected = None if label in STRESS else timing == ("silent" if label in QUIET else "early")
    fields = dict(n=len(rows), offset=offset, first=first, at=int(rows[:, 3].argmax())+1,
                  damage=old["damage"], timing=timing, grades=grades, expected=expected,
                  fallback=int(rows[:, 5].sum()), old_first=old["personal"]["first"],
                  evidence=int(local[0])+1 if len(local) else None)
    for field, value in fields.items():
        require(case[field] == value, f"{key} {field}: expected {value}, found {case[field]}")
    require(abs(case["peak"]-peak) < 1e-10, "Counter peak "+key)
    require(case["peak"] == float(actual[:, 3].max()), "Recorded peak "+key)
    return fields, float(np.max(np.abs(actual-rows))), len(times)


def decisions(checked):
    failed = [f"{k}-{o}" for k in (*QUIET, *EARLY) for o in ORDERS
              if checked[f"{k}-{o}"]["timing"] != ("silent" if k in QUIET else "early")]
    controls = not failed
    io = sum(checked["io-"+o]["timing"] == "early" for o in ORDERS)
    counts = {c: dict(Counter(checked[f"{k}-{o}"]["grades"][c] for k in STRESS for o in ORDERS))
              for c in CUTS}
    reliable = {c: controls and set(v) == {"hit", "quiet"} for c, v in counts.items()}
    return dict(failed_controls=failed, io_early=io, progress=controls and io == 2,
                counts=counts, reliable=reliable)


def verify(source, out):
    original, raw, hashes = source_data(source)
    summary = json.loads((out/"summary.json").read_bytes())
    require(set(summary["cases"]) == KEYS, "F93 summary keys")
    require(summary["inputs"] == {k: hashes[k] for k in ("summary.json", "traces.npz")},
            "F93 used different F90 inputs")
    require(summary["fields"] == ["mean", "scale", "z", "counter", "winner", "fallback"] and
            [summary[k] for k in ("level", "drift", "limit")] == [16., .5, 4.], "Detector specification")
    require(summary["previous"] == original["results"]["personal"], "F90 comparator drift")
    maximum, scored = 0., 0
    verified = {}
    with np.load(out/"traces.npz", allow_pickle=False) as z:
        require(len(z.files) == len(KEYS) and set(z.files) == KEYS, "F93 trace keys")
        for key in sorted(KEYS):
            verified[key], delta, n = examine(key, original["cases"][key], raw, z[key],
                                              summary["cases"][key])
            maximum = max(maximum, delta)
            scored += n
        for order in ORDERS:
            np.testing.assert_array_equal(z["H-"+order], z["68-"+order][:512])
    require(scored == 70662, "Incomplete history")
    result = decisions(verified)
    require(summary["results"] == result, "F93 decision or coverage differs")
    print(f"Checked {len(verified)} sections, {scored:,} scored excerpts, all alarm times, thresholds "
          f"and classifications. Maximum numeric difference {maximum:.3g}.")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.source, args.out)
