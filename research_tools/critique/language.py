"""Retrospective checks on the F89 and F93 open traces."""
import json

import numpy as np


def returns(folder):
    summary = json.loads((folder / "summary.json").read_text())
    starts = {}
    for key, case in summary["cases"].items():
        parent = case["parent"]
        n = min(arm["end"] for arm in case["arms"].values())
        story = np.arange(n) % 128 < 64  # Alternating 64-excerpt G and X visits
        trace = {}
        for mode, arm in case["arms"].items():
            with np.load(folder / f"{key}-{mode}.npz") as data:
                rows = {k: data[k] for k in data.files}
            assert all(len(v) == arm["end"] and np.isfinite(v).all() for v in rows.values())
            assert arm["end"] == (128 if arm["at"]["128"]["worst"] > .15 else 1024)
            trace[mode] = rows

        live, skip = trace["live"], trace["skip"]
        skipped = np.flatnonzero(skip["choice"][:n] == -1)
        np.testing.assert_array_equal(skipped, np.flatnonzero(skip["leader"][:n] == parent))
        # The first skipped update occurs *after* that excerpt's predictions.
        first = int(skipped[0]) + 1 if skipped.size else None
        shared = first or n
        assert shared == case["shared"]
        for mode in ("skip", "redirect"):
            for field in ("losses", "routed", "priors", "leader"):
                np.testing.assert_array_equal(trace[mode][field][:shared], live[field][:shared])
        assert first is None or live["choice"][first - 1] == parent

        own = {m: float(trace[m]["losses"][:n, parent][story].mean()) for m in ("live", "skip")}
        savings = {m: float(trace[m]["routed"][:n].mean() - live["routed"][:n].mean())
                   for m in ("skip", "redirect")}
        worst = case["arms"]["live"]["at"][str(n)]["worst"]
        passed = n == 1024 and min(savings.values()) >= .01 and worst <= .03
        assert passed == case["decision"]["passed"] and skipped.size == case["decision"]["skipped"]
        starts[key] = dict(role=case["role"], common=n, live_saves=savings, live_worst=worst,
                           passed=passed, skip_within_budget=case["decision"]["inexpensive"],
                           solo=dict(G=int(story.sum()), parent_bpc=own, gain=own["skip"] - own["live"]),
                           assisted=dict(skipped=int(skipped.size), first_skip=first,
                                         later_excerpts=n - shared, later_targets=128 * (n - shared),
                                         later_G=int(story[shared:].sum())))
    assert all(s["passed"] for s in starts.values() if s["role"] == "G") == summary["passed"]
    return dict(passed=summary["passed"], starts=starts)


def alarms(folder):
    summary = json.loads((folder / "summary.json").read_text())
    assert (summary["level"], summary["drift"]) == (16, .5)
    z, count = (summary["fields"].index(k) for k in ("z", "counter"))
    solo, assisted = {}, {}
    with np.load(folder / "traces.npz") as data:
        traces = {k: data[k] for k in data.files}
    for key, case in summary["cases"].items():
        label, order = key.split("-")
        base = ("67" if label.startswith("85") else "64") + "-" + order
        prefix = traces[base][:, count] if case["offset"] else np.array([])
        counter = traces[key][:, count]
        assert len(prefix) == case["offset"] and len(counter) == case["n"]
        entry = float(prefix[-1]) if prefix.size else 0.
        increments = traces[key][:, z] - .5
        increments[:max(0, 131 - len(prefix))] = 0  # Warmup in unprefixed histories
        total = np.r_[entry, increments].cumsum()
        rebuilt = total - np.minimum.accumulate(np.minimum(total, 0))
        np.testing.assert_allclose(rebuilt[1:], counter, rtol=0, atol=1e-10)
        crossings = np.flatnonzero(np.r_[prefix, counter] >= 16)
        first = int(crossings[0]) + 1 - len(prefix) if crossings.size else None
        assert first == case["first"]
        if label == "io":
            path = np.r_[entry, counter[:16]]
            rise = path - np.minimum.accumulate(path)
            solo[order] = dict(entry=entry, first=first, peak_rise=float(rise.max()))
        # The two damage cutoffs classify a single latched alarm.
        if first is not None and 1 <= first <= 16:
            suffix = float(increments[:first][::-1].cumsum().max())
            assisted[key] = dict(entry=entry, first=first, max_suffix=suffix, needed_carry=suffix < 16)
    return dict(original=summary["results"], segments=len(traces), solo=solo, assisted=assisted)


def analyze(root):
    return {"F89": returns(root / "F89"), "F93": alarms(root / "F93")}
