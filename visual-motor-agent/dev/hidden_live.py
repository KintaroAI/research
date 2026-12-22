"""Task 00286. Score the actual +7 forecasts, before feedback can revise a route."""
import argparse
from pathlib import Path

import numpy as np

from folio_eval import archive
from hidden_data import ARMS
from priming_audit import load, require
from priming_scores import _read
import stream_data as D
from stream_live import RULES, SLOTS, rates, save


CHOICES = ("route", "event", "learnslot", "match", "after")
FIELDS = (*CHOICES, "probe", "loss")
CUTOFF = 6000


def layout(schedule, n):
    """The previous visit for R and N ignores intervening unrelated contexts."""
    previous, cursor = None, 0
    rows, counts = [], {}
    for i, visit in enumerate(schedule, 1):
        k, a, b = visit["kind"], visit["start"], visit["stop"]
        require(a == cursor and a < b <= n and (b-a) % 2 == 0, "Invalid visit boundaries")
        rn = k in ("R", "N")
        prior = counts.get(k, 0)
        rows.append(dict(**visit, visit=i, prior=prior, initial=not prior,
                         previous_rn=previous if rn else None,
                         change=rn and previous is not None and previous != k,
                         repeat=rn and previous == k, expected={"N": 0, "S": 3}.get(k, -1),
                         arms={}))
        if rn:
            previous = k
        counts[k], cursor = prior+b-a, b
    require(cursor == n, "Schedule does not cover the stream")
    return rows


def _rate(values):
    if not values.size:
        return None
    return rates(values)


def measure(rows, trace, truth, prediction, arm, cutoff):
    n = len(truth)
    route, after, assigned = (trace[k] for k in ("route", "after", "learnslot"))
    ok = prediction == truth
    expected = np.empty_like(route)
    positions = np.arange(n)
    starts = np.array([r["start"] for r in rows])
    kinds = np.array([r["kind"] for r in rows])
    change = np.array([r["change"] for r in rows])
    repeat = np.array([r["repeat"] for r in rows])
    initial = np.array([r["initial"] for r in rows])
    visit = np.searchsorted(starts, positions, side="right")-1
    offset = positions-starts[visit]
    kind = kinds[visit]
    paired = np.isin(kind, RULES)
    latency = []
    before = np.zeros(n, bool)
    for row in rows:
        a, b = row["start"], row["stop"]
        expected[a:b] = row["expected"]
        if row["kind"] in RULES:
            require(np.all(truth[a:b:2] != truth[a+1:b:2]), "Cue orders must disagree")
        correct = np.flatnonzero(route[a:b] == row["expected"])
        wait = int(correct[0]) if len(correct) else None
        latency.append(wait)
        before[a:(a+wait if wait is not None else b)] = True
    wrong = route != expected
    first = offset == 0
    # Count a harmful change when feedback moves a matched key off the right path.
    # Switching between different keys and recruitment are separate events.
    revised = (trace["match"] >= 0) & (route != after)
    false = revised & ~wrong
    pairs = ok[::2] & ok[1::2]

    bad_page = ~ok.all(axis=1)

    def scores(mask):
        inside = (mask & paired)[::2] & mask[1::2]
        return dict(windows=int(mask.sum()), first=_rate(ok[mask & first]),
                    later=_rate(ok[mask & ~first]), full=_rate(ok[mask]),
                    wrong_pages=int((mask & bad_page).sum()),
                    paired=_rate(pairs[inside]),
                    first_pair=_rate(pairs[inside & first[::2]]),
                    outside_first_pair=_rate(pairs[inside & ~first[::2]]),
                    wrong_routes=int((mask & wrong).sum()),
                    first_wrong=int((mask & first & wrong).sum()),
                    later_wrong=int((mask & ~first & wrong).sum()),
                    before_correct=int((mask & before).sum()),
                    after_correct=int((mask & wrong & ~before).sum()),
                    correct_route_glyphs=_rate(ok[mask & ~wrong]),
                    wrong_route_glyphs=_rate(ok[mask & wrong]),
                    probes=int((mask & trace["probe"]).sum()),
                    revisions=int((mask & revised).sum()),
                    false_switches=int((mask & false).sum()),
                    missed_assignments=int((mask & (expected >= 0) & (assigned != expected)).sum()),
                    extra_assignments=int((mask & (assigned >= 0) & (assigned != expected)).sum()),
                    assignment_errors=int((mask & (assigned != expected)).sum()))

    for i, row in enumerate(rows):
        a = row["start"]
        row["arms"][arm] = dict(**scores(visit == i), latency=latency[i],
                                first_route=int(route[a]), first_after=int(after[a]))

    def interval(start, stop):
        # Pool all observations in the interval, even a partial visit at the
        # cutoff. For latency comparisons include only visits that began here.
        use = (positions >= start) & (positions < stop)

        def group(which):
            ids = np.flatnonzero(which & use[starts])
            mask = use & np.isin(visit, ids)
            waits = [latency[i] if latency[i] is not None and starts[i]+latency[i] < stop else None
                     for i in ids]
            return dict(**scores(mask), visits=(ids+1).tolist(), latency=waits)

        by_kind = {k:scores(use & (kind == k)) for k in dict.fromkeys(kinds.tolist())}
        return dict(start=start, stop=stop, all=scores(use), kinds=by_kind,
                    changes=group(change & ~initial), changes_including_first=group(change),
                    repeats=group(repeat), s_returns=group((kinds == "S") & ~initial),
                    s_after_four=scores(use & (kind == "S") & ~(initial[visit] & (offset < 4))))

    whole, late = interval(0, n), interval(cutoff, n)
    speed = (late["changes"]["later_wrong"] == 0 and
             (arm == "Hidden" or late["changes"]["first_wrong"] == 0))
    # All other windows, including the stable tail of a visit straddling
    # the cutoff, should use the expected path throughout.
    stable = late["all"]["wrong_routes"] == late["changes"]["wrong_routes"]
    interior = [late["kinds"].get(k, {}).get("outside_first_pair") for k in RULES]
    accuracy = all(s is not None and 100*s["hits"] >= 95*s["n"] for s in interior)
    no_false = late["all"]["false_switches"] == 0
    decision = dict(switches=speed, stable_routes=stable, no_false_switches=no_false,
                    accuracy=accuracy, passed=speed and stable and no_false and accuracy)
    return dict(whole=whole, early=interval(0, cutoff), late=late, decision=decision)


def summarize(schedule, traces, truth, predictions, cutoff=CUTOFF):
    n = len(truth)
    require(truth.shape == (n, 16) and 0 <= cutoff <= n and cutoff % 2 == 0,
            "Invalid scoring dimensions or cutoff")
    rows = layout(schedule, n)
    kinds = np.repeat([r["kind"] for r in rows], [r["stop"]-r["start"] for r in rows])
    arms, events = {}, {}
    for arm in ARMS:
        trace = traces[arm]
        require(predictions[arm].shape == truth.shape, "Invalid predictions")
        arms[arm] = measure(rows, trace, truth, predictions[arm], arm, cutoff)
        events[arm] = []
        for i in np.flatnonzero(trace["event"] >= 0):
            require(i >= 3, "Trigger lacks four complete observations")
            r = next(r for r in rows if r["start"] <= i < r["stop"])
            # The four observations can straddle a switch under a shared opening.
            events[arm].append(dict(window=int(i)+1, slot=int(trace["event"][i]),
                                    kind=r["kind"], exposure=int(r["prior"]+i-r["start"]+1),
                                    trigger_kinds=kinds[i-3:i+1].tolist()))
    return dict(visits=rows, events=events, arms=arms)


def indices(schedule, timeline):
    n = timeline["route"].shape[1]
    chosen = set(range(0, n, 125))
    for v in schedule:
        chosen.update(range(v["start"], min(v["start"]+8, v["stop"])))
        chosen.add(v["stop"]-1)
    changes = timeline["after"] != timeline["route"]
    changes[:, 1:] |= np.diff(timeline["route"], axis=1) != 0
    for mask, radius in ((changes | timeline["probe"], 2), (timeline["event"] >= 0, 4)):
        for i in np.flatnonzero(mask.any(axis=0)):
            chosen.update(range(max(0, i-radius), min(n, i+radius+1)))
    return np.array(sorted(chosen), np.int64)


def read_trace(folder, n):
    ctl = load(folder, "controller")
    trace = {k:ctl[k].numpy() for k in FIELDS}
    for k in CHOICES:
        x = trace[k]
        require(x.shape == (n,) and x.dtype == np.int8 and np.isin(x, SLOTS).all(),
                f"Invalid {k} trace")
    require(trace["probe"].shape == (n,) and trace["probe"].dtype == np.bool_, "Invalid probes")
    loss = trace["loss"]
    require(loss.shape == (n,) and loss.dtype == np.float32 and np.isfinite(loss).all()
            and (loss >= 0).all(), "Invalid active losses")
    require((trace["route"][trace["event"] >= 0] == -1).all(), "Recruitment affected a forecast")
    threshold = float(ctl["threshold"])
    require(0 < threshold < np.inf, "Invalid error threshold")
    return trace, threshold


def tables(out, cache):
    schedule, n = D.schedule(), sum(D.COUNTS.values())
    actual = np.empty(n, np.uint8)
    for v in schedule:
        actual[v["start"]:v["stop"]] = D.KINDS.index(v["kind"])
    traces, thresholds, images, predictions = {}, [], {}, {}
    for arm in ARMS:
        folder = out/"Run"/arm
        traces[arm], threshold = read_trace(folder, n)
        thresholds.append(threshold)
        views = load(cache/arm, "views")
        target = load(cache/arm, "stream")["pixels"][:, 6].numpy()
        default = load(cache/arm, "default")["prediction"].numpy()
        live = load(folder, "live").numpy()
        images[arm] = dict(opening=views["opening"].numpy(), last=views["last"].numpy(),
                           target=target, prediction=live)
        for pages in (*images[arm].values(), default):
            require(pages.shape == (n, 64, 64) and pages.dtype == np.uint8, "Invalid pages")
        frozen = np.flatnonzero(traces[arm]["route"] == -1)
        for i in range(0, len(frozen), 1024):
            j = frozen[i:i+1024]
            require(np.array_equal(live[j], default[j]), "Altered frozen forecast")
        predictions[arm] = _read(live)
        if arm == ARMS[0]:
            truth = _read(target)
        else:
            require(np.array_equal(target, images[ARMS[0]]["target"]), "Different targets")
    scores = summarize(schedule, traces, truth, predictions)
    timeline = {k:np.stack([traces[arm][k] for arm in ARMS]) for k in FIELDS}
    correct = np.stack([(predictions[arm] == truth).sum(1) for arm in ARMS])
    timeline.update(actual=actual, hits=correct.astype(np.uint8), threshold=np.array(thresholds))
    index = indices(schedule, timeline)
    previews = {k:np.stack([images[arm][k][index] for arm in ARMS]) for k in images[ARMS[0]]}
    save(out/"timeline.npz", timeline)
    save(out/"previews.npz", dict(index=index, **previews))
    archive(out/"visits.json", scores, False)
    for arm, row in scores["arms"].items():
        print(arm, scores["events"][arm], row["decision"], flush=True)
        for period in ("whole", "late"):
            print(period, "latencies", row[period]["changes"]["latency"], "false switches",
                  row[period]["all"]["false_switches"], "interior",
                  {k:row[period]["kinds"][k]["outside_first_pair"] for k in RULES}, flush=True)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "cache"):
        parser.add_argument("--"+k, type=Path, required=True)
    tables(**vars(parser.parse_args()))
