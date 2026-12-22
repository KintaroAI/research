"""Task 00287. Read live +7 forecasts against the real rule and the observed feedback."""
import argparse
from pathlib import Path

import numpy as np

import confirm_data as data
from folio_eval import archive
import hidden_live as H
from priming_audit import load, require
from priming_scores import _read
import stream_data as D
from stream_live import RULES, save
from world.printed_world import ALPHABET


def queues(assigned, expected, noise, kinds):
    """FIFO membership in actual update order. Pending indices are one-based windows."""
    result = {}
    for slot in (0, 3):
        rows = np.flatnonzero(assigned == slot)
        updates = len(rows)//4
        trained, pending = rows[:updates*4], rows[updates*4:]
        result[str(slot)] = dict(assigned=len(rows), updates=updates, trained=len(trained),
                                 by_source={k:int((kinds[trained] == k).sum()) for k in D.COUNTS},
                                 trained_wrong_source=int((expected[trained] != slot).sum()),
                                 trained_displayed_reversals=int(noise[trained].sum()),
                                 pending=(pending+1).tolist())
    return result


def measure(rows, trace, truth, displayed, pred, noise, arm, cutoff):
    n = len(truth)
    route, after, assigned = (trace[k] for k in ("route", "after", "learnslot"))
    starts = np.array([r["start"] for r in rows])
    positions = np.arange(n)
    visit = np.searchsorted(starts, positions, side="right")-1
    offset = positions-starts[visit]
    kind = np.array([r["kind"] for r in rows])[visit]
    expected = np.array([r["expected"] for r in rows])[visit]
    rn = (kind == "R") | (kind == "N")
    wrong = route != expected
    # Compare the actual choice with the choice remembered after the outcome.
    # A recruitment or a change of visual key is not a feedback revision.
    revised = (trace["match"] >= 0) & (route != after)
    false = revised & ~wrong
    missed = (expected >= 0) & (assigned != expected)
    extra = (assigned >= 0) & (assigned != expected)
    correct = pred == truth
    errors = 16-correct.sum(1)
    shown_errors = (pred != displayed).sum(1)
    pair_correct = correct[::2] & correct[1::2]
    paired = np.isin(kind, RULES)
    require(np.all(truth[::2][paired[::2]] != truth[1::2][paired[::2]]),
            "Both orders must have opposite answers")
    latencies = []
    before = np.zeros(n, bool)
    for row in rows:
        a, b = row["start"], row["stop"]
        chosen = np.flatnonzero(~wrong[a:b])
        wait = int(chosen[0]) if len(chosen) else None
        latencies.append(wait)
        before[a:(a+wait if wait is not None else b)] = True

    def score(mask):
        count = int(mask.sum())
        return dict(windows=count, glyphs=count*16, errors=int(errors[mask].sum()),
                    displayed_errors=int(shown_errors[mask].sum()),
                    wrong_routes=int((mask & wrong).sum()), before_correct=int((mask & before).sum()),
                    after_correct=int((mask & wrong & ~before).sum()),
                    probes=int((mask & trace["probe"]).sum()),
                    streaks=int((mask & (trace["streak"] == 1)).sum()),
                    revisions=int((mask & revised).sum()), false_switches=int((mask & false).sum()),
                    false_after_noise=int((mask & false & noise).sum()),
                    false_after_clean=int((mask & false & ~noise).sum()),
                    missed_assignments=int((mask & missed).sum()),
                    extra_assignments=int((mask & extra).sum()),
                    assignment_errors=int((mask & (missed | extra)).sum()))

    def detail(mask):
        pairs = (mask & paired)[::2] & mask[1::2]
        return dict(**score(mask), first=score(mask & (offset == 0)),
                    second=score(mask & (offset == 1)), after_two=score(mask & (offset >= 2)),
                    paired=H._rate(pair_correct[pairs]),
                    outside_first_pair=H._rate(pair_correct[pairs & (offset[::2] >= 2)]))

    for i, row in enumerate(rows):
        a = row["start"]
        row["arms"][arm] = dict(**detail(visit == i), latency=latencies[i],
                                first_route=int(route[a]), first_after=int(after[a]))

    def interval(start, stop):
        # Include the tail of a visit crossing the 6k cutoff in pooled results.
        # Only actual visit starts in the interval enter transition comparisons.
        use = (positions >= start) & (positions < stop)

        def group(select):
            ids = [i for i,r in enumerate(rows) if select(r) and use[r["start"]]]
            waits = [latencies[i] if latencies[i] is not None and starts[i]+latencies[i] < stop
                     else None for i in ids]
            return dict(**detail(use & np.isin(visit, ids)), visits=[i+1 for i in ids], latency=waits)

        def by_rule(mask):
            return dict(**score(use & mask), kinds={k:score(use & mask & (kind == k)) for k in "RN"})

        following = {str(d):by_rule(np.roll(noise, d)) for d in range(1, 9)}
        return dict(start=start, stop=stop, all=detail(use), rn=detail(use & rn),
                    kinds={k:detail(use & (kind == k)) for k in D.COUNTS},
                    changes=group(lambda r:r["change"] and not r["initial"]),
                    repeats=group(lambda r:r["repeat"]),
                    s_returns=group(lambda r:r["kind"] == "S" and not r["initial"]),
                    noise=by_rule(noise), ordinary=by_rule(rn & ~noise), after_noise=following)

    return dict(whole=interval(0, n), early=interval(0, cutoff), late=interval(cutoff, n),
                queues=queues(assigned, expected, noise, kind))


def decision(arms):
    a, b = (arms[k]["late"] for k in ("One", "Two"))
    first, second = (x["all"]["false_switches"] for x in (a, b))
    reduced = first > 0 and second*10 <= first
    waits = b["changes"]["latency"]
    quick = bool(waits) and all(t is not None and t <= 2 for t in waits)
    saved = a["rn"]["errors"]-b["rn"]["errors"]
    def cost(x):
        return sum(x["changes"][k]["errors"] for k in ("first", "second"))
    assignments = a["rn"]["assignment_errors"]-b["rn"]["assignment_errors"]
    return dict(false_reduction_pct=100*(first-second)/first if first else None,
                reduced=reduced, within_two=quick, fewer_errors=saved > 0, errors_saved=saved,
                extra_transition_errors=cost(b)-cost(a),
                assignments_saved=assignments, assignments_improved=assignments > 0,
                passed=reduced and quick and saved > 0)


def summarize(schedule, traces, truth, displayed, predictions, noise, cutoff=H.CUTOFF):
    n = len(truth)
    require(truth.shape == displayed.shape == (n, 16) and 0 <= cutoff <= n and cutoff % 2 == 0,
            "Invalid labels or cutoff")
    rows = H.layout(schedule, n)
    require(noise.shape == (n,) and noise.dtype == bool and not noise[:cutoff].any(),
            "Invalid noise positions")
    require(np.all(np.diff(np.flatnonzero(noise)) >= 9), "Insufficient separation")
    kinds = np.empty(n, dtype="U1")
    for row in rows:
        k, a, b = row["kind"], row["start"], row["stop"]
        kinds[a:b] = k
        if noise[a:b].any():
            require(k in ("R", "N") and not noise[a:a+8].any() and not noise[b-8:b].any(),
                    "Reversal outside stable R/N interior")
    m, letter_n = (ALPHABET.index(k) for k in "mn")
    clean, shown = truth[noise], displayed[noise]
    require(np.array_equal(truth[~noise], displayed[~noise]) and
            np.all(((clean == m) & (shown == letter_n)) | ((clean == letter_n) & (shown == m))),
            "Displayed feedback differs from the planned reversals")
    arms, events = {}, {}
    for arm in data.ARMS:
        trace = traces[arm]
        require(predictions[arm].shape == truth.shape, "Invalid prediction dimensions")
        arms[arm] = measure(rows, trace, truth, displayed, predictions[arm], noise, arm, cutoff)
        events[arm] = []
        for i in np.flatnonzero(trace["event"] >= 0):
            require(i >= 3, "Incomplete trigger")
            events[arm].append(dict(window=int(i)+1, slot=int(trace["event"][i]),
                                    trigger_kinds=kinds[i-3:i+1].tolist()))
    return dict(visits=rows, events=events, arms=arms, decision=decision(arms))


def indices(schedule, timeline):
    base = H.indices(schedule, timeline)
    following = np.flatnonzero(timeline["noise"])[:, None] + np.arange(4)
    return np.union1d(base, following.ravel())


def tables(out, cache):
    schedule, n = D.schedule(), sum(D.COUNTS.values())
    actual = np.empty(n, np.uint8)
    for v in schedule:
        actual[v["start"]:v["stop"]] = D.KINDS.index(v["kind"])
    noise = data.noise()
    views = load(cache, "views")
    frames = dict(opening=views["opening"].numpy(), last=views["last"].numpy(),
                  target=load(cache, "truth").numpy(),
                  displayed=load(cache, "stream")["pixels"][:, 6].numpy())
    default = load(cache, "default")["prediction"].numpy()
    traces, predictions, live, thresholds = {}, {}, {}, []
    for arm in data.ARMS:
        folder = out/"Run"/arm
        trace, threshold = H.read_trace(folder, n)
        streak = load(folder, "controller")["streak"].numpy()
        require(streak.shape == (n,) and streak.dtype == np.int8 and np.isin(streak, [0,1]).all(),
                "Invalid confirmation streak")
        traces[arm] = dict(**trace, streak=streak)
        thresholds.append(threshold)
        live[arm] = load(folder, "live").numpy()
    for pages in (*frames.values(), *live.values(), default):
        require(pages.shape == (n, 64, 64) and pages.dtype == np.uint8, "Invalid live images")
    for i in range(0, n, 1024):
        sl = slice(i, i+1024)
        diff = (frames["target"][sl] != frames["displayed"][sl]).any(axis=(1, 2))
        require(np.array_equal(diff, noise[sl]), "Displayed pixel changes outside plan")
    truth = _read(frames["target"])
    displayed = truth.copy()
    displayed[noise] = _read(frames["displayed"][noise])
    for arm in data.ARMS:
        frozen = np.flatnonzero(traces[arm]["route"] == -1)
        for i in range(0, len(frozen), 1024):
            j = frozen[i:i+1024]
            require(np.array_equal(live[arm][j], default[j]), "Altered frozen forecast")
        predictions[arm] = _read(live[arm])
    scores = summarize(schedule, traces, truth, displayed, predictions, noise)
    timeline = {k:np.stack([traces[a][k] for a in data.ARMS]) for k in (*H.FIELDS, "streak")}
    for k, labels in (("hits", truth), ("displayed_hits", displayed)):
        timeline[k] = np.stack([(predictions[a] == labels).sum(1) for a in data.ARMS]).astype(np.uint8)
    timeline.update(actual=actual, noise=noise, threshold=np.array(thresholds))
    index = indices(schedule, timeline)
    previews = {k:np.stack([images[index]]*2) for k,images in frames.items()}
    previews["prediction"] = np.stack([live[arm][index] for arm in data.ARMS])
    save(out/"timeline.npz", timeline)
    save(out/"previews.npz", dict(index=index, **previews))
    archive(out/"visits.json", scores, False)
    for arm, row in scores["arms"].items():
        late = row["late"]
        print(arm, late["changes"]["latency"], "R/N errors", late["rn"]["errors"],
              "false switches", late["all"]["false_switches"], row["queues"], flush=True)
    print("Decision", scores["decision"], flush=True)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out","cache"):
        parser.add_argument("--"+k, type=Path, required=True)
    tables(**vars(parser.parse_args()))
