"""Task 00288. Count live errors, wrong routes and episode durations through recovery."""
import argparse
from pathlib import Path

import numpy as np

import bursts_data as data
import confirm_live as C
from folio_eval import archive
import hidden_live as H
from priming_audit import load, require
from priming_scores import _read
import stream_data as D
from stream_live import save
from world.printed_world import ALPHABET


def spans(noise):
    """Half-open runs in original chronological order."""
    edges = np.diff(noise.astype(np.int8), prepend=0, append=0)
    return list(zip(np.flatnonzero(edges == 1).tolist(),
                    np.flatnonzero(edges == -1).tolist(), strict=True))


def elapsed(duration, start, windows):
    """Include the feedback that restored the path, excluding the next forecast."""
    return None if windows is None else int(duration[start:start+windows].sum())


def timing(group, rows, duration):
    frames = [elapsed(duration, rows[j-1]["start"], wait)
              for j, wait in zip(group["visits"], group["latency"], strict=True)]
    group.update(frames=frames,
                 within_100_windows=sum(v is not None and v <= 100 for v in group["latency"]),
                 within_100_frames=sum(v is not None and v <= 100 for v in frames))


def burst_results(runs, size, kinds, expected, trace, duration, errors, displayed_errors):
    """Separate the misleading observations from the next eight clean ones.

    Latency begins at the first wrong choice after a harmful revision. The
    clean-only clock starts at the first undistorted outcome after the burst.
    A missing recovery by the end of the eight clean outcomes is recorded as null.
    """
    route, after, assigned = (trace[k] for k in ("route", "after", "learnslot"))
    wrong = route != expected
    false = (trace["match"] >= 0) & (route != after) & ~wrong
    missed = (expected >= 0) & (assigned != expected)
    extra = (assigned >= 0) & (assigned != expected)

    def totals(index):
        bad = index[wrong[index]]
        return dict(windows=len(index), glyphs=len(index)*16, errors=int(errors[index].sum()),
                    displayed_errors=int(displayed_errors[index].sum()),
                    wrong_routes=len(bad), wrong_frames=int(duration[bad].sum()),
                    false_switches=int(false[index].sum()),
                    missed_assignments=int(missed[index].sum()),
                    extra_assignments=int(extra[index].sum()))

    def recovery(start, end):
        correct = np.flatnonzero(~wrong[start:end])
        if len(correct):
            return int(correct[0])
        return end-start if after[end-1] == expected[end-1] else None

    starts, latency, frames, clean_latency, clean_frames = [], [], [], [], []
    for a, b in runs:
        if b-a != size:
            continue
        starts.append(a)
        lost = np.flatnonzero(false[a:b])
        first = a+int(lost[0])+1 if len(lost) else a
        wait = recovery(first, b+8) if len(lost) else 0
        clean = recovery(b, b+8)
        latency.append(wait)
        frames.append(elapsed(duration, first, wait))
        clean_latency.append(clean)
        clean_frames.append(elapsed(duration, b, clean))

    index = np.array(starts, np.int64)[:, None] + np.arange(size+8)
    return dict(count=len(starts), starts=starts,
                by_kind={k:int(np.count_nonzero(kinds[starts] == k)) for k in "RN"},
                **totals(index.ravel()), misleading=totals(index[:, :size].ravel()),
                following=totals(index[:, size:].ravel()), latency=latency, frames=frames,
                clean_latency=clean_latency, clean_frames=clean_frames)


def decision(arms):
    late = {a: row["late"] for a, row in arms.items()}
    baseline = late["Two"]
    original = baseline["rn"]["false_switches"]
    result = {}
    for arm in ("Three", "Four"):
        rn = late[arm]["rn"]
        changes = late[arm]["changes"]
        false = rn["false_switches"]
        reduction = 100*(original-false)/original if original else None
        reduced = original > 0 and 10*false <= original
        saved = baseline["rn"]["errors"]-rn["errors"]
        total = len(changes["latency"])
        quick = total > 0 and changes["within_100_windows"] == total
        result[arm] = dict(false_reduction_pct=reduction, reduced=reduced, errors_saved=saved,
                           fewer_errors=saved > 0, within_100_windows=quick,
                           within_100_frames=total > 0 and changes["within_100_frames"] == total,
                           passed=reduced and saved > 0 and quick)

    def rank(arm):
        waits = late[arm]["changes"]["latency"]
        return late[arm]["rn"]["errors"], sum(waits) if None not in waits else np.inf

    ranking = sorted(data.ARMS, key=rank)
    return dict(ranking=ranking, preferred=ranking[0], vs_two=result)


def summarize(schedule, traces, truth, displayed, predictions, noise, duration, cutoff=data.CUTOFF,
              *, arms_to_score=data.ARMS, decide=decision):
    n = len(truth)
    require(truth.shape == displayed.shape == (n, 16) and 0 <= cutoff <= n and cutoff % 2 == 0,
            "Invalid scoring dimensions")
    require(duration.shape == (n,) and np.issubdtype(duration.dtype, np.integer)
            and (duration > 0).all(), "Invalid episode durations")
    require(noise.shape == (n,) and noise.dtype == bool and not noise[:cutoff+8].any(),
            "Unexpected perturbation mask")
    rows = H.layout(schedule, n)
    kinds = np.empty(n, dtype="U1")
    expected = np.empty(n, np.int8)
    for row in rows:
        k, a, b = row["kind"], row["start"], row["stop"]
        kinds[a:b], expected[a:b] = k, row["expected"]
        if noise[a:b].any():
            require(k in "RN" and not noise[a:a+8].any() and not noise[b-8:b].any(),
                    "Burst outside stable R/N interiors")
    runs = spans(noise)
    require(all(b-a in (2, 3) and not noise[b:b+8].any() for a,b in runs),
            "Invalid burst length or spacing")
    m, letter_n = (ALPHABET.index(k) for k in "mn")
    clean, shown = truth[noise], displayed[noise]
    require(np.array_equal(truth[~noise], displayed[~noise]) and
            np.all(((clean == m) & (shown == letter_n)) | ((clean == letter_n) & (shown == m))),
            "Unexpected displayed feedback")
    arms, events = {}, {}
    for arm in arms_to_score:
        trace, pred = traces[arm], predictions[arm]
        require(pred.shape == truth.shape, "Invalid live predictions")
        # The previous scorer counted windows with a pending win. Generalize
        # the indicator to include pending streaks longer than one.
        detail = C.measure(rows, trace | {"streak": trace["streak"] > 0},
                           truth, displayed, pred, noise, arm, cutoff)
        for period in ("early", "late", "whole"):
            group = detail[period]
            del group["after_noise"]  # Offsets after individual reversals overlap in a burst.
            for key in ("changes", "repeats", "s_returns"):
                timing(group[key], rows, duration)
        errors, observed = (np.count_nonzero(pred != y, axis=1) for y in (truth, displayed))
        detail["late"]["bursts"] = {
            str(size): burst_results(runs, size, kinds, expected, trace, duration, errors, observed)
            for size in (2, 3)}
        arms[arm] = detail
        events[arm] = [dict(window=i+1, slot=int(trace["event"][i]), trigger_kinds=kinds[i-3:i+1].tolist())
                       for i in np.flatnonzero(trace["event"] >= 0).tolist()]
    return dict(visits=rows, events=events, arms=arms, decision=decide(arms))


def indices(schedule, timeline):
    base = H.indices(schedule, timeline)
    following = np.flatnonzero(timeline["noise"])[:, None]+np.arange(9)
    return np.union1d(base, following.ravel())


def tables(out, cache, *, policies=data.REQUIRED, decide=decision, extra=None):
    schedule, n = D.schedule(), sum(D.COUNTS.values())
    actual = np.empty(n, np.uint8)
    for row in schedule:
        actual[row["start"]:row["stop"]] = D.KINDS.index(row["kind"])
    noise = data.noise()
    stream, views = load(cache, "stream"), load(cache, "views")
    duration = stream["length"].numpy().astype(np.int64)*4+8
    images = dict(opening=views["opening"].numpy(), last=views["last"].numpy(),
                  target=load(cache, "truth").numpy(), displayed=stream["pixels"][:, 6].numpy())
    default = load(cache, "default")["prediction"].numpy()
    traces, live, thresholds = {}, {}, []
    for arm in policies:
        folder = out/"Run"/arm
        trace, threshold = H.read_trace(folder, n)
        streak = load(folder, "controller")["streak"].numpy()
        require(streak.shape == (n,) and streak.dtype == np.int8 and
                ((streak >= 0) & (streak < policies[arm])).all(), "Invalid pending wins")
        traces[arm] = dict(**trace, streak=streak)
        thresholds.append(threshold)
        live[arm] = load(folder, "live").numpy()
    for pages in (*images.values(), *live.values(), default):
        require(pages.shape == (n,64,64) and pages.dtype == np.uint8, "Invalid image array")
    for i in range(0, n, 1024):
        sl = slice(i, i+1024)
        diff = (images["target"][sl] != images["displayed"][sl]).any(axis=(1,2))
        require(np.array_equal(diff, noise[sl]), "Displayed images changed outside plan")
    truth = _read(images["target"])
    displayed = truth.copy()
    displayed[noise] = _read(images["displayed"][noise])
    predictions = {}
    for arm in policies:
        frozen = np.flatnonzero(traces[arm]["route"] == -1)
        for i in range(0, len(frozen), 1024):
            j = frozen[i:i+1024]
            require(np.array_equal(live[arm][j], default[j]), "Altered frozen forecast")
        predictions[arm] = _read(live[arm])
    scores = summarize(schedule, traces, truth, displayed, predictions, noise, duration,
                       arms_to_score=policies, decide=decide)
    timeline = {k:np.stack([traces[a][k] for a in policies]) for k in (*H.FIELDS, "streak")}
    for k, labels in (("hits", truth), ("displayed_hits", displayed)):
        timeline[k] = np.stack([(predictions[a] == labels).sum(1) for a in policies]).astype(np.uint8)
    timeline.update(actual=actual, noise=noise, threshold=np.array(thresholds), duration=duration)
    if extra is not None:
        extra(timeline, scores, cache)
    index = indices(schedule, timeline)
    previews = {k:np.stack([x[index]]*len(policies)) for k,x in images.items()}
    previews["prediction"] = np.stack([live[arm][index] for arm in policies])
    if "band" in timeline:
        previews["opening"][:, :, -2:] = timeline["band"][:, index]
    save(out/"timeline.npz", timeline)
    save(out/"previews.npz", dict(index=index, **previews))
    archive(out/"visits.json", scores, False)
    for arm, row in scores["arms"].items():
        late = row["late"]
        print(arm, "late R/N", late["rn"]["errors"], "errors,",
              late["rn"]["false_switches"], "false switches, change frames", late["changes"]["frames"],
              flush=True)
    print("Decision", scores["decision"], flush=True)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "cache"):
        parser.add_argument("--"+key, type=Path, required=True)
    tables(**vars(parser.parse_args()))
