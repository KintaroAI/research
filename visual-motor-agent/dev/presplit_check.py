"""Task 00372. Recompute decision paths and audit delayed contributions by source tick."""
import argparse
from collections import deque
import json
from pathlib import Path

import numpy as np

import absence_check as A
import buffer_check as H
import circuit_check as U
import cohere_check as C
import envelope_check as E
from folio_check import require
from folio_eval import archive
import journey_check as J
import relative_check as X
import repack_check as D
import resident_check as R
import temper_check as M
import twokeys_check as K
import veto_check as Q

IDLE = 4
CAL = "8af4a6bc0d879883fd18c8d6a3815aa1e524047dbd86b946dc25641347129ec5"
ARRIVAL = {
    "clips.npy": "219f11fc4be7150792fcfb2242a57232e55f91f51d3162431b1af5214c04e8e6",
    "loss.npy": "ebd7ad604caddeaf4172ed3ab686be4976f33597cf6342546509a5b751a0a1ae",
    "stream.npz": "df255c2474d1ada9c5c9f4eff5edb4100f15f17054372ac4252309f1488e23d3",
    "Journey/selection.npz": "fca6c17315ecde0bade1b0e082f4c6c8e525c1949a7340b17aa5929a5644c325",
    "Journey/training.npz": "6c60d9cd0562ea5824b416946018b65cb0a4c58678aa46377e62a8bcabe7bda0",
    "Journey/events.npz": "286f09498562411753d49bae49a9f3e01180d2a11fddf08883a79713f436f943",
    "Journey/cold_rate.npy": "be0b68e88d609d420dca1360ad44cb2b43397ee63e93b76bcb6f4ee44a8209f8",
}
FAMILIAR = {
    "clips.npy": "fb5389ff393b76aa04459df2846fe9f5ad8eebc23668fe8f0d5da58bb2c0482e",
    "loss.npy": "dc0e1d4031d7c43fa46f362d83130714db2b87bac31f24b01c6c155da4cdd60d",
    "stream.npz": "d918129125e6a9dab3ac9c7622fd110deeb12c5f64ae8fa7f14951ce046009cc",
    "Cede/selection.npz": "c4b98437eed49b4ac1b6490ad8647bbd6c531b74833e77247c41ccdf2981fe1b",
    "Cede/training.npz": "96f49d0c53f65b9727b57943c2636243b9ab6d7f964e8323c0d607b08140c09d",
}


def route(features, flags, old, ticks):
    """Use an offline 64-row history to check the learner's one shared pre-split sum."""
    n = len(flags)
    s = np.vstack([old["sums"][-1], np.zeros_like(old["sums"][-1, :1])])
    width = s.shape[1]
    c, h = (np.r_[old[k][-1], np.int64(0)] for k in ("counts", "high"))
    m = np.r_[old["mapping"][-1], np.uint8(Q.REFUSE)]
    history = np.r_[old["chosen"][-31:], np.full(n, Q.REFUSE, np.uint8)]
    writes = np.full(n, IDLE, np.uint8)
    requests, rescued, split, rejected, added, promoted = np.zeros((6, n), bool)
    agreement, required, similarity, threshold = np.full((4, n), -1.)
    owner, event = -1, None
    window = deque(maxlen=64)
    tests = []
    refusal = age = 0

    def merge(block):
        # The split signature is already in the child at its first tick.
        rows = [(t, x) for t, x in block if t != event]
        return J.sum32((x for _, x in rows), width), sum(int(flags[t]) for t, _ in rows)

    def snapshot():
        block = list(window)
        wait = block[-refusal:] if refusal else []
        offset = age % (64 if event is None else 32)
        current = block[-offset:] if offset else []
        pending = []
        if event is None:
            current = current[:32]
        elif age >= 32:
            pending = block[len(block)-offset-32:len(block)-offset]
        work, seen = merge(current)
        held, earlier = merge(pending)
        return dict(sums=s.copy(), counts=c.copy(), high=h.copy(), mapping=m.copy(),
                    age=offset if event is None else age, flags=seen, pending_flags=earlier,
                    work=work, pending=held, waiting=refusal, agreement_sum=merge(wait)[0])

    saved = [snapshot()]
    for i, (x, flag) in enumerate(zip(features, flags, strict=True)):
        window.append((i, x.copy()))
        j, similarity[i], threshold[i], rescued[i] = X.admit(x, flag, s, c, h, history[i+30])
        requests[i] = event is None and flag and j == Q.REFUSE
        refusal = refusal+1 if requests[i] else 0
        if refusal == 32:
            refusal = 0
            k, a, b = C.test_block([z for _, z in list(window)[-32:]], s, c, h)
            agreement[i], required[i], rejected[i] = a, b, a < b
            tests.append(dict(first=i-30, last=i+1, parent=int(m[k]), agreement=a, required=b,
                              rejected=bool(rejected[i])))
            if not rejected[i]:
                owner, event, split[i] = int(m[k]), i, True
                require(owner < 3 and (writes[i-31:i] == IDLE).all(), "Invalid split")
                m[m == 3] = 4
                j, m[4] = 4, 3
                s[j] += x
                c[j] += 1
                h[j] += flag
                added[i] = True
        history[i+31] = j
        if j != Q.REFUSE and m[j] < (3 if event is None else 4):
            start = i if event is None else max(i, event+31)
            if (history[start:i+32] == j).all():
                writes[i] = m[j]
        if writes[i] == IDLE:
            age = 0
        else:
            age = age+1 if i and writes[i] == writes[i-1] else 1
        if age >= 64 and age % (64 if event is None else 32) == 0:
            promoted[i] = True
            total, positive = merge(list(window)[:32])
            s[j] += total
            h[j] += positive
            c[j] += 32-int(event == i-63)
            added[i-63:i-31] = True
        if i+1 in ticks:
            saved.append(snapshot())
    fields = {k: np.stack([snap[k] for snap in saved]) for k in saved[0]}
    record = dict(**fields, ticks=np.asarray(ticks, np.int64), chosen=history[31:], writes=writes,
                  similarity=similarity, threshold=threshold, rescued=rescued, split=split,
                  parent=np.int64(owner), cede=np.zeros(n, bool), requests=requests, promoted=promoted,
                  held=requests & ~split, agreement=agreement, required=required, rejected=rejected,
                  incorporated=added)
    return record, tests


def inputs(path, checks, arm, cutoff):
    for k, digest in checks.items():
        require(A.digest(path/k) == digest, "Different certified "+k)
    with np.load(path/arm/"selection.npz") as f:
        prior = dict(f)
    with np.load(path/arm/"training.npz") as f:
        np.testing.assert_array_equal(prior["writes"], f["chosen"], strict=True)
    with np.load(path/"stream.npz") as f:
        labels = f["labels"]
    n = len(labels)
    clips = np.load(path/"clips.npy", mmap_mode="r")[:n+28]
    flags = np.load(path/"loss.npy")[:n].sum(1) > cutoff
    return clips, flags, labels, prior


def rates(record):
    """Simulate cold-activation rates from the first change in optimizer storage."""
    w = record["writes"]
    event = np.flatnonzero(record["split"])
    cold = np.zeros(len(w), bool)
    if len(event):
        require(len(event) == 1 and record["parent"] in range(3), "Bad storage change")
        a = int(event[0])
        logs, _ = R.timeline(w[a:], (), IDLE, 0, (int(record["parent"]), 3), [0, 0], 0)
        cold[a:] = logs["cold"]
    return cold, M.rates(w, cold)


def coverage(prior, record, labels):
    """Count correct and wrong admissions using all 32 observed source frames."""
    raw, w = record["chosen"], record["writes"]
    n = len(w)
    pure = (np.lib.stride_tricks.sliding_window_view(np.r_[np.full(31, 4), labels], 32)
            == labels[:, None]).all(1)
    blocks = record["incorporated"]
    accepted = raw != Q.REFUSE
    private = accepted & (raw > 0)
    used = w != IDLE
    require(not (blocks & ~private).any(), "Added a refused or frozen signature")
    np.testing.assert_array_equal(np.bincount(raw[blocks], minlength=5),
                                  record["counts"][-1]-record["counts"][0])
    bad_key = raw != np.r_[R.KEY, -1][labels]
    bad_slot = w != np.r_[R.SLOT, IDLE][labels]
    status = H.ledger(np.r_[prior, w], IDLE)["status"][len(prior):]
    kept = status == H.STORED
    cold, reduced = rates(record)

    def tally(ix):
        def count(mask):
            return int((ix & mask).sum())
        return dict(n=int(ix.sum()), assigned=count(accepted), private=count(private),
                    additions=count(blocks), mixed_added=count(blocks & ~pure),
                    wrong_added=count(blocks & pure & bad_key), correct_added=count(blocks & pure & ~bad_key),
                    writes=count(used), mixed_writes=count(used & ~pure), wrong_writes=count(used & pure & bad_slot),
                    mixed_commits=count(kept & ~pure), wrong_commits=count(kept & pure & bad_slot),
                    retained=count(kept), cold=count(cold), ordinary=count(used & ~reduced),
                    reduced=count(reduced), rescued=count(record["rescued"]))

    by_world = {k: tally(labels == i) for i, k in enumerate(J.WORLDS) if (labels == i).any()}
    by_key = {str(i): tally(raw == i) for i in range(5)}
    split = np.flatnonzero(record["split"])
    pre = int(split[0]) if len(split) else n
    choices = {}
    for wname in R.WORLDS:
        reads = record[wname+"_route"]
        choices[wname] = dict(total=int(reads.size), counts=[np.bincount(a, minlength=5).tolist() for a in reads],
                              rescued=int(np.count_nonzero(reads != record["original_"+wname+"_route"])))
    return dict(**tally(np.ones(n, bool)), by_world=by_world, by_key=by_key,
                before=tally(np.arange(n) < pre), after=tally(np.arange(n) >= pre),
                open=choices, ticks=record["ticks"].tolist(), weight_writes=np.bincount(w, minlength=5).tolist(),
                split=pre+1 if len(split) else None, parent=int(record["parent"]),
                rejected=int(record["rejected"].sum()), requests=int(record["requests"].sum()),
                held=int(record["held"].sum()), promotions=int(record["promoted"].sum()))


def difference(current, original):
    require(current.shape == original.shape, "Different recording lengths")
    diff = np.flatnonzero(current != original)
    return dict(count=len(diff), first=int(diff[0])+1 if len(diff) else None)


def compare(current, original, worlds=R.WORLDS):
    np.testing.assert_array_equal(current["ticks"], original["ticks"], strict=True)
    stats = {key: difference(current[key], original[key]) for key in
             ("chosen", "writes", "rescued", "split", "requests", "incorporated") if key in original}
    stats["parent_changed"] = int(current["parent"]) != int(original["parent"])
    stats["cold"], stats["reduced"] = (difference(a, b)
                                         for a, b in zip(rates(current), rates(original), strict=True))
    reader = {}
    for w in worlds:
        route, weak = w+"_route", "original_"+w+"_route"
        q, p = current[route], original[route]
        changed = q != p
        change = np.argwhere(changed)
        fallback = (q != current[weak]) != (p != original[weak])
        reader[w] = dict(changed=int(changed.sum()), n=int(q.size),
                         by_tick=changed.sum(1).tolist(), fallback_changed=int(fallback.sum()),
                         original_changed=int(np.count_nonzero(current[weak] != original[weak])),
                         first_tick=int(current["ticks"][change[0, 0]]) if len(change) else None,
                         first_row=int(change[0, 1]) if len(change) else None)
    same_updates = not stats["parent_changed"] and not any(stats[k]["count"] for k in
                                                           ("writes", "cold", "reduced", "split"))
    changed = sum(row["changed"] for row in reader.values())
    return dict(**stats, open=reader, open_changed=changed, same_updates=same_updates,
                equivalent=same_updates and changed == 0)


def normalize(earlier):
    """Only the idle write sentinel changes. The base remains prediction index three."""
    n = len(earlier["writes"])
    require((earlier["writes"] <= 3).all() and not earlier["cede"].any(), "Unexpected 338 writer")
    return dict(earlier, writes=np.where(earlier["writes"] == 3, np.uint8(IDLE), earlier["writes"]),
                split=np.zeros(n, bool), parent=np.int64(-1))


def verdict(arms, comparisons):
    a, b = arms["Journey"], arms["Circuit"]
    clean = all(r["mixed_added"] == r["wrong_added"] == 0 for r in (a, b))
    access = all(b["by_key"][str(i)]["correct_added"] > 0 for i in (1, 2, 3))
    same = comparisons["Journey"]["equivalent"] and comparisons["Journey"]["chosen"]["count"] == 0
    return bool(clean and access and same and b["split"] is None
                and a["split"] is not None and a["split"] == arms["Prior"]["split"]
                and a["parent"] == arms["Prior"]["parent"])


def audit(out, journey, circuit, relative, nearby, parent, cal):
    require(A.digest(cal/"bounds.json") == CAL, "Different reference calibration")
    cutoff = json.loads((cal/"bounds.json").read_text())["thresholds"]["Maximum"]
    old = E.archived(relative/"Cede"/"selection.npz", U.SELECTION)
    prior = E.archived(relative/"Cede"/"training.npz", U.TRACE)["chosen"]
    np.testing.assert_array_equal(prior, old["writes"], strict=True)
    prior[prior == 3] = IDLE
    data = E.archived(parent/"keys.npz", E.KEYS)
    queries = {w: data[w] for w in ("A", "Discs", "D")}
    for w, path in (("E", "letter_keys.npy"), ("F", "nearby_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(A.digest(nearby/path) == D.SHA[path], "Different open history "+w)
        queries[w] = np.load(nearby/path)
    arms, comparisons = {}, {}
    for label, path, digests, arm in (("Journey", journey, ARRIVAL, "Journey"),
                                      ("Circuit", circuit, FAMILIAR, "Cede")):
        clips, flags, labels, reference = inputs(path, digests, arm, cutoff)
        ticks = tuple(reference["ticks"].tolist())
        guarded, tests = route(A.features(clips, len(flags)), flags, old, ticks)
        D.lookup(guarded, queries)
        K.selection(out/label/"selection.npz", guarded)
        arms[label] = dict(coverage(prior, guarded, labels), tests=tests)
        if label == "Journey":
            baseline = reference
            cold, reduced = rates(reference)
            with np.load(journey/"Journey/events.npz") as f:
                np.testing.assert_array_equal(cold, f["cold"], strict=True)
            np.testing.assert_array_equal(reduced, np.load(journey/"Journey/cold_rate.npy"), strict=True)
            arms["Prior"] = coverage(prior, baseline, labels)
        else:
            baseline, tests = J.route(A.features(clips, len(flags)), flags, old, ticks)
            D.lookup(baseline, queries)
            K.selection(out/"Original/selection.npz", baseline)
            arms["Original"] = dict(coverage(prior, baseline, labels), tests=tests)
            previous = normalize(reference)
            comparisons["Original_to_338"] = compare(baseline, previous, U.WORLDS)
            comparisons["Circuit_to_338"] = compare(guarded, previous, U.WORLDS)
            if not baseline["split"].any():
                for k in D.FIELDS:
                    np.testing.assert_array_equal(baseline[k][:, :4], previous[k], strict=True)
        comparisons[label] = compare(guarded, baseline)
        print(label, "release, correct additions, altered choices, writes and reads",
              arms[label]["split"], arms[label]["correct_added"], comparisons[label]["chosen"]["count"],
              comparisons[label]["writes"]["count"], comparisons[label]["open_changed"], flush=True)
    report = dict(arms=arms, comparison=comparisons, advance=verdict(arms, comparisons),
                  temporary_bytes=4096*4, before=D.budget(3)["arrays"], after=D.budget(4)["arrays"]+32768)
    archive(out/"summary.json", report, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "journey", "circuit", "relative", "nearby", "parent", "cal"):
        parser.add_argument("--"+name, type=Path, required=True)
    audit(**vars(parser.parse_args()))
