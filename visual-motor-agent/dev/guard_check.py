"""Task 00358. Reconstruct routing, attribute confirmed windows and compare the archived readers."""
import argparse
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

import absence_check as A
from absence_inputs import CAL, KEYS, verify
import buffer_check as H
from folio_eval import archive, decode
import nearby_check as N
from priming_audit import require
import relative_check as R
import resident_check as U
from veto_eval import fingerprint


BASE = "cedefe37a1b0949467888ad5b8b0f470eab9387a57a0abb3af3b6e62d5484b24"
SLOTS = ("Breakout", "D", "E", "F")
WORLDS = ("A", "Discs", "D", "E", "Breakout", "F")
TICKS = (0, 500, 3000, 6000, 12000, 24000, 28000, 32000, 36000, 40000, 44000, 48000)
LIMITS = dict(joint=60, D=80, E=80, Discs=45, DF=60, paddle=70)


def load(path):
    with np.load(path) as f:
        return dict(f)


def blocked(vectors):
    """An offline sum of a recorded block, with float32 rounding at each addition."""
    total = np.zeros(4096, np.float32)
    for x in vectors:
        total += x
    return total


def replay(features, flags, opening, ticks, eligible, guard):
    sums, counts, high, mapping = (opening[k][-1].copy() for k in ("sums", "counts", "high", "mapping"))
    idle = len(mapping)-1
    n = len(flags)
    chosen = np.full(n, 255, np.uint8)
    previous = int(opening["chosen"][-1])
    writes = np.full(n, idle, np.uint8)
    similarity, threshold = np.empty((2, n))
    rescued, promoted = np.zeros((2, n), bool)
    # Reconstruct the writer using a rolling 32-proposal window. Attribution
    # is derived separately below from the ledger of uninterrupted runs.
    history = np.r_[opening["chosen"][-31:], chosen]
    start, work, waiting = 0, [], []
    states = []
    for i in range(n+1):
        if i in ticks:
            states.append((sums.copy(), counts.copy(), high.copy(), mapping.copy(),
                           blocked(work), blocked(waiting), i-start,
                           int(flags[i-len(work):i].sum()),
                           int(flags[i-len(work)-len(waiting):i-len(work)].sum())))
        if i == n:
            break
        x = next(features)
        j, similarity[i], threshold[i], rescued[i] = R.admit(x, flags[i], sums, counts, high, previous)
        history[i+31] = chosen[i] = previous = j
        if j != 255 and (history[i:i+32] == j).all():
            writes[i] = mapping[j]
        if not guard:
            if j != 255 and mapping[j] in eligible:
                sums[j] += x
                counts[j] += 1
                high[j] += flags[i]
            continue
        if writes[i] not in eligible:
            start, work, waiting = i+1, [], []
            continue
        if not i or writes[i] != writes[i-1]:
            start, work, waiting = i, [], []
        work.append(x.copy())
        if len(work) == 32:
            if waiting:
                sums[j] += blocked(waiting)
                counts[j] += 32
                high[j] += flags[i-63:i-31].sum()
                promoted[i] = True
            waiting, work = work, []
    names = ("sums", "counts", "high", "mapping", "work", "pending", "age", "flags", "pending_flags")
    arrays = {k: np.stack(v) for k, v in zip(names, zip(*states), strict=True) if guard or k in names[:4]}
    arrays.update(ticks=np.asarray(ticks, np.int64), chosen=chosen, writes=writes, threshold=threshold,
                  similarity=similarity, rescued=rescued)
    if guard:
        valid = np.where(np.isin(writes, eligible), writes, idle)
        incorporated = H.ledger(valid, idle)["status"] == H.STORED
        require(incorporated.sum() == 32*promoted.sum(), "Wrong confirmation count")
        arrays.update(incorporated=incorporated, promoted=promoted)
    return arrays


def check(record, saved, queries):
    for w, q in queries.items():
        # The F checker implements the same read for arbitrary visual signatures.
        test = record.copy()
        N.lookup(test, q)
        for prefix in ("", "original_"):
            record[prefix+w+"_route"] = test[prefix+"F_route"]
    for k, expected in record.items():
        if k in ("similarity", "threshold"):
            np.testing.assert_allclose(saved[k], expected, atol=3e-7, rtol=0, strict=True, err_msg=k)
        else:
            np.testing.assert_array_equal(saved[k], expected, strict=True, err_msg=k)


def angle(a, b):
    if np.array_equal(a, b):
        return 0.
    a, b = a.astype(float), b.astype(float)
    dot = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(dot, -1., 1.))))


def contributions(record, prior, labels, eligible):
    idle = record["mapping"].shape[1]-1
    writes, keys = record["writes"], record["chosen"]
    mapping = record["mapping"][0]
    selected = np.where(keys == 255, 255, mapping[np.minimum(keys, idle)])
    used = record.get("incorporated", np.isin(selected, eligible))
    # Include the inherited weight streak but assign credit only to new observations.
    retained = H.ledger(np.r_[prior, writes], idle)["status"][-len(labels):] == H.STORED
    all_labels = np.r_[np.full(31, 4 if idle == 3 else 5), labels]
    windows = np.lib.stride_tricks.sliding_window_view(all_labels, 32)
    pure = (windows == labels[:, None]).all(1)
    mixed_key = (windows[:, :24] != windows[:, :1]).any(1)
    by_slot = {}
    for i, name in enumerate(SLOTS[:idle]):
        j = int(np.flatnonzero(mapping == i).item())
        added = used & (selected == i)
        right = pure & (labels == WORLDS.index(name))
        require(added.sum() == record["counts"][-1, j]-record["counts"][0, j], "Wrong key total")
        by_slot[name] = dict(correct=int((added & right).sum()), wrong=int((added & pure & ~right).sum()),
                             mixed=int((added & ~pure).sum()), mixed_input=int((added & mixed_key).sum()),
                             angle=angle(record["sums"][0, j], record["sums"][-1, j]),
                             retained=int((retained & (writes == i) & right).sum()),
                             writes=int((writes == i).sum()))
    totals = {k: sum(v[k] for v in by_slot.values()) for k in ("correct", "wrong", "mixed", "mixed_input")}
    return dict(**totals, by_slot=by_slot)


def compare(before, after):
    result = dict(first_query=None, queries_changed=0)
    for key in ("writes", "chosen"):
        diff = np.flatnonzero(before[key] != after[key])
        result[key+"_changed"] = len(diff)
        result["first_"+("write" if key == "writes" else "chosen")] = int(diff[0])+1 if len(diff) else None
    for i, tick in enumerate(before["ticks"]):
        for w in WORLDS:
            old, new = (x[w+"_route"][i] for x in (before, after))
            diff = np.flatnonzero(old != new)
            result["queries_changed"] += len(diff)
            if len(diff) and result["first_query"] is None:
                j = int(diff[0])
                result["first_query"] = dict(tick=int(tick), world=w, row=j,
                                             before=int(old[j]), after=int(new[j]))
    result["equivalent"] = result["queries_changed"] == result["writes_changed"] == 0
    return result


@lru_cache(maxsize=64)
def decode_slot(root, token, w):
    with np.load(root/"forecasts"/f"{token}.npz") as f:
        images = f[w+"_pixels"].reshape(7, 128, 64, 64)
    return decode(images, np.broadcast_to(np.arange(16), (7, 128, 16)))[0].reshape(896, 16)


def rescore(root, values, i, old, new, original):
    """Recompute F-only differences from the archived candidate images."""
    for w in WORLDS:
        if w != "F":
            np.testing.assert_array_equal(old[w+"_route"][i], new[w+"_route"][i], strict=True)
    names = [fingerprint(x) for x in values]+[BASE]
    truth = dict(D=np.tile(N.G.IDS[N.X.letters("D")[3]], (7, 1)), F=N.questions(N.rule())[1])

    def answer(w, route):
        result = np.empty((896, 16), np.uint8)
        for j in np.unique(route):
            ix = route == j
            result[ix] = decode_slot(root, names[j], w)[ix]
        return result

    d = answer("D", old["D_route"][i])
    result = deepcopy(original)
    for data in (old, new):
        route = data["F_route"][i]
        pct, hits = N.joint(d, answer("F", route), truth)
        result["pct"].update(pct)
        result["DF"] = hits
        result["choice"]["F"] = np.bincount(route, minlength=len(names)).tolist()
        if data is old:
            require(result == original, "Recount of the original F query failed")
    return result


def grade(row):
    rates = dict(row["pct"], paddle=100*row["paddle"]["hits"]/row["paddle"]["n"])
    return dict(row, failed=[k for k, v in LIMITS.items() if rates[k] < v])


def readings(root, arm, old, new, same_writes):
    earlier = json.loads((root/"summary.json").read_text())["arms"][arm]
    baseline, scores = {}, {}
    for i, tick in enumerate(old["ticks"]):
        t = str(tick)
        baseline[t] = {}
        if same_writes:
            scores[t] = {}
        for label, key, store, prefix in (("live", "rows", "", ""), ("permanent", "permanent",
                                                                      "slow_", "permanent_")):
            row = json.loads((root/arm/f"{prefix}score_{t}.json").read_text())["Key"]
            require(earlier[key][t]["Key"] == row, "Prior scores differ from verified summary")
            baseline[t][label] = grade(row)
            require(earlier[key][t]["failed"] == baseline[t][label]["failed"], "Different floor test")
            if same_writes:
                changed = [w for w in WORLDS if not np.array_equal(old[w+"_route"][i], new[w+"_route"][i])]
                if changed:
                    require(changed == ["F"], "Unverified readout difference beyond F")
                    with np.load(root/arm/f"{store}{t}.npz") as f:
                        row = rescore(root, f["values"], i, old, new, row)
                scores[t][label] = grade(row)
    return baseline, scores


def branch(out, name, root, arm, prior, parent, limit, ticks, eligible):
    old = load(root/arm/"selection.npz")
    new = load(out/name/"selection.npz")
    opening = load(prior/"Cede/selection.npz")
    n = ticks[-1]
    clips = np.load(root/"clips.npy", mmap_mode="r")
    loss = np.load(root/"loss.npy")[:n]
    require(loss.shape == (n, 2) and np.isfinite(loss).all(), "Missing reference outcomes")
    with np.load(verify(parent/"keys.npz", KEYS)) as f:
        queries = {w: f[w] for w in ("A", "D", "Discs")}
    for w, file in (("E", "letter"), ("F", "nearby"), ("Breakout", "breakout")):
        queries[w] = np.load(root/f"{file}_keys.npy")
    for data, guard in ((old, False), (new, True)):
        rec = replay(A.features(clips[:n+28], n), loss.sum(1) > limit, opening, ticks, eligible, guard)
        check(rec, data, queries)
    with np.load(root/arm/"training.npz") as f:
        np.testing.assert_array_equal(f["chosen"], old["writes"], strict=True)
    if name == "Arrival":
        labels = np.full(n, 5, np.uint8)
    else:
        labels = np.repeat(U.order(), 800)
        with np.load(root/"stream.npz") as f:
            np.testing.assert_array_equal(labels, f["labels"], strict=True)
    result = compare(old, new)
    for k, data in (("Immediate", old), ("Guard", new)):
        result[k] = contributions(data, opening["writes"], labels, eligible)
    baseline, scores = readings(root, arm, old, new, result["writes_changed"] == 0)
    protected = not (result["Guard"]["wrong"] or result["Guard"]["mixed"])
    old_counts, new_counts = (result[k]["by_slot"] for k in ("Immediate", "Guard"))
    retained = all(100*new_counts[w]["retained"] >= 95*old_counts[w]["retained"] for w in old_counts)
    return dict(result, baseline_scores=baseline, scores=scores, protected=protected, retained=retained,
                promotions=int(new["promoted"].sum()), passed=protected and retained and result["equivalent"])


def audit(out, nearby, resident, relative, repack, parent, cal):
    limit = json.loads(verify(cal/"bounds.json", CAL).read_text())["thresholds"]["Maximum"]
    results = {}
    for name, root, arm, prior, ticks, slots in (
            ("Arrival", nearby, "Cede", relative, TICKS[:4], (0, 1, 2)),
            ("Return", resident, "Replace", repack, TICKS, (1, 3))):
        row = branch(out, name, root, arm, prior, parent, limit, ticks, slots)
        results[name] = row
        print(name, "writes changed", row["writes_changed"], "queries changed", row["queries_changed"],
              "guard", row["Guard"], flush=True)
    archive(out/"summary.json", dict(results=results, advance=all(r["passed"] for r in results.values())),
            False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "nearby", "resident", "relative", "repack", "parent", "cal"):
        p.add_argument("--"+k, type=Path, required=True)
    audit(**vars(p.parse_args()))
