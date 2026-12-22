"""Task 00347. Audit capacity allocation, four-key retrieval and buffered updates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import contest_check as J
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import return_check as R
import spread_check as S
import synapse_check as Y
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Loaded", "Empty")
EMPTY = 255
# Unchanged vm241 base view independently recorded in both vm324 and vm325.
BASE_VIEW = "9e63b87417c17c4c1515c707893feaa36f89f04e4ed78f56119176d69ab7582c"


def free(mapping, counts, high, unusual):
    """Return a prospective key and slot. A new low-error key reuses the first low slot."""
    available = np.flatnonzero(mapping == EMPTY)
    if not len(available):
        return None
    familiar = np.flatnonzero((counts > 0) & (2*high <= counts))
    if len(familiar) and not unusual:
        slot = int(mapping[familiar[0]])
    else:
        unused = sorted(set(range(3))-set(mapping))
        if not unused:
            return None
        slot = unused[0]
    return int(available[0]), slot


def route(keys, flags, loaded, ticks, arm):
    """Start at the first complete context. Previous proposals are never inherited."""
    end = ticks[-1]
    require(len(flags) == end-31 and ticks[0] == 0 and arm in ARMS, "Bad route schedule")
    sums, counts, high = (loaded[k][0].copy() for k in ("sums", "counts", "high"))
    mapping = loaded["mapping"].copy()
    if arm == "Empty":
        for array in (sums, counts, high):
            array.fill(0)
        mapping.fill(EMPTY)
    snapshots = []
    def snapshot():
        snapshots.append((sums.copy(), counts.copy(), high.copy(), mapping.copy()))
    snapshot()
    chosen = np.full(end, EMPTY, np.uint8)
    writes = np.full(end, 3, np.uint8)
    similarity, threshold = np.full(end, -1.), np.full(end, .5)
    requests, held = np.zeros((2, end), bool)
    previous = EMPTY
    proposal, streak = None, 0
    for i, (x, unusual) in enumerate(zip(keys, flags, strict=True), 31):
        key, similarity[i], threshold[i] = B.admit(x, unusual, sums, counts, high, previous, True, .05)
        if key == EMPTY:
            candidate = free(mapping, counts, high, unusual)
            token = None if candidate is None else ("new", bool(unusual), *candidate)
        else:
            token = ("known", int(key))
        if token != proposal:
            streak = 0
        proposal = token
        streak += 1
        if token is not None and token[0] == "new":
            requests[i] = True
            if streak == 32:
                _, _, key, slot = token
                mapping[key] = slot
                proposal = ("known", key)
            else:
                held[i] = True
        previous = chosen[i] = key
        if key != EMPTY:
            sums[key] += x
            counts[key] += 1
            high[key] += unusual
            if streak >= 32:
                writes[i] = mapping[key]
        if i+1 in ticks:
            snapshot()
    sums, counts, high, mapping = map(np.stack, zip(*snapshots, strict=True))
    return dict(chosen=chosen, similarity=similarity, threshold=threshold, requests=requests,
                held=held, ticks=np.asarray(ticks, np.int64), sums=sums, counts=counts,
                high=high, mapping=mapping), writes


def lookup(record, cases):
    """A missing key maps directly to the untouched base slot for prediction."""
    sums, mapping = record["sums"], record["mapping"]
    empty = (record["counts"] == 0).all(1)
    for w in Y.WORLDS:
        raw = S.classify(cases[w], sums.astype(np.float64))
        mapped = np.take_along_axis(mapping, raw, axis=1)
        raw[empty], mapped[empty] = EMPTY, 0
        require((mapped < 3).all(), "Attempted read from empty key")
        record["raw_"+w+"_route"], record[w+"_route"] = raw, mapped


def trace(folder, source, ticks, movie, writes):
    expected = dict(arm=folder.name, source=source, source_arm="Base", seed=342, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=source["sha256"], private=15808,
                    shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong training metadata")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[31:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all()
            and (writes[:31] == 3).all(), "Invalid training costs or warm-up")
    return costs, info["device"]


def pure_windows(labels):
    rows = np.lib.stride_tricks.sliding_window_view(labels, 32)
    return np.r_[np.zeros(31, bool), (rows == rows[:, :1]).all(1)]


def mapped(raw, mapping):
    slots = np.full_like(raw, EMPTY)
    use = raw != EMPTY
    slots[use] = mapping[raw[use]]
    require((slots[use] < 3).all(), "Unknown assignment")
    return slots


def count(v, n):
    return np.bincount(v, minlength=n)[:n].tolist()


def allocation(record, labels, writes):
    raw = record["chosen"]
    pure = pure_windows(labels)
    mapping = record["mapping"][-1]
    first, allocated = [], []
    for j in range(4):
        use = np.flatnonzero(raw == j)
        first.append(int(use[0]+1) if len(use) else -1)
        allocated.append(0 if record["mapping"][0, j] != EMPTY else first[-1])
    slots = mapped(raw, mapping)
    require(np.all(slots[writes < 3] == writes[writes < 3]), "Wrong slot")
    table = np.array([count(raw[pure & (labels == i)], 4) for i in range(4)])
    # Descriptive retrieval labels only, inferred after the stream from pure exposures.
    identity = np.where(table.max(0) > 0, table.argmax(0), -1)
    detail = {}
    for i, w in enumerate(R.WORLDS):
        expected = np.flatnonzero(identity == i)
        destinations = np.unique(mapping[expected])
        key = record["raw_"+w+"_route"]
        slot = record[w+"_route"]
        recognized = key != EMPTY
        detail[w] = dict(keys=expected.tolist(), slots=destinations.tolist(),
                         by_key=[count(x, 4) for x in key], by_slot=[count(x, 3) for x in slot],
                         correct_key=np.isin(key, expected).sum(1).tolist(),
                         correct_slot=(recognized & np.isin(slot, destinations)).sum(1).tolist())
    return dict(first=first, allocated=allocated, mapping=mapping.tolist(), table=table.tolist(),
                requests=int(record["requests"].sum()), held=int(record["held"].sum()), retrieval=detail)


def summarize(rows, visible, record, writes, labels, ticks):
    raw = record["chosen"]
    labels = labels[:ticks[-1]]
    selector = dict(record, chosen=mapped(raw, record["mapping"][-1]))
    result = H.summarize(rows, visible, selector, writes, labels, ticks)
    # H.summarize assumes preceding E for a complete 32-frame window from the first
    # tick. Here the opening 31 are unavailable and cannot count as mixed refusals.
    mixed = result["coverage"]["mixed"]
    for k in ("total", "refused"):
        mixed[k] -= 31
    pure = pure_windows(labels)
    status = H.ledger(writes, 3)["status"]
    commits = status == H.STORED
    require(mixed["committed"] == int((commits & ~pure).sum()), "Mixed commit count")
    for i, world in enumerate(R.WORLDS):
        require(result["coverage"][world]["committed"] == int((commits & pure & (labels == i)).sum()),
                "Pure commit count")
    for t in ticks:
        row = rows[str(t)]
        row["warmup"] = min(t, 31)
        row["refusals"] -= row["warmup"]+int(record["held"][:t].sum())
        row["held"] = int(record["held"][:t].sum())
        row["requests"] = int(record["requests"][:t].sum())
    for i, world in enumerate((*R.WORLDS, "mixed")):
        idx = (pure & (labels == i)) if i < 4 else ~pure & (np.arange(len(labels)) >= 31)
        part = result["coverage"][world]
        part["held"] = int(record["held"][idx].sum())
        part["refused"] -= part["held"]
        require(part["total"] == part["accepted"]+part["refused"]+part["held"], "Proposal accounting")
    result["refusals"] = rows[str(ticks[-1])]["refusals"]
    all_worlds = all(result["coverage"][w]["committed"] for w in R.WORLDS)
    six = rows["6000"]["Key"]["pct"]
    proceed = min(six["D"], six["E"]) >= 30 and six["Discs"] >= 40
    result.update(all_worlds=all_worlds, advance=result["sustained"] and all_worlds,
                  proceed=proceed, warmup=31, **allocation(record, labels, writes))
    return result


def decision(reports, end):
    proceed = any(reports[a]["proceed"] for a in ARMS)
    require(end == 6000 or proceed, "Both arms failed the screen")
    return dict(arms=reports, end=end, proceed=proceed, advance=reports["Empty"]["advance"])


def equivalent(writes, costs, visible, slow, hashes, ticks):
    """If the two schedules differ only by slot names, compare all resulting states."""
    first, second = ARMS
    perm = {}
    for a in range(3):
        roles = np.unique(writes[second][writes[first] == a])
        if len(roles) == 0:
            continue
        if len(roles) != 1 or roles[0] >= 3:
            return None
        perm[a] = int(roles[0])
    if len(set(perm.values())) != len(perm):
        return None
    remaining = iter(sorted(set(range(3))-set(perm.values())))
    order = [perm[j] if j in perm else next(remaining) for j in range(3)]
    if not np.array_equal(np.array(order+[3])[writes[first]], writes[second]):
        return None
    np.testing.assert_array_equal(costs[first], costs[second], strict=True)
    require(set(hashes[first]) == set(hashes[second]), "Unequal block timing")
    for t in hashes[first]:
        np.testing.assert_array_equal(hashes[first][t], hashes[second][t], strict=True)
    for t in ticks:
        for bank in (visible, slow):
            for a, b in zip(bank[first][t], bank[second][t], strict=True):
                np.testing.assert_array_equal(a, b[order], strict=True)
    return order


def audit(out, previous, split, parent, cal, letter, vision, discs, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected loaded and empty routers")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in R.SAVES if t <= end)
    data = Q.arrays(previous, K.SOURCES)
    labels = E.archived(previous/"stream.npz", H.STREAM)["labels"]
    loaded = E.archived(split/"Split"/"selection.npz", J.SELECT)
    np.testing.assert_array_equal(loaded["mapping"], K.MAPPING, strict=True)
    require((loaded["counts"][0] > 0).all(), "Incomplete loaded opening")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    flags = data["loss"][31:end].sum(1) > bounds["thresholds"]["Maximum"]
    base, source = V.original(discs, 960000)
    require(json.loads((letter/"Steady"/"info.json").read_text())["source"] == source,
            "Different frozen base")
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = (np.repeat(base["weights"].numpy()[None, ids], 3, axis=0),
               np.repeat(base["moments"].numpy()[:, ids][None], 3, axis=0),
               np.full(3, base["updates"], np.int64))
    cases, histories, etruth = B.questions(parent, model)
    np.testing.assert_allclose(np.load(out/"letter_keys.npy"), cases["E"], atol=1e-10, rtol=1e-10, strict=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    devices, writes, costs, selectors, hashes, visible, slow = {}, {}, {}, {}, {}, {}, {}
    for arm in arms:
        folder = out/arm
        keys = A.features(data["clips"][31:end+28], end-31)
        record, writes[arm] = route(keys, flags, loaded, ticks, arm)
        lookup(record, cases)
        K.selection(folder/"selection.npz", record)
        selectors[arm] = record
        costs[arm], devices[arm] = trace(folder, source, ticks, data["frames"], writes[arm])
        hashes[arm] = H.blocks(folder, writes[arm], 3)
        saved = H.snapshots(folder, ticks, ids, initial, writes[arm], hashes[arm])
        visible[arm], slow[arm], _ = saved
        print(arm, "Verified allocation, proposals, updates and rollback", record["mapping"][-1], flush=True)
        if replay:
            # The first write is no earlier than 63, so the replay cannot use the old E frames.
            require((writes[arm][:62] == 3).all(), "Opening wait violated")
            H.replay_prefix(codec, net, base, ids, initial, data["frames"], writes[arm],
                            costs[arm], saved, hashes[arm])
            print(arm, "Independent replay matched through 1000", flush=True)
    require(len(set(devices.values())) == 1, "Different devices")
    same = equivalent(writes, costs, visible, slow, hashes, ticks)
    token = Q.fingerprint(initial[0][0])
    E.archived(out/"forecasts"/f"{token}.npz", BASE_VIEW)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, {a: out/a for a in arms}, model, base, ids, visible, ticks, histories, workers)
    results = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, visible[arm], selectors[arm], decoded, truth)
        results[arm] = summarize(rows, visible[arm], selectors[arm], writes[arm], labels, ticks)
        print(arm, "Allocation times, 6k pass, late failures", results[arm]["allocated"],
              results[arm]["proceed"], results[arm]["failed"], flush=True)
    result = decision(results, end)
    result.update(device=devices[arms[0]], block=H.BLOCK, permutation=same)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "split", "parent", "cal", "letter", "vision", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
