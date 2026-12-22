"""Task 00345. Audit block competition on the saved four-key return trajectory."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import buffer_check as H
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import packed_check as P
import return_check as R
import synapse_check as Y
import transition_check as T
import twokeys_check as K
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Ranked", "Reverse")
PRIOR = "01146dca0469dec80e22a598cefef478572abaf30878421aa1166ba6724225d9"
SELECT = "2b4250c94b1cfd8a83e4bf80b48565d18d209bfa40835560b4d8324c90c987f8"
TRACE = "d338a63d2d25242744777b1721fb165e41f7b44149696cc957d5aa1c816cbc56"
BLOCKS = "28066f26858f220de745d132eb64eb839da952bbe4bcf181fad1182e61263928"


def groups(net, ids):
    """Assign only private coordinates to blocks by their full parameter names."""
    result = np.zeros(len(ids), np.uint8)
    start = 0
    for name, p in net.named_parameters():
        root, part, *_ = name.split(".")+[""]
        number = int(part)+1 if root == "blocks" else {
            "when": 7, "where": 7, "blank": 7, "inp": 7, "out": 8, "norm": 8
        }[root]
        end = start+p.numel()
        result[np.searchsorted(ids, start):np.searchsorted(ids, end)] = number
        start = end
    require(set(result) == set(range(1, 9)) and (np.bincount(result)[1:7] == 2496).all(),
            "Wrong private block sizes")
    return result


def masks(group, second):
    require(second.shape == (2, len(group)) and np.isfinite(second).all() and (second >= 0).all(),
            "Expected second moments of both original familiar slots")
    mass = np.column_stack([second[:, group == b].sum(1, dtype=np.float64) for b in range(1, 7)])
    require((mass > 0).all(), "Missing demand in a block")
    frac = mass/mass.sum(1, keepdims=True)
    ratio = frac[0]/frac[1]
    order = np.argsort(-ratio, kind="stable")+1
    ranked = np.ones((4, len(group)), bool)
    ranked[0], ranked[2] = np.isin(group, order[:3]), np.isin(group, order[3:])
    return ratio, dict(Ranked=ranked, Reverse=ranked[[2, 1, 0, 3]])


def reference(split, prefix, end, ticks):
    """Use only the first 'end' assignments. Wait in key space, then convert to slots."""
    record = E.archived(split/"selection.npz", SELECT)
    record = {k: x if k == "mapping" else x[:end if len(x) == 48000 else len(ticks)]
              for k, x in record.items()}
    np.testing.assert_array_equal(record["ticks"], np.asarray(ticks, np.int64), strict=True)
    np.testing.assert_array_equal(record["mapping"], K.MAPPING, strict=True)
    raw, writes, _ = K.schedule(prefix, record["chosen"])
    trace = E.archived(split/"training.npz", TRACE)
    np.testing.assert_array_equal(writes, trace["chosen"][:end], strict=True)
    blocks = E.archived(split/"blocks.npz", BLOCKS)
    hashes = {int(t): h for t, h in zip(blocks["tick"], blocks["sha256"], strict=True) if t <= end}
    require(set(hashes) == set(H.ledger(writes, 3)["tick"]), "Split timing changed")
    return record, raw, writes, trace["losses"][:end], hashes


def trace(folder, parent, source, ticks, movie, record, writes, group, ratio, mask):
    expected = dict(arm=folder.name, source=source, source_arm=parent.name, seed=342, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(parent/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong settings")
    for name, items in (("selection", record), ("mask", dict(groups=group, ratio=ratio, writable=mask))):
        with np.load(folder/f"{name}.npz") as f:
            require(set(f) == set(items), f"Unexpected {name} fields")
            for k, x in items.items():
                if k == "ratio":
                    np.testing.assert_allclose(f[k], x, atol=0, rtol=1e-12, strict=True)
                else:
                    np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(), "Bad update losses")
    return costs, info["device"]


def frozen(before, after, editable):
    for a, b in zip(before[:2], after[:2], strict=True):
        np.testing.assert_array_equal(a[..., ~editable], b[..., ~editable], strict=True)


def protected(saved, raw, writes, mask, ticks):
    """Check both moments and the value against exactly the keys contributing to each state."""
    visible, slow, pending = saved
    previous = 0
    stored = np.zeros(len(writes), bool)
    for t in ticks:
        plan = H.ledger(writes[:t], 3)
        status = plan["status"]
        current = status == H.STORED
        require(np.all(current[stored[:t]]), "A committed update disappeared")
        new_keys = np.unique(raw[:t][current & ~stored[:t] & (writes[:t] == 2)])
        frozen(H.row(slow[previous], 2), H.row(slow[t], 2), mask[new_keys].any(0))
        if plan["active"] == 2:
            keys = np.unique(raw[:t][status == H.LIVE])
            require(len(keys) == 1 and keys[0] in (0, 2), "Multiple keys in one live tail")
            editable = mask[keys[0]]
            frozen(H.row(slow[t], 2), H.row(visible[t], 2), editable)
            if plan["pending"] is not None:
                frozen(H.row(slow[t], 2), pending[t], editable)
        previous, stored[:t] = t, current


def untouched(saved, ref, hashes, base_hashes, costs, baseline, writes, ticks):
    """The D and E losses, pending blocks, visible and permanent states must all match Split."""
    unchanged = writes != 2
    unchanged[np.flatnonzero(~unchanged)[0]] = True  # first familiar forward, before masking
    np.testing.assert_array_equal(costs[unchanged], baseline[unchanged], strict=True)
    require(set(hashes) == set(base_hashes), "Mismatched pending blocks")
    for t, digest in hashes.items():
        if writes[t-1] != 2:
            np.testing.assert_array_equal(digest, base_hashes[t], strict=True)
    for t in ticks:
        for branch, old in zip(saved[:2], ref[:2], strict=True):
            for j in (0, 1):
                T.equal_state(H.row(branch[t], j), H.row(old[t], j))
        if t and writes[t-1] != 2:
            T.equal_state(saved[2][t], ref[2][t])


def segment(codec, net, base, ids, start, frames, editable):
    """Replay only unlocked coordinates, binding the rest to their current inherited values."""
    v, m, step = start
    frozen_ids = torch.from_numpy(ids[~editable])
    fixed = base["weights"].index_copy(0, frozen_ids, torch.from_numpy(v[~editable]))
    active = v[editable], m[:, editable], step
    x, y, costs = P.replay(codec, net, dict(base, weights=fixed), ids[editable], active, frames, A.LR)
    values, moments = v.copy(), m.copy()
    values[editable], moments[:, editable] = x, y
    return (values, moments, np.int64(step+len(frames)-31)), costs


def replay_prefix(codec, net, base, ids, initial, movie, raw, writes, costs, mask, saved, hashes):
    """Rebuild the first A and Discs visits with full per-tensor AdamW and committed restarts."""
    times = (500, 1000, 2000)
    trajectory = {}
    visible, slow, pending = saved
    for a, b, j in H.spans(writes[:times[-1]], 3):
        key = raw[a]
        require((raw[a:b] == key).all() and K.MAPPING[key] == j, "Invalid writer in uninterrupted run")
        prior = H.ledger(writes[:a], 3)["confirmed"][j]
        start = H.row(initial, j) if prior is None else trajectory[prior]
        ends = set(range(a+H.BLOCK, b+1, H.BLOCK)) | {b} | {t for t in times if a < t <= b}
        lo = a
        for hi in sorted(ends):
            start, losses = segment(codec, net, base, ids, start, movie[lo:hi+31].copy(), mask[key])
            np.testing.assert_array_equal(losses, costs[lo:hi], strict=True)
            trajectory[hi] = start
            if hi in hashes:
                np.testing.assert_array_equal(H.digest(*start), hashes[hi], strict=True)
            lo = hi
    for t in times:
        p = H.ledger(writes[:t], 3)
        for j, when in enumerate(p["confirmed"]):
            expected = H.row(initial, j) if when is None else trajectory[when]
            T.equal_state(H.row(slow[t], j), expected)
            T.equal_state(H.row(visible[t], j), trajectory[t] if j == p["active"] else expected)
        if p["pending"] is not None:
            T.equal_state(pending[t], trajectory[p["pending"]])


def scores(split, ticks):
    original = {str(t): json.loads((split/f"score_{t}.json").read_text()) for t in ticks}
    expected = {6000: "d13cdc25a8fe9f9e9eb8d0ce2911e55caa1dd95fb6f0d3e2c1bad24b067bf36f",
                48000: "63d4c1cf66c8643b908e8e2b3e0ad61a70625f178654bc2a97c43d45cba8fae4"}
    require(hashlib.sha256(json.dumps(original, sort_keys=True).encode()).hexdigest() == expected[ticks[-1]],
            "Split scores changed")
    return original


def decision(reports, baseline, ticks):
    proceed = any(reports[a]["proceed"] for a in ARMS)
    require(ticks[-1] == 6000 or proceed, "Neither arm passed the screen")
    late = [str(t) for t in ticks if t >= 24000]
    averages = {}
    if late:
        require(len(late) == 7, "Incomplete late comparison")
        rows = {a: v["rows"] for a, v in reports.items()}
        for a, table in dict(rows, Split=baseline).items():
            averages[a] = {k: float(np.mean([table[t]["Key"]["pct"][k] for t in late]))
                           for k in table[late[0]]["Key"]["pct"]}
    for arm in ARMS:
        delta = {other: {k: averages[arm][k]-v for k, v in row.items()}
                 for other, row in averages.items() if arm != other}
        qualifies = len(delta) == 2 and all(d["Discs"] >= 1 and min(d["A"], d["poison"]) >= -1
                                            for d in delta.values())
        reports[arm].update(delta=delta, advance=reports[arm]["sustained"] and qualifies)
    return dict(arms=reports, end=ticks[-1], proceed=proceed, means=averages,
                advance=reports["Ranked"]["advance"], reverse=reports["Reverse"]["advance"])


def audit(out, previous, split, three, four, start, vision, discs, letter, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected both competition arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/arms[0]/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in R.SAVES if t <= end)
    for name in ("policy.json", "letter_keys.npy"):
        require(A.digest(previous/name) == A.digest(out/name) == A.digest(split/name), f"Changed {name}")
    policy = R.policy(out, three)
    folders = dict(Three=three/policy["source_arm"], Four=four/"Spare")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = R.resume(folders, ids)
    opening = initial["Three"]
    record, raw, writes, ref_losses, ref_hashes = reference(split/"Split", old["Four"]["chosen"][-31:],
                                                            end, ticks)
    ref = H.snapshots(split/"Split", ticks, ids, opening, writes, ref_hashes)
    original = scores(split/"Split", ticks)
    prior = E.archived(start/"Steady"/"240000.npz", PRIOR)
    np.testing.assert_array_equal(prior["indices"], ids, strict=True)
    group = groups(model.predictor, ids)
    ratio, permissions = masks(group, prior["moments"][[0, 2], 1])
    movie = Q.arrays(previous, {"frames": H.MOVIE})["frames"]
    labels = E.archived(previous/"stream.npz", H.STREAM)["labels"]
    np.testing.assert_array_equal(movie[:31], Q.arrays(letter, {"frames": Y.MOVIE})["frames"][-31:],
                                  strict=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
    visible, devices = {}, {}
    for arm in arms:
        folder = out/arm
        mask = permissions[arm]
        np.testing.assert_array_equal(mask.sum(1), [7488, 15808, 7488, 15808])
        costs, devices[arm] = trace(folder, folders["Three"], source, ticks, movie, record, writes,
                                    group, ratio, mask)
        hashes = H.blocks(folder, writes, 3)
        saved = H.snapshots(folder, ticks, ids, opening, writes, hashes)
        protected(saved, raw, writes, mask, ticks)
        untouched(saved, ref, hashes, ref_hashes, costs, ref_losses, writes, ticks)
        visible[arm] = saved[0]
        print(arm, "Verified masks, clocks, promotions, D and E against Split", flush=True)
        if replay:
            replay_prefix(codec, net, base, ids, opening, movie, raw, writes, costs, mask, saved, hashes)
            print(arm, "Independent masked replay matched through 2000", flush=True)
    require(len(set(devices.values())) == 1, "Different devices")
    histories, etruth = C.questions(C.substitution())
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, dict.fromkeys(arms, folders["Three"]), model, base, ids, visible,
                            ticks, histories, workers)
    result = {}
    for arm in arms:
        rows = B.readings(out/arm, ticks, visible[arm], record, decoded, truth)
        require(rows["0"] == original["0"], "Opening predictions changed")
        for t, reading in rows.items():
            for k in ("D", "E", "both", "replacement", "reverse"):
                require(reading["Key"][k] == original[t]["Key"][k], f"Different D or E scores at {t}")
        selected = dict(record, chosen=K.remap(record["chosen"]))
        report = H.summarize(rows, visible[arm], selected, writes, labels, ticks)
        report.update(proceed=rows["6000"]["passed"], visits=K.visits(labels[:end], raw, writes),
                      blocks_by_key=[np.unique(group[x]).tolist() for x in permissions[arm]])
        result[arm] = report
    summary = decision(result, original, ticks)
    summary.update(device=devices[arms[0]], policy=policy, ratio=ratio.tolist(), block=H.BLOCK)
    archive(out/"summary.json", summary, False)
    print("Continue, Ranked qualified, Reverse qualified", summary["proceed"], summary["advance"],
          summary["reverse"], summary["means"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "split", "three", "four", "start", "vision", "discs", "letter"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
