"""Task 00344. Audit four FP32 signatures, three buffered writers and all return visits."""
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
import return_check as R
import spread_check as S
import synapse_check as Y
import vectors_check as V
import veto_check as Q
import writer_check as W

MAPPING = np.array([2, 1, 2, 0], np.uint8)
SOURCES = {"frames": H.MOVIE, "clips": "5d7709dc2deb30202fc5708865883d2dc636eef846e252218f2b94525b6f0ebd",
           "loss": "1d238485e4aa4ff0c84ad6b4b8366fa6636c7a3e291d2655ef7da05c1115ee2b"}


def opening(first, old):
    """Restore both familiar signatures and bind all four to the independent control."""
    three, four = old["Three"], old["Four"]
    require(int(three["retire"]) == 0 and int(three["survivor"]) == 2, "Wrong opening roles")
    result = dict(chosen=four["chosen"][-31:])
    for k in ("sums", "counts", "high"):
        original = first[k][-1]
        joined = three[k][-1]
        np.testing.assert_array_equal(joined[2], original[0]+original[2], strict=True)
        arr = np.stack((original[0], joined[1], original[2], joined[0]))
        np.testing.assert_array_equal(arr, four[k][-1], strict=True)
        result[k] = arr.astype(np.float32)[None] if k == "sums" else arr[None]
    return result


def remap(chosen):
    require(np.all((chosen < len(MAPPING)) | (chosen == Q.REFUSE)), "Out of range prototype")
    result = np.full_like(chosen, Q.REFUSE)
    use = chosen != Q.REFUSE
    result[use] = MAPPING[chosen[use]]
    return result


def schedule(prefix, chosen):
    """Compute eligibility in signature space before converting it to a parameter slot."""
    raw = Q.writes(prefix, chosen, 4)
    writes = np.r_[MAPPING, np.uint8(3)][raw]
    wrong_order = Q.writes(remap(prefix), remap(chosen), 3)
    return raw, writes, int((wrong_order != writes).sum())


def compare(record, old, prefix, writes):
    n = len(record["chosen"])
    original = old["chosen"][:n]
    raw_before, before, _ = schedule(prefix, original)
    raw = Q.writes(prefix, record["chosen"], 4)
    diff = dict(raw=int((original != record["chosen"]).sum()),
                mapped=int((remap(original) != remap(record["chosen"])).sum()),
                raw_writes=int((raw_before != raw).sum()),
                writes=int((before != writes).sum()))
    for kind in ("raw", "mapped"):
        changes = {}
        for w in Y.WORLDS:
            ix = old[w+"_route"][:len(record["ticks"])]
            new = record["raw_"+w+"_route"]
            if kind == "mapped":
                ix, new = MAPPING[ix], MAPPING[new]
            changes[w] = (new != ix).sum(1).tolist()
        diff[kind+"_reads"] = changes
    return diff


def classify(keys, record):
    # Avoid renormalizing float32 centers in place. Use 64-bit arithmetic for the check.
    for w in Y.WORLDS:
        raw = S.classify(keys[w], record["sums"].astype(np.float64))
        record["raw_"+w+"_route"] = raw
        record[w+"_route"] = MAPPING[raw]
    record["mapping"] = MAPPING.copy()


def selection(path, expected):
    with np.load(path) as f:
        require(set(f) == set(expected), "Wrong selection archive")
        for k, x in expected.items():
            if k in ("threshold", "similarity"):
                np.testing.assert_allclose(f[k], x, rtol=1.e-6, atol=1.e-7, strict=True, err_msg=k)
            elif k == "sums":
                require(f[k].dtype == np.float32, "Persistent centers exceed budget")
                np.testing.assert_allclose(f[k], x, rtol=1.e-6, atol=1.e-7, strict=True, err_msg=k)
            else:
                np.testing.assert_array_equal(f[k], x, strict=True, err_msg=k)


def trace(folder, opening_folder, source, ticks, movie, writes):
    expected = dict(arm="Split", source=source, source_arm=opening_folder.name, seed=342, block=H.BLOCK,
                    saves=list(ticks), resume_sha256=A.digest(opening_folder/"48000.npz"),
                    private=15808, shared=2683392, lr=A.LR)
    info = json.loads((folder/"info.json").read_text())
    require(set(info) == set(expected) | {"device", "torch", "cuda"}
            and all(info[k] == v for k, v in expected.items()), "Wrong settings")
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"chosen", "losses", "sha256"}, "Wrong update fields")
        raw = hashlib.sha256(movie[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32 and np.isfinite(costs).all()
            and (costs[writes == 3] == -1).all() and (costs[writes < 3] >= 0).all(), "Bad update losses")
    return costs, info["device"]


def visits(labels, raw, writes):
    require(len(labels) == len(writes) == len(raw) and len(labels) % 1000 == 0,
            "Inconsistent visit lengths")
    plan = H.ledger(writes, 3)
    rows = []
    for i in range(0, len(labels), 1000):
        world = int(labels[i])
        require(np.all(labels[i:i+1000] == world), "Unexpected visit boundary")
        ix = slice(i+31, i+1000)
        status = plan["status"][ix]
        committed = status == H.STORED
        # Visit order is A, Discs, D, E. Prototype order is A, D, Discs, E.
        proto = (0, 2, 1, 3)[world]
        expected = (raw[ix] == proto) & (writes[ix] == MAPPING[proto])
        current = H.ledger(writes[:i+1000], 3)["status"][ix]
        correct = int((committed & expected).sum())
        rows.append(dict(start=i+1, world=R.WORLDS[world], correct=correct,
                         by_end=int(((current == H.STORED) & expected).sum()), **H.counts(status)))
    return rows


def summarize(rows, visible, record, raw, writes, labels, ticks, differences):
    end = ticks[-1]
    selected = dict(record, chosen=remap(record["chosen"]))
    report = H.summarize(rows, visible, selected, writes, labels, ticks)
    visits_ = visits(labels[:end], raw, writes)
    missed = [r["start"] for r in visits_ if r["world"] in ("A", "Discs") and not r["by_end"]]
    proceed = rows["6000"]["passed"]
    require(end == 6000 or proceed, "Continued despite failed motion and letter gate")
    report.update(visits=visits_, missed=missed, familiar=not missed, proceed=proceed,
                  advance=report["sustained"] and not missed, differences=differences)
    return report


def audit(out, previous, three, four, start, letter, parent, vision, discs, workers, replay, arms):
    require(workers > 0 and tuple(arms) == ("Split",), "Expected one split-signature arm")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    arm = "Split"
    folder = out/arm
    with np.load(folder/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in R.SAVES if t <= end)
    for name in ("policy.json", "letter_keys.npy"):
        require(A.digest(previous/name) == A.digest(out/name), f"Changed {name}")
    policy = R.policy(out, three)
    folders = dict(Three=three/policy["source_arm"], Four=four/"Spare")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = R.resume(folders, ids)
    prior = E.archived(start/"Steady"/"selection.npz", C.SELECTION)
    split = opening(prior, old)
    routing_bytes = sum(split[k][0].nbytes for k in ("sums", "counts", "high"))+MAPPING.nbytes
    pooled_bytes = sum(old["Three"][k][-1].nbytes for k in ("sums", "counts", "high"))
    require(routing_bytes < pooled_bytes, "Split router exceeded prior storage")
    require(np.all(old["Four"]["chosen"][old["Four"]["chosen"] != Q.REFUSE] == 3),
            "An old slot was proposed during E")
    trajectory = E.archived(previous/"Four"/"selection.npz", H.SELECT["Four"])
    data = Q.arrays(previous, SOURCES)
    labels = E.archived(previous/"stream.npz", H.STREAM)["labels"]
    np.testing.assert_array_equal(data["frames"][:31], Q.arrays(letter, {"frames": Y.MOVIE})["frames"][-31:],
                                  strict=True)
    thresholds = E.training(discs)["thresholds"]
    flags = data["loss"][:end].sum(1) > thresholds["Maximum"]
    keys = A.features(data["clips"][:end+28], end)
    record = R.route(keys, flags, split, ticks)
    cases, histories, etruth = B.questions(parent, model)
    np.testing.assert_allclose(np.load(out/"letter_keys.npy"), cases["E"], atol=1e-10, rtol=1e-10, strict=True)
    classify(cases, record)
    selection(folder/"selection.npz", record)
    raw, writes, collapsed = schedule(split["chosen"], record["chosen"])
    differences = compare(record, trajectory, split["chosen"], writes)
    differences["if_mapped_before_wait"] = collapsed
    costs, device = trace(folder, folders["Three"], source, ticks, data["frames"], writes)
    hashes = H.blocks(folder, writes, 3)
    saved = H.snapshots(folder, ticks, ids, initial["Three"], writes, hashes)
    print("Verified handoff, raw and mapped assignments, eligibility and clocks", differences, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        H.replay_prefix(codec, net, base, ids, initial["Three"], data["frames"], writes, costs, saved, hashes)
        print("Independent replay verified 1,000 ticks including pending states", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    decoded = R.predictions(out, {arm: folders["Three"]}, model, base, ids, {arm: saved[0]},
                            ticks, histories, workers)
    rows = B.readings(folder, ticks, saved[0], record, decoded, truth)
    report = summarize(rows, saved[0], record, raw, writes, labels, ticks, differences)
    result = dict(arms={arm: report}, end=end, proceed=report["proceed"], advance=report["advance"],
                  device=device, policy=policy, block=H.BLOCK, routing_bytes=routing_bytes,
                  pooled_bytes=pooled_bytes)
    archive(out/"summary.json", result, False)
    print("Missed familiar visits, late failures", report["missed"], report["failed"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "three", "four", "start", "letter", "parent", "vision", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", required=True, choices=("Split",))
    audit(**vars(parser.parse_args()))
