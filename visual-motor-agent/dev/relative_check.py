"""Task 00352. Audit the relative admission exception and isolate its readout effect."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import absence_check as A
import bound_check as B
import cede_check as C
import competition_check as L
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import fourth_check as J
import spread_check as S
import synapse_check as Y
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS, WORLDS = C.ARMS, C.WORLDS
# Binding the first 6k decisions and losses to the published absolute-cutoff comparison.
CONTROL = {
    "Full": ("9a90b25524397ccbcfb8902aa7f7db5acafa8c2308357a00ba59faa4f5b043c1",
             "2ad45ecda4bef4817aba5d232a40637bf0ae8a08e469dedecfc0b0b617d9364d"),
    "Cede": ("44689d0025b20397db3d91dbb442b6b39474570f0998f41c818280dc9426598c",
             "d7318bf60c725a1d9cec20d764ec952f1c82c57ef4178a9d47eb33195032a38a"),
}


def contest(scores):
    """Test all occupied keys in one query or batch. The absolute floor always applies."""
    if scores.shape[-1] < 2:
        return np.zeros(scores.shape[:-1], bool)
    best = scores.max(axis=-1)
    others = np.arange(scores.shape[-1]) != scores.argmax(axis=-1, keepdims=True)
    rival = np.where(others, scores, -np.inf).max(axis=-1)
    return np.isfinite(rival) & (best >= .5) & (best >= 2*rival)


def admit(x, flag, sums, counts, high, previous):
    """An existing admission always wins. Only a compatible global winner can be rescued."""
    key, score, bound = B.admit(x, flag, sums, counts, high, previous, True, .05)
    rescued = False
    if key == Q.REFUSE and flag and score >= .5:
        occupied = np.flatnonzero(counts)
        centers = sums[occupied]
        all_scores = centers @ x / np.linalg.norm(centers, axis=1)
        winner = int(occupied[all_scores.argmax()])
        if 2*high[winner] > counts[winner] and contest(all_scores):
            key, rescued = winner, True
    return key, score, bound, rescued


def route(features, flags, old, last_slot, arm, ticks):
    sums, counts, high, mapping = (old[k][-1].copy() for k in ("sums", "counts", "high", "mapping"))
    n = len(flags)
    require(ticks[0] == 0 and ticks[-1] == n and arm in ARMS, "Wrong route horizon")
    chosen = np.full(n, Q.REFUSE, np.uint8)
    writes = np.full(n, 3, np.uint8)
    similarity, threshold = np.empty((2, n), np.float64)
    requests, held, cede, rescued = np.zeros((4, n), bool)
    previous = int(old["chosen"][-1])
    run = int(np.cumprod(old["chosen"][-31:][::-1] == previous).sum())
    waiting = 0
    state = (sums, counts, high, mapping)
    snapshots = [tuple(v.copy() for v in state)]
    for t, (x, flag) in enumerate(zip(features, flags, strict=True)):
        key, similarity[t], threshold[t], rescued[t] = admit(x, flag, sums, counts, high, previous)
        requests[t] = (arm == "Cede" and flag and key == Q.REFUSE and
                       C.available(mapping, counts, high, last_slot))
        waiting = waiting+1 if requests[t] else 0
        if waiting == 32:
            cede[t] = True
            for arr in (sums, counts, high):
                arr[0] += arr[1]
                arr[1] = 0
            mapping[0], mapping[1] = 3, 0
            key, run = 1, 32
        else:
            held[t] = requests[t]
            run = (run+1 if previous == key else 1) if key != Q.REFUSE else 0
        previous = chosen[t] = key
        if key != Q.REFUSE and mapping[key] != 3:
            sums[key] += x
            counts[key] += 1
            high[key] += flag
            if run >= 32:
                writes[t] = mapping[key]
        last_slot = int(writes[t])
        if t+1 in ticks:
            snapshots.append(tuple(v.copy() for v in state))
    sums, counts, high, mapping = map(np.stack, zip(*snapshots, strict=True))
    return dict(ticks=np.asarray(ticks, np.int64), sums=sums, counts=counts, high=high, mapping=mapping,
                chosen=chosen, writes=writes, threshold=threshold, similarity=similarity, requests=requests,
                held=held, cede=cede, rescued=rescued)


def lookup(record, cases):
    """Start with the prior reader. Change only weak winners with a twofold lead."""
    C.lookup(record, cases)
    for w in WORLDS:
        read = record[w+"_route"]
        record["original_"+w+"_route"] = read.copy()
        for i, sums in enumerate(record["sums"].astype(np.float64)):
            scores = cases[w] @ sums.T / np.linalg.norm(sums, axis=1)
            best = scores.argmax(1)
            dest = record["mapping"][i, best]
            use = (read[i] != dest) & contest(scores)
            read[i, use] = dest[use]


def compare(cede, arm, record, costs):
    selection, training = CONTROL[arm]
    prior = E.archived(cede/arm/"selection.npz", selection)
    trace = E.archived(cede/arm/"training.npz", training)
    n = len(prior["chosen"])
    rescued = np.flatnonzero(record["rescued"][:n])
    stop = int(rescued[0]) if len(rescued) else n
    for name in ("chosen", "writes", "requests", "held", "cede"):
        np.testing.assert_array_equal(record[name][:stop], prior[name][:stop], strict=True)
    np.testing.assert_array_equal(costs[:stop], trace["losses"][:stop], strict=True)
    if stop < n:
        require(prior["chosen"][stop] == Q.REFUSE and record["chosen"][stop] != Q.REFUSE,
                "The first rescued assignment must replace a refusal")
    early = np.count_nonzero(prior["ticks"] <= stop)
    for w in WORLDS:
        np.testing.assert_array_equal(record["original_"+w+"_route"][:early],
                                      prior[w+"_route"][:early], strict=True)
    return dict(common=stop, proposals=int((prior["chosen"] != record["chosen"][:n]).sum()),
                writes=int((prior["writes"] != record["writes"][:n]).sum()))


def summarize(out, record, forecasts, truth, copied, branch, before, ticks):
    rows = {}
    for i, t in enumerate(ticks):
        now = {w: record[w+"_route"][i] for w in WORLDS}
        old = {w: record["original_"+w+"_route"][i] for w in WORLDS}
        row = rows[str(t)] = C.scores(forecasts[out.name, t], now, truth, copied)
        require(row == json.loads((out/f"score_{t}.json").read_text()), f"Bad score {out.name} at {t}")
        row["Original"] = C.scores(forecasts[out.name, t], old, truth, copied)["Key"]
        row["read_changes"] = {w: int((now[w] != old[w]).sum()) for w in WORLDS}
        row["rescued"] = int(record["rescued"][:t].sum())
        row["rescued_writes"] = int((record["rescued"][:t] & (record["writes"][:t] < 3)).sum())
    result = C.summarize(rows, record, branch, before, ticks)
    result.update({k: rows[str(ticks[-1])][k] for k in ("rescued", "rescued_writes")})
    return result


def audit(out, vision, discs, fresh, previous, court, veto, letter, parent, cal, cede, workers, replay, arms):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected Full and Cede")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/"Full"/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in L.SAVES if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = C.inherit(fresh, ids)
    resume = A.digest(fresh/"Empty"/"48000.npz")
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Changed reference calibration")
    frames, clips, losses = C.recording(out, previous, court, model, base)
    for name, x in zip(("frames", "clips", "loss"), (frames, clips, losses), strict=True):
        np.testing.assert_array_equal(x, np.load(cede/f"{name}.npy", mmap_mode="r"), strict=True)
    flags = losses[:end].sum(1) > bounds["thresholds"]["Maximum"]
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, histories, etruth = B.questions(parent, model)
    watched, targets = J.open_cases()
    cases["Breakout"] = np.concatenate([S.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(watched, 16)])
    for root, name, digest, w in ((fresh, "letter_keys.npy", C.D.LETTER_KEYS, "E"),
                                  (veto, "breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(root/name) == A.digest(out/name) == digest, "Changed extra keys")
        np.testing.assert_allclose(cases[w], np.load(out/name), rtol=1.e-10, atol=1.e-10, strict=True)
    records, views, costs, devices, resets, control = {}, {}, {}, {}, {}, {}
    if replay:
        codec, net = V.initial(vision, "cuda")
    for arm in arms:
        folder = out/arm
        keys = A.features(clips[:end+28], end)
        record = records[arm] = route(keys, flags, old, int(before[-1]), arm, ticks)
        lookup(record, cases)
        costs[arm], devices[arm] = C.trace(folder, source, resume, ticks, frames, record)
        control[arm] = compare(cede, arm, record, costs[arm])
        writes = record["writes"]
        resets[arm] = C.release(record)
        joined = C.joined_blocks(folder, before, hashes, writes)
        saved = C.snapshots(folder, ticks, ids, reference, before, opening, writes, joined, resets[arm])
        views[arm] = saved[0]
        print(arm, "Verified release, clocks and 6k comparison", resets[arm], control[arm], flush=True)
        if replay:
            C.replay_prefix(codec, net, base, ids, reference, before, opening, frames, writes,
                            costs[arm], saved, joined, resets[arm])
            print(arm, "Independent replay verified first 1000 ticks", flush=True)
    require(len(set(devices.values())) == 1, "Mismatched devices")
    same = C.paired(records, costs, views, ticks, resets["Cede"])
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    copied = Q.court_counts(J.detect(watched[:, -1].copy(), targets, {}))
    forecasts = C.predictions(out, fresh, model, base, ids, reference, histories, watched, targets,
                              views, ticks, resets, workers)
    reports = {}
    for arm in arms:
        reports[arm] = summarize(out/arm, records[arm], forecasts, truth, copied, views[arm], before, ticks)
        reports[arm]["vs_cede_6000"] = control[arm]
        print(arm, "Rescued proposals, writes and mixed updates", reports[arm]["rescued"],
              reports[arm]["rescued_writes"], reports[arm]["mixed"], flush=True)
    target = reports["Cede"]
    require(end == 6000 or target["proceed"], "Continued despite failed early screen")
    # The disjoint contamination test is reported in safety.json.
    result = dict(arms=reports, end=end, device=devices["Full"], block=C.H.BLOCK, identical=same,
                  proceed=target["proceed"], advance=target["advance"], full=target["full"])
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "previous", "court", "veto", "letter",
                 "parent", "cal", "cede"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    audit(**vars(parser.parse_args()))
