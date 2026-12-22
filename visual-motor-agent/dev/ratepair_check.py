"""Task 00380. Audit preserved AdamW state under a separately matched rate schedule."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import sevenback_check as C
from folio_check import require
from folio_eval import archive
from ratepair_train import verified
from sevenback_inputs import LENGTH, TICKS, WORLDS

NAME = "Matched"
ARMS = ("One", "Keep", NAME)
DESTINATIONS = ("Breakout", "D", "E", "F", "G")
MATERIAL = 3.


def sources(sevenback, seventh):
    """Use the verified earlier recording and both scored controls, without refitting."""
    previous = json.loads(verified(sevenback, "summary.json").read_text())
    visits = json.loads(verified(sevenback, "visits.json").read_text())
    require(previous["end"] == LENGTH and not any(previous["overlap"].values())
            and set(previous["arms"]) == set(visits) == set(ARMS[:2]), "Incorrect reference experiment")
    movie = np.load(verified(sevenback, "frames.npy"), mmap_mode="r")
    require(movie.shape == (LENGTH+31, 64, 64) and movie.dtype == np.uint8, "Wrong training recording")
    require(C.A.digest(seventh/"frames.npy") == C.FRAMES, "Incorrect preceding movie")
    original = np.load(seventh/"frames.npy", mmap_mode="r")
    np.testing.assert_array_equal(movie[:31], original[6000:6031], strict=True)
    order, lengths, labels = C.schedule()
    with np.load(verified(sevenback, "stream.npz")) as f:
        for k, x in (("labels", labels), ("order", order), ("lengths", lengths)):
            np.testing.assert_array_equal(f[k], x, strict=True)
    selection = verified(sevenback, "One/selection.npz")
    with np.load(selection) as f:
        record = dict(f)
    np.testing.assert_array_equal(record["ticks"], np.asarray(TICKS), strict=True)
    return previous, visits, selection, record, movie, labels


def intervention(writes, promoted, ticks=TICKS):
    """Choose a rate on entry from *earlier* promotions, including the inherited G writer."""
    logs, keep, points = C.timeline(writes, 5, ticks)
    last, rates = 4, np.zeros(len(writes), bool)
    for a, b, slot in C.H.spans(writes, C.IDLE):
        rates[a:b] = slot != last
        if promoted[a:b].any():
            last = slot
    require(not promoted[writes == C.IDLE].any() and not (keep & ~rates).any(),
            "Promotion while idle or increased rate on a missing history")
    for t, point in points.items():
        point["cold_rate"] = bool(t and rates[t-1])
    return logs, rates, points, keep


def shared_prefix(writes, rates, keep):
    """A loss at the first intervention still precedes the differing parameter update."""
    changed = rates != keep
    require(not (changed & (writes == C.IDLE)).any(), "An inactive step changed rate")
    first = np.full(C.IDLE+1, len(writes)+1, np.int64)
    for slot in range(C.IDLE):
        change = np.flatnonzero(changed & (writes == slot))
        if len(change):
            first[slot] = int(change[0])+1
    return first, np.arange(1, len(writes)+1) <= first[writes]


def evidence(folder, sevenback, prior, old_hashes, record, loss):
    """Match every scalar rate to One, but every event and optimizer clock to Keep."""
    w = record["writes"]
    logs, rates, points, keep = intervention(w, record["promoted"])
    np.testing.assert_array_equal(rates, np.load(folder/"cold_rate.npy"), strict=True)
    with np.load(folder/"events.npz") as data:
        require(set(data) == set(logs), "Wrong optimizer events")
        for k in logs:
            np.testing.assert_array_equal(data[k], logs[k], strict=True, err_msg=k)
    n = len(prior)
    plan = C.H.ledger(np.r_[prior, w], C.IDLE)
    mask = plan["tick"] > n
    times = plan["tick"][mask]
    with np.load(folder/"blocks.npz") as data:
        require(set(data) == {"tick", "slot", "sha256", "values_sha256"}, "Wrong block fields")
        np.testing.assert_array_equal(data["tick"], times-n, strict=True)
        np.testing.assert_array_equal(data["slot"], plan["slot"][mask], strict=True)
        for k in ("sha256", "values_sha256"):
            require(data[k].shape == (len(times), 32) and data[k].dtype == np.uint8, "Wrong digest layout")
        block = dict(data)
    first, common = shared_prefix(w, rates, keep)
    shared = block["tick"] < first[block["slot"]]
    for arm, expected in (("One", rates), ("Keep", keep)):
        np.testing.assert_array_equal(np.load(verified(sevenback, f"{arm}/cold_rate.npy")), expected, strict=True)
        with np.load(verified(sevenback, f"{arm}/training.npz")) as f:
            np.testing.assert_array_equal(f["chosen"], w, strict=True)
            np.testing.assert_array_equal(f["losses"][common], loss[common], strict=True)
        with np.load(verified(sevenback, f"{arm}/blocks.npz")) as f:
            for k in block:
                if k in ("tick", "slot"):
                    np.testing.assert_array_equal(f[k], block[k], strict=True)
                else:
                    np.testing.assert_array_equal(f[k][shared], block[k][shared], strict=True)
    with np.load(verified(sevenback, "Keep/events.npz")) as f:
        for k in logs:
            np.testing.assert_array_equal(f[k], logs[k], strict=True, err_msg=k)
    hashes = old_hashes | dict(zip(times.tolist(), block["sha256"], strict=True))
    values = dict(zip(times.tolist(), block["values_sha256"], strict=True))
    diagnostic = dict(first_by_slot=first[:C.IDLE].tolist(), matched_ticks=int(first.min())-1,
                      matched_losses=int((common & (w < C.IDLE)).sum()), matched_blocks=int(shared.sum()),
                      quarter_with_history=int((rates & ~keep).sum()), quarter_without_history=int(keep.sum()),
                      full_with_history=int((~rates & (w < C.IDLE)).sum()))
    return logs, rates, points, hashes, values, diagnostic


def certify(sevenback, previous, visits, prior, record):
    """Recheck the archived interventions and comparison scores against the earlier audit."""
    for arm, capacity in (("One", 1), ("Keep", 5)):
        report = previous["arms"][arm]
        logs, rates, _ = C.timeline(record["writes"], capacity)
        visits[arm] = C.validate_visits(visits[arm], report, prior, record, logs, rates)
        for branch in ("rows", "permanent"):
            for t in TICKS:
                row = report[branch][str(t)]
                require(all(row[k] == v for k, v in C.S.grade(row).items()), "Changed baseline grades")
        require(all(report[k] == v for k, v in C.decision(report).items()), "Changed baseline decision")
    original = C.comparisons(previous["arms"], visits)
    require(previous["means"] == original["means"], "Different control means")


def parity(reports, visits):
    """Compare earned histories, visible clocks and access independently of prediction quality."""
    new, one, keep = (reports[k] for k in (NAME, "One", "Keep"))
    for branch in ("rows", "permanent"):
        for t in TICKS:
            a, b, c = (arm[branch][str(t)] for arm in (new, one, keep))
            for k in ("active", "run", "writes", "committed", "live", "discarded"):
                require(a[k] == b[k] == c[k], f"Unmatched {k} at tick {t}")
            require(a["reduced"] == b["reduced"], f"Unmatched rate at tick {t}")
            for k in ("visible", "resident", "steps", "storage", "evictions", "cold"):
                require(a[k] == c[k], f"Unmatched retained state {k} at tick {t}")
            if t == 0:
                require(a["Key"] == b["Key"] == c["Key"], "Different opening")
    for one_v, keep_v, new_v in zip(*(visits[k] for k in ARMS), strict=True):
        for k in ("world", "start", "end", "first_write", "first_confirmation", "retained"):
            require(one_v[k] == keep_v[k] == new_v[k], f"Different visit {k}")
        require(new_v["reduced"] == one_v["reduced"] and new_v["cold"] == keep_v["cold"],
                "Wrong rate or activation in visit")


def means(visits):
    """Compute paired gaps on unrounded scores, giving even the short visits equal weight."""
    table = {}
    for world in DESTINATIONS:
        metrics = table[world] = {}
        for prefix in ("", "kept_"):
            for stage in ("before", "mid", "after", "change"):
                rows = []
                for trio in zip(*(visits[k] for k in ARMS), strict=True):
                    if trio[0]["world"] != world or (stage == "mid" and trio[0]["mid"] is None):
                        continue
                    rows.append([v[prefix+"after"]-v[prefix+"before"] if stage == "change"
                                 else v[prefix+stage] for v in trio])
                x = np.asarray(rows, float)
                require(x.shape == (5 if stage == "mid" else 12, 3) and np.isfinite(x).all(),
                        "Missing or nonfinite paired scores")
                row = dict(zip(ARMS, x.mean(0).tolist(), strict=True), n=len(rows))
                for col, name in enumerate(("one", "keep")):
                    delta = float((x[:, 2]-x[:, col]).mean())
                    row["vs_"+name] = delta
                    row["material_vs_"+name] = abs(delta) >= MATERIAL
                metrics[prefix+stage] = row
    return table


def verdict(report, primary):
    return bool(report["advance"] and primary["vs_one"] >= MATERIAL)


def audit(out, seventh, sevenback, vision, discs, workers, replay_prefix):
    require(workers > 0, "Positive workers required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    previous, visits, reference, record, movie, labels = sources(sevenback, seventh)
    base, source = C.V.original(discs, 960000)
    model = C.F.initial(vision)
    ids = C.V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, opening, hashes = C.inherit(seventh, ids)
    for w in WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    certify(sevenback, previous, visits, prior, record)
    folder = out/NAME
    require(C.A.digest(reference) == C.A.digest(folder/"selection.npz"), "Altered visual decisions")
    loss, device = C.trace(folder, source, record, movie)
    logs, rates, points, joined, values, pairing = evidence(folder, sevenback, prior, hashes, record, loss)
    saved = C.snapshots(folder, ids, opening, prior, record, points, joined, values)
    report = C.coverage(prior, record, labels, logs, rates)
    print("Verified controls, rates and histories", pairing, report["total"], flush=True)
    if replay_prefix:
        codec, net = C.V.initial(vision, "cuda")
        count = C.replay(codec, net, base, ids, prior, opening, movie, record["writes"], loss, saved,
                         logs, rates, points, joined, values)
        pairing.update(replay_ticks=C.REPLAY, replay_updates=count)
        print("Replayed optimizer through tick", C.REPLAY, "updates", count, flush=True)
    watched, targets = C.U.court_questions()
    truth = {k:y[0].reshape(896, 16) for k, y in C.W.targets().items()}
    histories = {}
    histories["E"], truth["E"] = C.L.questions(C.L.substitution())
    histories["F"], truth["F"] = C.N.questions(C.N.rule())
    histories["G"], truth["G"] = C.N.questions(C.S.rule())
    views, decoded, probes = C.forecasts(out, seventh, {NAME:saved}, record, model, base, ids, histories,
                                         watched[:, :24].copy(), targets, workers)
    print("Verified forecasts", probes, flush=True)
    report.update(C.readings(folder, seventh, record, prior, saved, points, logs, rates, views, decoded, truth))
    report.update(C.decision(report))
    measured = json.loads((out/"visits.json").read_text())
    require(set(measured) == {NAME}, "Unexpected visit arms")
    visits[NAME] = C.validate_visits(measured[NAME], report, prior, record, logs, rates)
    reports = previous["arms"] | {NAME:report}
    parity(reports, visits)
    scores = means(visits)
    primary = scores["Breakout"]["after"]
    advance = verdict(report, primary)
    print("Primary comparison", primary, "Advance", advance, flush=True)
    archive(out/"summary.json", dict(arms=reports, devices=previous["devices"] | {NAME:device},
                                     overlap=previous["overlap"], end=LENGTH, forecast_check=probes,
                                     pairing=pairing, means=scores, primary=primary, advance=advance), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "seventh", "sevenback", "vision", "discs"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true", dest="replay_prefix")
    audit(**vars(p.parse_args()))
