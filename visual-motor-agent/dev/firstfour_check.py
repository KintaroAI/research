"""Task 00381. Verify shortened opening blocks by reconstructing each writer's source intervals."""
import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np
import torch

from folio_check import require
from folio_eval import archive
import ratepair_check as controls
from ratepair_train import verified
import sevenback_check as C
from sevenback_inputs import LENGTH, TICKS, WORLDS

NAME = "First"
FIRST = 4


def ledger(writes, n, *, join):
    """Snapshot a prefix. The writer spanning the join keeps its original cadence.

    A block is permanent iff the next endpoint exists in the *same* run.
    'when' gives each source's one-based confirmation tick, including prior work.
    """
    require(0 <= join <= len(writes), "Missing inherited interval")
    status = np.full(len(writes), C.H.SKIP, np.uint8)
    when = np.zeros(len(writes), np.int64)
    active, run, pending, width = n, 0, None, 0
    times, slots = [], []
    confirmed = [None]*n
    for start, stop, j in C.H.spans(writes, n):
        first = 32 if start < join else FIRST
        ends = range(start+first, stop+1, 32)
        times.extend(ends)
        slots.extend([j]*len(ends))
        previous = start
        for endpoint in ends[:-1]:
            when[previous:endpoint] = endpoint+32
            previous = confirmed[j] = endpoint
        status[start:previous] = C.H.STORED
        if stop < len(writes):
            status[previous:stop] = C.H.DISCARDED
        else:
            status[previous:stop] = C.H.LIVE
            active, run = j, stop-start
            if ends:
                pending = ends[-1]
                width = pending-previous
    return dict(status=status, when=when, active=active, run=run, confirmed=confirmed, pending=pending,
                pending_width=width, tick=np.asarray(times, np.int64), slot=np.asarray(slots, np.uint8))


def reader(seventh, journey, parent, cal, discs, sevenback, model, old):
    """Replay the feedback into the keys before inspecting any training result."""
    clips, loss = (np.load(verified(sevenback, k+".npy"), mmap_mode="r") for k in ("clips", "loss"))
    require(clips.shape == (LENGTH+28, 64, 4, 4) and loss.shape == (LENGTH, 2)
            and clips.dtype == loss.dtype == np.float32 and np.isfinite(clips).all()
            and np.isfinite(loss).all() and (loss >= 0).all(), "Invalid reference scores or clips")
    limits = C.E.training(discs)
    require(limits == json.loads((cal/"bounds.json").read_text()), "Wrong threshold")
    flags = loss.sum(1) > limits["thresholds"]["Maximum"]
    record = C.route(C.A.features(clips, LENGTH), flags, old, first_block=FIRST)
    cases = C.E.archived(parent/"keys.npz", C.E.KEYS)
    keys = {w:cases[w] for w in ("A", "D", "Discs")}
    for w, name in (("F", "nearby_keys.npy"), ("E", "letter_keys.npy"), ("Breakout", "breakout_keys.npy")):
        require(C.A.digest(journey/name) == C.D.SHA[name], "Changed query file")
        keys[w] = np.load(journey/name)
    truth = {k:y[0].reshape(896, 16) for k, y in C.W.targets().items()}
    histories = {}
    histories["E"], truth["E"] = C.L.questions(C.L.substitution())
    histories["F"], truth["F"] = C.N.questions(C.N.rule())
    histories["G"], truth["G"] = C.N.questions(C.S.rule())
    keys["G"] = np.load(seventh/"seventh_keys.npy")
    with torch.inference_mode():
        C.N.S.verify_keys(model, C.N.G.pixels(histories["G"]), keys["G"])
    C.D.lookup(record, keys)
    for w in WORLDS:
        np.testing.assert_array_equal(record[w+"_route"][0], old[w+"_route"][-1], strict=True)
    return record, histories, truth


def gate(prior, record, labels, logs, rates):
    """Audit source intervals, including the early G promotion made after the join."""
    n = len(prior)
    plan = ledger(np.r_[prior, record["writes"]], C.IDLE, join=n)
    confirmed = np.unique(plan["when"])
    np.testing.assert_array_equal(confirmed[confirmed > n]-n, np.flatnonzero(record["promoted"])+1)
    np.testing.assert_array_equal(plan["when"][n:] > 0, record["incorporated"])
    report = C.coverage(prior, record, labels, logs, rates, first_block=FIRST,
                        ledger_fn=partial(ledger, join=n))
    require(report["safe"] and report["access"], "Unsafe promotion or missing specialist")
    tail = report["inherited_tail"]
    require(tail["committed"] == 32 and tail["discarded"] == 25 and tail["live"] == 0
            and list(confirmed[confirmed > n][:1]) == [n+7], "Broken inherited promotion")
    short = [v["first_confirmation"] for v in report["visits"]
             if v["length"] == 96 and v["world"] not in ("A", "Discs")]
    require(len(short) == 5 and all(t is not None and t <= 96 for t in short), "Unconfirmed short visit")
    return report


def preflight(out, control, record, report, visits):
    """Verify the saved safety screen against final audited source-by-source credit."""
    brief = [dict(world=v["world"], length=v["length"], by_exit=v["retained_by_exit"],
                  first=v["first_confirmation"], retained=v["retained"])
             for v in visits if v["length"] in (64, 96) and v["writer"] is not None]
    deltas = {k:int((record[k] != control[k]).sum()) for k in ("writes", "chosen", "promoted")}
    summary = dict(short=brief, stored=report["total"]["committed"],
                   mixed_writes=report["mixed"]["writes"], mixed_stored=report["mixed"]["committed"],
                   wrong_keys=report["total"]["wrong_added"], wrong_weights=report["total"]["wrong_committed"],
                   differences=deltas, selection_sha256=C.A.digest(out/NAME/"selection.npz"))
    require(summary == json.loads((out/"gate.json").read_text()), "Changed pre-training audit")


def short_returns(out, sevenback, saved, visits, reports):
    """Check credit at the next entry, using each validated specialist and the paired probe."""
    short = json.loads((out/"short.json").read_text())

    def vector(arm, t, j):
        if arm == NAME:
            return saved[1][t][0][j]
        with np.load(verified(sevenback, f"One/slow_{t}.npz")) as data:
            return data["values"][j]

    for arm, report in reports.items():
        rows = [v for v in visits[arm] if v["length"] == 96 and v["writer"] is not None]
        require(len(rows) == len(short[arm]) == 5, "Missing trainable visits")
        for v, actual in zip(rows, short[arm], strict=True):
            a, b, w, j = (v[k] for k in ("start", "end", "world", "writer"))
            t = min(x["start"] for x in visits[arm] if x["world"] == w and x["start"] >= b)
            begin, exit_state, back = (vector(arm, k, j) for k in (a, b, t))
            row = dict(visit=v["visit"], start=a, end=b, world=w, next_entry=t,
                       first=v["first_confirmation"], kept=v["retained_by_exit"],
                       changed=not np.array_equal(begin, exit_state), survived=np.array_equal(exit_state, back))
            for label, time in zip(("before", "live", "exit", "return"), (a, b, b, t), strict=True):
                result = report["rows" if label == "live" else "permanent"][str(time)]
                pct = result["Key"]["pct"]
                row[label] = result["paddle"] if w == "Breakout" else pct[w]
                row["visit_"+label] = result["paddle"] if w == "Breakout" else pct[v["metric"]]
            row["change"] = row["return"] - row["before"]
            require(row == actual, f"Wrong return for {arm} {w}")
    changes = np.array([v["change"] for v in short[NAME]]) - [v["change"] for v in short["One"]]
    timing = all(v["kept"] > 0 and v["changed"] and v["survived"] for v in short[NAME])
    wins = int((changes > 0).sum())
    require(short["differences"] == changes.tolist() and short["mean"] == changes.mean()
            and short["wins"] == wins and short["timing"] == timing
            and short["benefit_screen"] == (timing and wins >= 3 and changes.mean() >= 1.),
            "Incorrect short-visit comparison")
    return bool(short["benefit_screen"])


def audit(out, vision, discs, seventh, sevenback, journey, parent, cal, workers, replay_prefix):
    require(workers > 0, "Positive workers required")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    previous, visits, _, control, movie, labels = controls.sources(sevenback, seventh)
    base, source = C.V.original(discs, 960000)
    model = C.F.initial(vision)
    ids = C.V.expected("Vectors", model.predictor)
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    old, prior, opening, hashes = C.inherit(seventh, ids)
    controls.certify(sevenback, previous, visits, prior, control)
    record, histories, truth = reader(seventh, journey, parent, cal, discs, sevenback, model, old)
    folder = out/NAME
    loss, device = C.trace(folder, source, record, movie, first_block=FIRST)
    plan = partial(ledger, join=len(prior))
    logs, rates, points, joined, values = C.events(folder, prior, hashes, record, capacity=1,
                                                   first_block=FIRST, ledger_fn=plan)
    saved = C.snapshots(folder, ids, opening, prior, record, points, joined, values, ledger_fn=plan)
    report = gate(prior, record, labels, logs, rates)
    print("Verified feedback, promotions, optimizer clocks and checkpoints", report["total"], flush=True)
    checked = {}
    if replay_prefix:
        codec, net = C.V.initial(vision, "cuda")
        count = C.replay(codec, net, base, ids, prior, opening, movie, record["writes"], loss, saved,
                         logs, rates, points, joined, values, ledger_fn=plan)
        checked.update(replay_ticks=C.REPLAY, replay_updates=count)
        print("Replayed optimizer through tick", C.REPLAY, "updates", count, flush=True)
    watched, targets = C.U.court_questions()
    views, decoded, probes = C.forecasts(out, seventh, {NAME:saved}, record, model, base, ids, histories,
                                         watched[:, :24].copy(), targets, workers)
    print("Verified forecasts", probes, flush=True)
    report.update(C.readings(folder, seventh, record, prior, saved, points, logs, rates, views, decoded,
                             truth, ledger_fn=plan))
    report.update(C.decision(report))
    measured = json.loads((out/"visits.json").read_text())
    require(set(measured) == {NAME}, "Unexpected visit arms")
    visits[NAME] = C.validate_visits(measured[NAME], report, prior, record, logs, rates, first_block=FIRST)
    preflight(out, control, record, report, visits[NAME])
    reports = {"One":previous["arms"]["One"], NAME:report}
    benefit = short_returns(out, sevenback, saved, visits, reports)
    devices = {"One":previous["devices"]["One"], NAME:device}
    archive(out/"summary.json", dict(arms=reports, devices=devices, overlap=previous["overlap"],
                                     end=LENGTH, forecast_check=probes, benefit_screen=benefit, **checked), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "discs", "seventh", "sevenback", "journey", "parent", "cal"):
        p.add_argument("--"+field, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true", dest="replay_prefix")
    audit(**vars(p.parse_args()))
