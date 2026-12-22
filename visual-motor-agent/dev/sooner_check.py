"""Task 00377. Recheck both release rules and compare learning on identical observations."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from arrivals_check import relaxed
from folio_check import require
from folio_eval import archive
from recover_check import (A, B, C, E, END, F, J, JOIN, L, Q, R, TICKS, U, V, W, Y, Z,
                           access, key_counts, opportunities, recording, replay_all,
                           score, trace, verdict)

FILES = ("frames.npy", "stream.npz", "clips.npy", "loss.npy")


def paired(first, second):
    """Arming can change earlier. Until release all actual decisions must match."""
    stop = min(C.release(first), C.release(second))-1
    for field in ("chosen", "writes", "requests", "held", "cede", "rescued", "rejected",
                  "isolated", "near", "far", "cosine", "agreement", "required", "similarity", "threshold"):
        np.testing.assert_array_equal(first[field][:stop], second[field][:stop],
                                      strict=True, err_msg=field)
    return stop


def control(recover, movie, clips, flags, old, before, cases, record, folder, costs):
    """Reconstruct the complete factor-two path and bind it to the published scores."""
    data = json.loads((recover/"summary.json").read_text())
    require(data["end"] == END, "Different baseline length")
    prior = data["arms"]["Cede"]
    root = recover/"Cede"
    actual, previous = (json.loads((f/"info.json").read_text()) for f in (folder, root))
    require(all(actual[k] == v for k, v in previous.items() if k not in ("torch", "device", "cuda")),
            "Training configuration changed")
    strict, tests = Z.route(movie, A.features(clips, END), flags, old, TICKS)
    R.lookup(strict, cases)
    C.K.selection(root/"selection.npz", strict)
    key_counts(strict, flags)
    event = C.release(strict)
    evidence = opportunities(tests, strict["requests"])
    ledger = access(strict, before)
    require(event == prior["cede"] and prior["access"] == ledger and
            prior["early_single"] == evidence["early_single"] and prior["runs"] == evidence["runs"],
            "Baseline decision mismatch")
    stop = paired(strict, record)
    with np.load(root/"training.npz") as old_trace:
        np.testing.assert_array_equal(old_trace["chosen"], strict["writes"], strict=True)
        np.testing.assert_array_equal(old_trace["losses"][:stop], costs[:stop], strict=True)
    for t in TICKS:
        row = prior["rows"][str(t)]
        raw = json.loads((root/f"score_{t}.json").read_text())
        require(all(row[k] == value for k, value in raw.items()), "Wrong baseline score")
        if t <= stop:
            require(raw == json.loads((folder/f"score_{t}.json").read_text()), "Earlier score changed")
            for prefix in ("", "slow_", "pending_"):
                name = f"{prefix}{t}.npz"
                with np.load(root/name) as a, np.load(folder/name) as b:
                    require(set(a) == set(b), "Earlier snapshot fields changed")
                    for key in a:
                        np.testing.assert_array_equal(a[key], b[key], strict=True, err_msg=name)
    slow = json.loads((root/f"permanent_score_{END}.json").read_text())
    require(all(prior["permanent"][k] == v for k, v in slow.items()), "Wrong committed baseline")
    return prior, stop


def difference(first, second):
    """Report percentage points and exact hit changes with their denominators held fixed."""
    a, b = first["Key"], second["Key"]
    result = {name:b["pct"][name]-v for name, v in a["pct"].items()}
    for k in ("paddle", "ball"):
        require(a[k]["n"] == b[k]["n"] > 0, "Changed motion denominator")
        result[k] = J.rate(b, k)-J.rate(a, k)
        result[k+"_hits"] = b[k]["hits"]-a[k]["hits"]
    return result


def compare(prior, current, stop):
    live = {str(t):difference(prior["rows"][str(t)], current["rows"][str(t)]) for t in TICKS}
    committed = difference(prior["permanent"], current["permanent"])
    old, new = (arm["access"]["ordered"] for arm in (prior, current))
    earlier = prior["cede"]-current["cede"]
    return dict(matched=stop, prior_tick=prior["cede"]-JOIN, ordered_tick=current["cede"]-JOIN,
                earlier=earlier, faster=earlier > 0, extra_writes=new["writes"][0]-old["writes"][0],
                extra_retained=new["retained"][0]-old["retained"][0], live=live, permanent=committed,
                live_improved=live[str(END)]["paddle_hits"] > 0,
                permanent_improved=committed["paddle_hits"] > 0)


def audit(out, vision, discs, fresh, cede, cal, smooth, recover, isolate, letter, veto, parent,
          workers, replay, arms):
    require(tuple(arms) == ("Cede",) and workers > 0, "Expected one Cede arm")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    folder = out/"Cede"
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    reference = base["weights"].numpy()[ids], base["moments"].numpy()[:, ids], np.int64(base["updates"])
    old, before, hashes, opening = C.inherit(fresh, ids)
    resume = A.digest(fresh/"Empty"/"48000.npz")
    torch.nn.utils.vector_to_parameters(base["weights"].clone(), model.predictor.parameters())
    for name in FILES:
        require(A.digest(out/name) == A.digest(recover/name), "Different matched input "+name)
    movie, clips, losses = recording(out, cede, smooth, model, workers)
    watched, targets = U.court_questions()
    overlap = U.duplicates(movie, U.questions(watched))
    require(not any(overlap.values()), "Repeated open history")
    print("Verified chronological seam, every input, probe and open-history exclusion", flush=True)
    bounds = E.training(discs)
    require(bounds == json.loads((cal/"bounds.json").read_text()), "Wrong threshold")
    flags = losses.sum(1) > bounds["thresholds"]["Maximum"]
    record, tests = relaxed(movie, A.features(clips, END), flags, old, TICKS)
    key_counts(record, flags)
    event = C.release(record)
    evidence = opportunities(tests, record["requests"])
    tally = access(record, before)
    require(event and evidence["pure_release"] and not tally["total"]["unsafe"], "Failed preflight")
    E.archived(letter/"Steady"/"extra_0.npz", Y.EXTRA)
    cases, history, etruth = B.questions(parent, model)
    court = watched[:, :24].copy()
    cases["Breakout"] = np.concatenate([L.lag(model.codes(torch.from_numpy(x)).detach().numpy())
                                       for x in np.split(court, 16)])
    for root, name, digest, w in ((fresh, "letter_keys.npy", C.D.LETTER_KEYS, "E"),
                                  (veto, "breakout_keys.npy", C.COURT_KEYS, "Breakout")):
        require(A.digest(root/name) == digest, "Changed prior open keys")
        np.testing.assert_allclose(cases[w], np.load(root/name), rtol=1.e-10, atol=1.e-10, strict=True)
    R.lookup(record, cases)
    costs, device = trace(folder, source, resume, movie, record)
    prior, stop = control(recover, movie, clips, flags, old, before, cases, record, folder, costs)
    writes = record["writes"]
    joined = C.joined_blocks(folder, before, hashes, writes)
    saved = C.snapshots(folder, TICKS, ids, reference, before, opening, writes, joined, event)
    print("Checked every decision, clock and state. Release", event, "ordered", event-JOIN, flush=True)
    if replay:
        codec, net = V.initial(vision, "cuda")
        count = replay_all(codec, net, base, ids, reference, before, opening, movie, writes, costs, saved,
                           joined, event)
        print("Replayed all", count, "actual AdamW steps through the last forecast", flush=True)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    rows, slow, _ = score(out, fresh, isolate, model, base, ids, reference, history, court,
                          targets, saved, record, before, event, truth, workers)
    result = verdict(event, evidence, tally, rows[str(END)], slow)
    arm = dict(rows=rows, permanent=slow, cede=event, access=tally, **evidence, **result,
               rescued=int(record["rescued"].sum()), refusals=int((record["chosen"] == Q.REFUSE).sum()),
               requests=int(record["requests"].sum()), held=int(record["held"].sum()))
    comparison = compare(prior, arm, stop)
    print("Ticks saved, live and committed paddle hit changes", comparison["earlier"],
          comparison["live"][str(END)]["paddle_hits"], comparison["permanent"]["paddle_hits"], flush=True)
    print("Safe, on time, learned and permanent", result, flush=True)
    archive(out/"summary.json", dict(arms=dict(Cede=arm), end=END, device=device, overlap=overlap,
                                     control=prior, comparison=comparison, **result), False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "fresh", "cede", "cal", "smooth", "recover",
                 "isolate", "letter", "veto", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    p.add_argument("--arms", nargs="+", choices=("Cede",), required=True)
    audit(**vars(p.parse_args()))
