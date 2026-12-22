"""Task 00361. Verify which running statistics move from D to the new writer."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from folio_eval import archive
import inherit_check as I
from priming_audit import require


ARMS = ("Clock", "Scale")
ORDER = ("Values", *ARMS, "Full")
SELECT = "9e3e5b864f1a1153ee544af7d9ab0309af4a0301366e59414dca6e29a71b2da2"
CONTROL = "20dd2a3e4e78ad5bdb9a464436d8b1e8bdf369c1efbb5d458647c32a2072373f"


def seed(arm, parent):
    """Construct expected child state directly from the original committed D row."""
    require(arm in ORDER, "Unknown inheritance policy")
    values, moments, clock = parent
    child = np.zeros_like(moments)
    if arm in ("Scale", "Full"):
        child[1] = moments[1]
    if arm == "Full":
        child[0] = moments[0]
    return values.copy(), child, np.int64(0 if arm == "Values" else clock)


def movement(visible, start):
    """Tick 44 has exactly one gradient update on the new private coordinates."""
    delta = visible[44][0][3].astype(np.float64)-start[0]
    return dict(first_l2=float(np.linalg.norm(delta)), first_max=float(np.abs(delta).max()))


def controls(inherit):
    require(I.A.digest(inherit/"summary.json") == CONTROL, "Unexpected vm-00342 summary")
    old = json.loads((inherit/"summary.json").read_text())["arms"]
    results = {}
    for arm in ("Values", "Full"):
        result = old[arm]
        for key, prefix in (("rows", ""), ("permanent", "permanent_")):
            rows = result[key]
            for t in I.TICKS:
                saved = json.loads((inherit/arm/f"{prefix}score_{t}.json").read_text())
                require(all(rows[str(t)][k] == v for k, v in saved.items()), "Changed control scores")
            decision = "live_decision" if key == "rows" else "permanent_decision"
            require(I.verdict(rows) == result[decision], "Different control decision")
        results[arm] = result
    return results


def effects(results):
    contrasts = {}
    for earlier, later in zip(ORDER[:-1], ORDER[1:], strict=True):
        delta = {}
        for branch in ("rows", "permanent"):
            by_tick = {}
            for t in I.TICKS:
                before, after = (results[arm][branch][str(t)] for arm in (earlier, later))
                first = before["Key"]["pct"]
                by_tick[str(t)] = {k: v-first[k] for k, v in after["Key"]["pct"].items()}
                by_tick[str(t)]["forced_DF"] = (after["ForcedF"]["pct"]["DF"]-
                                              before["ForcedF"]["pct"]["DF"] if t else None)
            delta[branch] = by_tick
        gain = delta["permanent"]["250"]["DF"]
        delta.update(change_250=gain, material=abs(gain) >= 5.)
        contrasts[later+"_minus_"+earlier] = delta
    return contrasts


def audit(out, relative, nearby, repack, inherit, vision, discs, letter, parent, cal,
          arms, workers, replay):
    require(workers > 0 and sorted(arms) == sorted(ARMS), "Expected both intermediate arms")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    base, source = I.V.original(discs, 960000)
    model = I.F.initial(vision)
    ids = I.V.expected("Vectors", model.predictor)
    old, prior, hashes, opening = I.U.inherit(relative, ids)
    prior[prior == 3] = I.D.IDLE
    I.E.archived(letter/"Steady"/"extra_0.npz", I.Y.EXTRA)
    # Recompute the choices from the original movie, including the child gate.
    movie, record = I.selections(inherit, nearby, repack, parent, cal, discs, old)
    writes = record["writes"]
    parent_row = I.H.row(opening[1], 1)
    require(parent_row[2] == 911264 and np.any(parent_row[1][0]) and np.any(parent_row[1][1]),
            "Unexpected D optimizer state")
    seeds = {a: seed(a, parent_row) for a in ORDER}
    results = controls(inherit)
    costs, saved, devices = {}, {}, {}
    if replay:
        codec, net = I.V.initial(vision, "cuda")
    for arm in ORDER:
        folder = (out if arm in ARMS else inherit)/arm
        require(I.A.digest(folder/"selection.npz") == SELECT, "Different vm-00342 selections")
        costs[arm], devices[arm] = I.trace(folder, source, relative, movie, record)
        if arm == "Full":
            I.repeat(repack, costs[arm], folder)
        joined = I.D.blocks(folder, prior, writes, hashes)
        saved[arm] = I.snapshots(folder, ids, opening, prior, writes, joined, seeds[arm])
        print(arm, "Verified initial optimizer, states and promotions", movement(saved[arm][0], parent_row),
              flush=True)
        if replay and arm in ARMS:
            I.replay_prefix(codec, net, base, ids, prior, opening, movie, writes, costs[arm],
                            saved[arm], joined, seeds[arm])
            print(arm, "Independent AdamW replay through tick 1000 verified", flush=True)
    require(len(set(devices.values())) == 1, "Different hardware")
    # The forward loss for the very first child step still uses the copied D values.
    for arm in ORDER[1:]:
        np.testing.assert_array_equal(costs[arm][:44], costs["Values"][:44], strict=True)

    truth = {w: y[0].reshape(896, 16) for w, y in I.W.targets().items()}
    history, truth["E"] = I.L.questions(I.L.substitution())
    f_history, truth["F"] = I.N.questions(I.N.rule())
    court, targets = I.J.open_cases()
    copied = I.Q.court_counts(I.J.detect(court[:, -1].copy(), targets, {}))
    stride = I.TICKS[-1]+1
    combined = [{i*stride+t: saved[a][j][t] for i, a in enumerate(ARMS) for t in I.TICKS}
                for j in (0, 1)]
    views = I.N.forecasts(out, repack, combined, base["weights"].numpy()[ids], model, base, ids,
                          history, f_history, court, targets, workers)
    for i, arm in enumerate(ARMS):
        decoded = {(j, t): views[j, i*stride+t] for j in (0, 1) for t in I.TICKS}
        results[arm] = I.readings(out/arm, repack, record, prior, saved[arm], decoded, truth,
                                  copied, seeds[arm])
    results = {a: dict(results[a], **movement(saved[a][0], parent_row)) for a in ORDER}
    for arm in ORDER:
        row = results[arm]
        print(arm, "First live and permanent crossings, failures", row["first"],
              row["permanent_first"], row["live_decision"]["failed"],
              row["permanent_decision"]["failed"], flush=True)
    contrasts = effects(results)
    report = dict(arms=results, end=I.TICKS[-1], device=devices["Full"], effects=contrasts,
                  passed={a: result["passed"] for a, result in results.items()})
    archive(out/"summary.json", report, False)
    print("Committed paired differences at 250", {k: v["change_250"] for k, v in contrasts.items()},
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "relative", "nearby", "repack", "inherit", "vision", "discs", "letter",
              "parent", "cal"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    audit(**vars(parser.parse_args()))
