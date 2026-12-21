"""Read-only CPU verification for tasks 00260–263.

Reconstruct each saved intervention or continuation from an archived parent.
Replay sampled losses and forecasts and read all open targets independently.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import recall_check as R
import shift_check as C
from folio_check import require
from switch_check import memory_checkpoint


SWAP = ("Swap",)
REPLAY = ("Replay",)
MEMORY = ("Live", "Slow")
LONG = ("Main", "Back500", "Back750", "Back1000")
PROBES = dict(Back500=260000, Back750=510000, Back1000=760000)
SUMMARY = {241: R.SUMMARY,
           242: "a8ce29d26479d6c2a918277e22d3a4f9278840b23318514549dd296b51284310",
           244: "e2a3efebab43af48af80bfde7ab97b11d3c1daca42db4998938cf47b42afec14"}


def study(out):
    groups = SWAP, REPLAY, MEMORY, LONG
    found = {a for group in groups for a in group if (out/a).is_dir()}
    for group in groups:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete study, found {sorted(found)}")


def schedule(arm):
    if arm == "Swap":
        return [], tuple(range(10))
    if arm == "Replay":
        ordinary, times = R.schedule("G40")
        # Episode j was the (2*j+1)-th zero-based episode of the alternating stream.
        chosen = np.random.default_rng(261).choice(960, size=12, replace=False)
        return [(k, int(chosen[j-960]) if k == "Discs" else j) for k, j in ordinary], times
    if arm in MEMORY:
        _, times = R.schedule("Reverse")
        plan = [("A", i) for i in range(1920, 2400)] if arm == "Live" else []
        return plan, times
    if arm == "Main":
        gaps = (240000, 360000, 500000, 625000, 750000, 875000, 1000000)
        return [("A", i) for i in range(2400, 3920)], tuple(t-240000 for t in gaps)
    require(arm in PROBES, "Unknown return probe")
    return R.schedule("Experienced")


def groups():
    """Partition the original flat vector, independently of named-module selection."""
    # The predictor registers its three learned embeddings first, then inp,
    # out, six whole blocks and the final normalization.
    index = torch.empty(C.F.PARAMETERS, dtype=torch.uint8)
    index[:17280] = 7
    index[17280:29632] = 8
    index[29632:2698816].view(6, 444864).copy_(torch.arange(1, 7)[:, None])
    index[2698816:] = 8
    return index


def snapshot(folder, tick, expected):
    """The shared inference loader requires optimizer fields even for frozen probes."""
    state = C.F.load(folder/f"{tick}.pt")
    w, m = state.pop("weights"), state.pop("moments")
    require(state == dict(mode="Pixels", seed=1, base_sha256=C.F.SHA256, tick=tick,
                          updates=0, input_sha256=hashlib.sha256().hexdigest()),
            "Unexpected inference clock or model")
    require(w.dtype == m.dtype == torch.float32 and m.shape == (2, C.F.PARAMETERS)
            and not m.any() and torch.equal(w, expected), f"Wrong derived snapshot {tick}")


def inference(folder, times, info, discs):
    require(info["inference_only"] is True and not (folder/"training.npz").exists(),
            "Expected an inference-only arm")
    if folder.name == "Swap":
        early, before = R.parent("Reverse", None, discs)
        late, after = R.parent("Experienced", None, discs)
        index = groups()
        require(info["source"] == [early, late] and
                info["group_sizes"] == torch.bincount(index)[1:].tolist(), "Wrong swap groups or sources")
        for t in times:
            expected = after["weights"].clone()
            if t == 9:
                expected.copy_(before["weights"])
            elif t:
                slot = index == t
                expected[slot] = before["weights"][slot]
            snapshot(folder, t, expected)
    else:
        for t in times:
            slow = C.F.load(folder.parent/"Live"/f"slow_{t}.pt")
            snapshot(folder, t, slow.float())
    print(folder.name, "verified", len(times), "frozen snapshots", flush=True)


def source(folder, discs):
    arm = folder.name
    if arm in PROBES:
        t = PROBES[arm]
        state = C.F.load(folder.parent/"Main"/f"{t}.pt")
        require(state["updates"] == 469*((1200000+t)//500) and state["tick"] == t, "Wrong probe fork")
        return dict(arm="Main", tick=t), state
    # Main extends the old absence. Replay and Live restart just before it.
    return R.parent("Experienced" if arm == "Main" else "Reverse", None, discs)


def traces(folder, plan, discs):
    losses, hashes = R.trace(folder, len(plan))
    if folder.name in ("Replay", "Live"):
        # Match against actual exposure as well as the regenerated tape. A was
        # sequential after the fork. Discs had occupied the odd episodes.
        with np.load(discs/"Run"/"training.npz", allow_pickle=False) as archive:
            old = archive["sha256"]
        selected = [i if k == "A" else 2*i+1 for k, i in plan]
        np.testing.assert_array_equal(hashes, old[selected], strict=True)
    return losses, hashes


def training(folder, plan, times, info, model, frames, discs):
    arm = folder.name
    metadata, parent = source(folder, discs)
    weights, previous, prior = R.initial(folder, parent, arm in PROBES)
    memory = dict(slow=3000, decay=1000) if arm == "Live" else None
    expected = dict(prior_updates=prior, initial_sha256=previous[0], lr=3.e-5, model=model.cfg,
                    source=metadata, reset=arm in PROBES, frames_sha256=R.X.TAPE, memory=memory)
    require(not info.get("inference_only"), "Missing training")
    for key, value in expected.items():
        require(key in info and info[key] == value, f"{arm} wrong metadata for {key}")
    losses, hashes = traces(folder, plan, discs)
    slow_files = {f"slow_{t}.pt" for t in times} if memory else set()
    require({p.name for p in folder.glob("slow_*.pt")} == slow_files, "Unexpected slow snapshots")
    stream, slow = hashlib.sha256(), None
    for i in range(len(plan)+1):
        tick = 500*i
        if tick in times:
            if tick:
                weights, previous = C.checkpoint(folder, "Pixels", tick, prior, stream.hexdigest(), previous)
            if memory:
                slow = memory_checkpoint(folder, tick, weights, slow)
        if i == len(plan):
            break
        rule, episode = plan[i]
        x = (C.pixels(C.episode(episode, 1)) if rule == "A"
             else frames[episode*500:(episode+1)*500])
        require(hashlib.sha256(x).digest() == hashes[i].tobytes(),
                f"{arm} changed {rule} input {episode} at {tick}")
        if tick in times:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            C.F.loss_probe(model, x[:32].copy(), losses[469*i])
        stream.update(x)
    print(arm, "verified", len(plan), "episodes and", len(losses), "updates from", prior, flush=True)


def verify_arm(folder, model, frames, discs, spacing, score):
    arm = folder.name
    plan, times = schedule(arm)
    info = json.loads((folder/"info.json").read_text())
    fields = dict(arm=arm, mode="Pixels", seed=1, base_sha256=C.F.SHA256,
                  tests=list(R.TESTS), saves=list(times))
    for k, v in fields.items():
        require(info[k] == v, f"{arm} incorrect {k}")
    if arm in ("Live", "Replay"):
        control = "G40" if arm == "Replay" else "G240"
        old = json.loads((spacing/control/"info.json").read_text())
        require(info["device"] == old["device"], "Different GPU class from the registered control")
    if plan:
        training(folder, plan, times, info, model, frames, discs)
    else:
        inference(folder, times, info, discs)
    return R.forecasts(folder, model, times, score)


def reference(path, number):
    raw = (path/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY[number], f"Wrong vm-{number} scores")
    summary = json.loads(raw)
    items = {"Run": summary["Run"]} if number == 241 else summary["arms"]
    # Recover rates from integer counts, not the original decision/comparison.
    return {arm: {t: {k: R.X.rate(k, row["results"], f"forecast_{t}") for k in R.TESTS}
                  for t in row["saves"]} for arm, row in items.items()}


def rescue(scores):
    base = scores[0]
    gap = scores[9]["Discs"]-base["Discs"]
    require(gap > 0, "No control gap")
    results = {}
    for i in range(1, 9):
        gain = scores[i]["Discs"]-base["Discs"]
        drop = base["A"]-scores[i]["A"]
        results[str(i)] = dict(food_gain_pp=gain, recovered_pct=100*gain/gap, a_drop_pp=drop,
                               substantial=gain >= 10 and drop <= 5, half=2*gain >= gap and drop <= 5)
    return dict(gap_pp=gap, replacements=results, any_substantial=any(v["substantial"] for v in results.values()),
                any_half=any(v["half"] for v in results.values()))


def replay(scores, spaced):
    origin = scores[0]
    minima, endpoints = {}, {}
    for name, values in (("Replay", scores), ("G40", spaced["G40"]), ("G240", spaced["G240"])):
        minima[name] = min(row["Discs"] for t, row in values.items() if 0 < t < 246000)
        endpoints[name] = values[246000]["Discs"]
    minimum = min(v["A"] for v in scores.values())
    advantage = minima["Replay"]-minima["G240"]
    difference = minima["Replay"]-minima["G40"]
    guard = minimum >= origin["A"]-5
    return dict(fork_food_pct=origin["Discs"], fork_a_pct=origin["A"], worst_food_pct=minima,
                endpoint_food_pct=endpoints, minimum_a_pct=minimum, lead_pp=advantage,
                vs_g40_pp=difference, a_guard=guard, competitive=guard and difference >= -5,
                protective=guard and advantage >= 10 and minima["Replay"] >= origin["Discs"]-10)


def memory(rates, spaced, old):
    live, slow = rates["Live"], rates["Slow"]
    require(live[0] == slow[0], "Live and slow predictions differ at the fork")
    control = spaced["G240"][240000]
    trajectory = {str(t): old["Run"][960000+t] for t in live}
    gain = live[240000]["Discs"]-control["Discs"]
    drop = control["A"]-live[240000]["A"]
    return dict(ordinary=trajectory, control=control, food_gain_pp=gain, a_drop_pp=drop,
                improved=gain >= 10 and drop <= 5, within_ten=live[240000]["Discs"] >= live[0]["Discs"]-10,
                slow_within_ten=slow[240000]["Discs"] >= slow[0]["Discs"]-10)


def savings(rates, recall):
    cases = {240000: recall["Experienced"]}
    cases.update({240000+tick: rates[name] for name, tick in PROBES.items()})
    probes = {}
    for gap, probe in cases.items():
        comparison = R.reacquisition(dict(Experienced=probe, Letters=recall["Letters"], Fresh=recall["Fresh"]))
        probes[str(gap)] = dict(food_pct={str(t): x["Discs"] for t, x in probe.items()},
                                gain_pp=comparison["gain_pp"]["Experienced"],
                                controls=comparison["controls"], faster=comparison["faster"])
    drop = cases[240000][2000]["Discs"]-cases[1000000][2000]["Discs"]
    return dict(tick=2000, probes=probes, retained=probes["1000000"]["faster"],
                drop_pp=drop, substantial=drop >= 10)


def check(out, vision, discs, recall, spacing, tape):
    arms = study(out)
    require(R.X.W.HOLD == 2, "Changed motion tolerance")
    summary = json.loads((out/"summary.json").read_text())
    require(set(summary["arms"]) == set(arms), "Missing or extra scores")
    if arms == LONG:
        boards = [C.episode(i, 1)[0].copy() for i in (*range(0, 1920, 2), *range(1920, 3920))]
        C.distinct(boards+list(C.grids()))
    frames = R.tape_frames(tape, False)[0] if arms != SWAP else None
    model = C.F.initial(vision)
    rates = {a: verify_arm(out/a, model, frames, discs, spacing, summary["arms"][a]) for a in arms}
    if arms == SWAP:
        expected = rescue(rates["Swap"])
    elif arms == REPLAY:
        expected = replay(rates["Replay"], reference(spacing, 244))
    elif arms == MEMORY:
        expected = memory(rates, reference(spacing, 244), reference(discs, 241))
    else:
        expected = savings(rates, reference(recall, 242))
    require(summary["decision"] == expected, "Different conclusions from independent recount")
    print("Verified all starting states, snapshots, training inputs and clocks, sampled losses and forecasts, "
          "open readings and decisions.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "recall", "spacing", "tape"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.set_num_threads(2)
    check(**vars(p.parse_args()))
