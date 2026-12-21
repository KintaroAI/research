"""Independent CPU replay and score audit for tasks 00264–267.

Use the previous experiments' open-exam readers. Rebuild the training inputs,
sample losses at the checkpoints and compare the accumulated scores and
decisions without importing the new training or scoring modules.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as X
import recall_check as R
import shift_check as C
import trace_check as T
from folio_check import require
from switch_check import memory_checkpoint


QUARTER = ("Quarter",)
THIRD = ("Standard", "Reduced", "Dual")
REPLAY = ("DualReplay",)
LONG = ("Long", "LongSlow")
MEMORY = ("Dual", "DualReplay", "Long")

# Hashes of the original SHA256 episode tables, in training order. This also
# pins the 192 Solo D episodes without requiring the full vm-00240 archive.
EPISODES = {
    240: "0a641bcd02f302ba7b96f7bc60cd880da3cff1da17e84e2b9b9d51cf313bdb33",
    246: "042d1bc4a3f4c41a14e719b171c813b4fc19039ff6bdaddf1bc7c3a6b3f9f11c",
    247: "31a7043169e8c4a4b0a256fb5bc41099383aefe93bc0b887cf3e788fc0aeb640",
    248: "0361f395c5e7b8bafb51e86a27e1606d83d3f5bcec66c6ae00e3ba0e8160998c",
}
# Original archived result file digests.
LIVE = "259af91b787bfc47d4dfbb591514ba90f0ba89446cc0bd26b8e10eaccb6771af"
SLOW = "ed0474a24f6fea7be4b2acbf3963f3d6d3982a12470944b2779ff7d35fdbcaa4"
SUMMARY = {
    246: "62ab0b6e4879da20583c6ad9d23b0128261e1526985602f90ddaf19a60d24955",
    247: "3f6f4eec2a00f3855e13ae4780b15f799bcb93a33e52250d1dc1ba27657ff57c",
    248: "c6e1fa4804c1ba0dc35b9af0aca52b2b8a7610c5d56eb95b7e8c7c11004f3814",
}


def study(out):
    groups = (QUARTER, THIRD, REPLAY, LONG)
    found = {a for group in groups for a in group if (out/a).is_dir()}
    for group in groups:
        if set(group) == found:
            return group
    raise ValueError(f"Expected one complete study, found {sorted(found)}")


def schedule(name):
    if name in THIRD:
        return X.inputs("D", True), (0, 500, 3000, 12000, 24000, 48000, 72000, 96000), 240
    if name == "Quarter":
        return (*T.schedule("Live"), 247)
    if name == "DualReplay":
        return (*T.schedule("Replay"), 246)
    require(name in LONG, "Unknown study arm")
    plan, times = T.schedule("Main")
    return plan if name == "Long" else [], times, 248


def frames(kind, i, tape):
    if kind == "Discs":
        require(0 <= i < 960, "Only previously seen Discs episodes are allowed")
        return tape[i*500:(i+1)*500]
    if kind == "A":
        return C.pixels(C.episode(i, 1))
    require(kind == "D", "Invalid input stream")
    board = np.random.default_rng([255, 1, i]).permutation(16).astype(np.uint8)
    sequence = X.pages("D", board)
    return C.pixels(sequence[np.arange(500)//7 % 16])


def reference(folder, number):
    if number in (241, 244):
        return T.reference(folder, number)
    raw = (folder/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY[number], "Reference scores changed")
    arms = json.loads(raw)["arms"]
    return {name: {t: {k: X.rate(k, row["results"], f"forecast_{t}") for k in R.TESTS}
                   for t in row["saves"]} for name, row in arms.items()}


def parent(name, discs, consolidate):
    if name != "Long":
        source, state = R.parent("Reverse", None, discs)
        return source, state, None
    prior = consolidate/"Live"
    for filename, digest in (("240000.pt", LIVE), ("slow_240000.pt", SLOW)):
        with (prior/filename).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "Wrong vm-00247 endpoint")
    state = C.F.load(prior/"240000.pt")
    require(state["updates"] == 1125600 and state["tick"] == 240000
            and state["base_sha256"] == C.F.SHA256, "Wrong continuation clock or vision")
    source = dict(experiment=247, tick=240000, sha256=LIVE, slow_sha256=SLOW)
    return source, state, C.F.load(prior/"slow_240000.pt")


def slow_start(folder, inherited, weights):
    """Only Long continues an existing split, including its nonzero residual."""
    if inherited is None:
        return memory_checkpoint(folder, 0, weights, None)
    value = C.F.load(folder/"slow_0.pt")
    require(value.dtype == torch.float64 and torch.equal(value, inherited)
            and not torch.equal(value, weights.double()), "Wrong inherited slow state")
    return value


def metadata(name, info, initial, prior, source, cfg):
    rate = 7.5e-6 if name in ("Quarter", "Reduced") else 3.e-5
    memory = dict(slow=3000, decay=1000) if name in MEMORY else None
    gpu = "NVIDIA GeForce RTX 3090" if name in THIRD else "NVIDIA GeForce RTX 4090"
    expected = dict(prior_updates=prior, initial_sha256=initial, lr=rate, model=cfg,
                    source=source, reset=False, memory=memory, device=gpu,
                    frames_sha256=X.TAPE if name == "DualReplay" else None)
    require(not info.get("inference_only"), "Missing training")
    for key, value in expected.items():
        require(key in info and info[key] == value, f"{name} wrong metadata for {key}")


def training(folder, info, model, tape, discs, consolidate):
    name = folder.name
    plan, times, experiment = schedule(name)
    source, state, inherited = parent(name, discs, consolidate)
    weights, previous, prior = R.initial(folder, state, False)
    metadata(name, info, previous[0], prior, source, model.cfg)
    losses, hashes = R.trace(folder, len(plan))
    require(hashlib.sha256(hashes).hexdigest() == EPISODES[experiment],
            f"Wrong episodes or order relative to vm-{experiment}")
    expected = {f"slow_{t}.pt" for t in times} if name in MEMORY else set()
    require({p.name for p in folder.glob("slow_*.pt")} == expected, "Wrong set of slow states")
    if name in MEMORY:
        slow = slow_start(folder, inherited, weights)
    stream = hashlib.sha256()
    for i, (kind, number) in enumerate(plan):
        x = frames(kind, number, tape)
        require(hashlib.sha256(x).digest() == hashes[i].tobytes(),
                f"{name} episode {i} differs from {kind} {number}")
        if 500*i in times:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            C.F.loss_probe(model, x[:32].copy(), losses[469*i])
        stream.update(x)
        tick = 500*(i+1)
        if tick in times:
            weights, previous = C.checkpoint(folder, "Pixels", tick, prior, stream.hexdigest(), previous)
            if name in MEMORY:
                slow = memory_checkpoint(folder, tick, weights, slow)
    print(name, "verified", len(plan), "episodes and", len(losses), "updates from", prior, flush=True)


def verify_arm(folder, model, tape, discs, consolidate, score):
    name = folder.name
    _, times, _ = schedule(name)
    info = json.loads((folder/"info.json").read_text())
    tests = ["A", "D", "Discs"] if name in THIRD else list(R.TESTS)
    expected = dict(arm=name, seed=1, mode="Pixels", base_sha256=C.F.SHA256, tests=tests, saves=list(times))
    for key, value in expected.items():
        require(info.get(key) == value, f"{name} wrong metadata for {key}")
    if name == "LongSlow":
        require(info["inference_only"] is True and not (folder/"training.npz").exists(),
                "Expected only frozen slow weights")
        for t in times:
            slow = C.F.load(folder.parent/"Long"/f"slow_{t}.pt")
            T.snapshot(folder, t, slow.float())
    else:
        training(folder, info, model, tape, discs, consolidate)
    return forecasts(folder, times, model, score)


def forecasts(folder, times, model, score):
    if folder.name not in THIRD:
        return R.forecasts(folder, model, times, score)
    require(score["tests"] == ["A", "D", "Discs"] and score["saves"] == list(times),
            "Wrong three-world tests or saves")
    results = score["results"]
    require(set(results) == set(score["tests"]) and set(results["Discs"]) == {
        "copy", "correct", "optical", *(f"forecast_{t}" for t in times)}, "Unexpected tests or readings")
    hits, targets = {}, {}
    for k in ("A", "D"):
        hits[k], targets[k] = X.glyphs(folder, k, model, times, results[k])
    X.motion(folder, model, times, results["Discs"])
    expected, rates = {}, {}
    for t in times:
        pairs = X.paired(hits, targets, t)
        d = pairs["disagree"]
        require(d["total"] == 13349, "Unexpected A/D disagreements")
        pct = {k: X.rate(k, results, f"forecast_{t}") for k in results}
        expected[str(t)] = dict(pct=pct, pairs=pairs)
        rates[t] = dict(pct, joint=100*d["both"]/d["total"])
    require(score["checkpoints"] == expected, "Wrong checkpoint rates or paired readings")
    if (folder/"scores.json").is_file():
        require(json.loads((folder/"scores.json").read_text()) == score, "Inconsistent arm scores")
    return rates


def distances(out, consolidate, spacing):
    folders = {"Quarter": out/"Quarter", "Live": consolidate/"Live", "G240": spacing/"G240"}
    origin = C.F.load(folders["Quarter"]/"0.pt")["weights"].numpy()
    result = {}
    for name, path in folders.items():
        np.testing.assert_array_equal(C.F.load(path/"0.pt")["weights"].numpy(), origin, strict=True)
        end = C.F.load(path/"240000.pt")["weights"].numpy()
        result[name] = float(np.linalg.norm(end.astype(np.float64)-origin))
    return result


def quarter(scores, live, control, distance):
    start, last = scores[0], scores[240000]
    require(start == live[0] == control[0], "Different quarter-rate forks")
    end = dict(Quarter=last, Live=live[240000], G240=control[240000])
    delta = {k: last[k]-end["Live"][k] for k in R.TESTS}
    food_loss = start["Discs"]-last["Discs"]
    a_loss = end["G240"]["A"]-last["A"]
    return dict(fork=start, endpoint=end, distance=distance, food_drop_pp=food_loss, a_drop_pp=a_loss,
                vs_live_pp=delta, protective=food_loss <= 10 and a_loss <= 5, competitive=min(delta.values()) >= -5)


def third(rates):
    first = {name: min((t for t, p in rows.items() if p["D"] >= 70), default=None)
             for name, rows in rates.items()}
    result = {}
    for name in THIRD:
        before, after = rates[name][0], rates[name][96000]
        require(before == rates["Standard"][0], "Different initial readings")
        delay = None if None in (first[name], first["Standard"]) else first[name]-first["Standard"]
        a_loss = before["A"]-after["A"]
        food_loss = before["Discs"]-after["Discs"]
        success = after["D"] >= 70 and after["joint"] >= 60 and a_loss <= 5 and food_loss <= 10
        result[name] = dict(first_70=first[name], initial_d_pct=before["D"], final_d_pct=after["D"],
                            joint_pct=after["joint"], a_drop_pp=a_loss, food_drop_pp=food_loss,
                            vs_standard_pp=after["D"]-rates["Standard"][96000]["D"],
                            delay_ticks=delay, success=success)
    return dict(arms=result)


def reminders(scores, replay, live):
    fork = scores[0]
    require(fork == replay[0] == live[0], "Different replay forks")
    worst, low, before, endpoint = {}, {}, {}, {}
    for name, rows in (("DualReplay", scores), ("Replay", replay)):
        worst[name] = min(v["Discs"] for t, v in rows.items() if 0 < t < 246000)
        low[name] = min(v["A"] for v in rows.values())
        before[name], endpoint[name] = rows[245000], rows[246000]
    before["Live"] = live[240000]
    gain = before["DualReplay"]["Discs"]-before["Live"]["Discs"]
    drop = before["Live"]["A"]-before["DualReplay"]["A"]
    good = worst["DualReplay"] >= fork["Discs"]-10 and low["DualReplay"] >= fork["A"]-5
    return dict(fork=fork, worst_food_pct=worst, minimum_a_pct=low, before_last=before, endpoint=endpoint,
                vs_replay_pp=worst["DualReplay"]-worst["Replay"], food_gain_pp=gain, a_drop_pp=drop,
                protective=good, added=gain >= 5 and drop <= 5)


def long_gap(rates, prior, live, main):
    start = prior[960000]
    require(start == live["Live"][0] == live["Slow"][0], "Different original fork scores")
    floor = start["Discs"]-10
    end, below = {}, {}
    for name, history, tail in (("Long", live["Live"], rates["Long"]),
                                ("LongSlow", live["Slow"], rates["LongSlow"]),
                                ("Main", {t-960000: v for t, v in prior.items() if 960000 <= t <= 1200000}, main)):
        require(history[240000] == tail[0], "Continuation differs from its parent")
        trajectory = {**history, **{t+240000: v for t, v in tail.items()}}
        end[name] = trajectory[1000000]
        below[name] = min((t for t, values in trajectory.items() if values["Discs"] < floor), default=None)
    def preserved(name):
        return end[name]["Discs"] >= floor and end[name]["A"] >= start["A"]-5
    gain = end["Long"]["Discs"]-end["Main"]["Discs"]
    drop = end["Main"]["A"]-end["Long"]["A"]
    return dict(fork=start, endpoint=end, food_floor_pct=floor, first_below=below,
                food_gain_pp=gain, a_drop_pp=drop, preserved=preserved("Long"),
                slow_preserved=preserved("LongSlow"), improved=gain >= 10 and drop <= 5)


def check(out, tape, vision, discs, spacing, replay, consolidate, absence):
    arms = study(out)
    document = json.loads((out/"summary.json").read_text())
    require(set(document["arms"]) == set(arms), "Missing or extra arms")
    require(X.W.HOLD == 2, "Changed motion tolerance")
    model = C.F.initial(vision)
    recording = R.tape_frames(tape, False)[0] if arms == REPLAY else None
    rates = {name: verify_arm(out/name, model, recording, discs, consolidate, document["arms"][name])
             for name in arms}
    actual = document["decision"]
    if arms == THIRD:
        expected = third(rates)
    else:
        prior = reference(consolidate, 247)
        if arms == QUARTER:
            new = distances(out, consolidate, spacing)
            require(new.keys() == actual["distance"].keys(), "Missing displacement")
            for name, value in new.items():
                require(abs(value-actual["distance"][name]) < 1.e-9, f"{name} wrong displacement")
            expected = quarter(rates["Quarter"], prior["Live"], reference(spacing, 244)["G240"],
                               actual["distance"])
        elif arms == REPLAY:
            expected = reminders(rates["DualReplay"], reference(replay, 246)["Replay"], prior["Live"])
        else:
            expected = long_gap(rates, reference(discs, 241)["Run"], prior, reference(absence, 248)["Main"])
    require(actual == expected, "Wrong comparison or decision")
    print("Verified archived sources, schedules, learning rates, optimizer states, sampled losses and forecasts, "
          "all open readings and decisions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("out", "tape", "vision", "discs", "spacing", "replay", "consolidate", "absence"):
        parser.add_argument("--"+option, type=Path, required=True)
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
