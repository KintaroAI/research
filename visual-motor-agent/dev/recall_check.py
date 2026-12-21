"""Read-only CPU audit for tasks 00257–259.

Reconstruct schedules from episode numbers and verify the parent states, first
loss after every nonfinal save, images, counts and decisions without the study
trainer or scorer. Only the four open recording seeds are used for evaluation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import cross_check as X
import shift_check as C
from folio_check import require


RETURN = ("Experienced", "Letters", "Fresh")
REVERSE = ("Reverse",)
SPACING = ("G240", "G120", "G60", "G40", "G20")
TESTS = ("A", "Discs")
# Archived file hashes from the two parents' SHA256RESULT manifests.
PARENTS = {
    (240, 1200000): "3fdf42c264c1ef815348055a23cde43d1cce3e54b0d0322b32dcc052e5561a4e",
    (241, 1200000): "8b3f2d940c8b100da28b2c89c354821242910799d79629f26e632cc7a637a69d",
    (241, 960000): "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581",
}
SUMMARY = "f91b036f3bcf928173f602f5d877d20255bccf765e4fb73ef8c5d3fe9919dca1"
EXTENDED = "4f3973fcb146ad4e9467c3b5f69612f0db6e96633e5bc11588edf06e38a50433"
FOOD_FLOOR = 10 + 100*22/2048
A_FLOOR = 16.25


def study(out):
    found = {arm for arms in (RETURN, REVERSE, SPACING) for arm in arms if (out/arm).is_dir()}
    for arms in (RETURN, REVERSE, SPACING):
        if found == set(arms):
            return arms
    raise ValueError(f"Expected one complete study, found {sorted(found)}")


def schedule(arm):
    """Give every block an absolute source episode number within its own world."""
    if arm in RETURN:
        return [("Discs", i) for i in range(960, 972)], (0, 500, 1000, 2000, 6000)
    if arm in REVERSE:
        return [("Discs", i) for i in range(960, 1440)], (
            0, 3000, 12000, 48000, 96000, 144000, 192000, 240000)
    require(arm in SPACING, "Unregistered spacing schedule")
    # One Discs episode per 40 A episodes. Number the source streams separately.
    width = int(arm[1:])//20
    block = 41*width
    plan, saves = [], [0]
    for i in range(492):
        group, pos = divmod(i, block)
        if pos < 40*width:
            plan.append(("A", 1920 + i - group*width))
        else:
            if pos == 40*width:
                saves.append(500*i)
            plan.append(("Discs", 960 + i - (group+1)*40*width))
    return plan, (*saves, 246000)


def tape_frames(path, extended):
    tape = np.load(path, mmap_mode="r", allow_pickle=False)
    size = 720000 if extended else 500000
    require(tape.shape == (size, 64, 64) and tape.dtype == np.uint8, "Wrong Discs tape")
    h = hashlib.sha256(tape[:500000])
    require(h.hexdigest() == X.TAPE, "Changed vm-00196 recording")
    if extended:
        h.update(tape[500000:])
        require(h.hexdigest() == EXTENDED, "Changed extended recording")
    return tape, h.hexdigest()


def parent(arm, letters, discs):
    if arm == "Fresh":
        return None, None
    exp = 240 if arm == "Letters" else 241
    tick = 1200000 if arm in RETURN else 960000
    path = (letters if exp == 240 else discs)/"Run"/f"{tick}.pt"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    require(digest == PARENTS[exp, tick], "Changed parent snapshot")
    state = C.F.load(path)
    require(state["tick"] == tick and state["updates"] == 469*(tick//500)
            and state["base_sha256"] == C.F.SHA256, "Wrong parent step or vision")
    return dict(experiment=exp, tick=tick, sha256=digest), state


def initial(folder, source, reset):
    """A reset keeps the inherited weights and clears both Adam moments and step."""
    state = C.F.load(folder/"0.pt")
    w, m = state.pop("weights"), state.pop("moments")
    prior = 0 if reset else source["updates"]
    require(state == dict(mode="Pixels", seed=1, base_sha256=C.F.SHA256, tick=0,
                          updates=prior, input_sha256=hashlib.sha256().hexdigest()),
            "Wrong initial optimizer clock or input digest")
    require(w.shape == (C.F.PARAMETERS,) and m.shape == (2, C.F.PARAMETERS)
            and w.dtype == m.dtype == torch.float32, "Bad initial tensors")
    hashes = tuple(C.F.digest(x.numpy()) for x in (w, *m))
    if source is None:
        require(hashes[0] == C.F.INITIAL, "Wrong fresh initialization")
    else:
        require(torch.equal(w, source["weights"]), "Changed inherited predictor")
    if reset:
        require(not m.any(), "Adam moments were not reset")
    else:
        require(torch.equal(m, source["moments"]), "Changed inherited moments")
    return w, hashes, prior


def trace(folder, n):
    with np.load(folder/"training.npz", allow_pickle=False) as save:
        ticks = np.arange(500*n)
        np.testing.assert_array_equal(save["starts"], ticks[ticks % 500 < 469], strict=True)
        losses, hashes = save["losses"], save["sha256"]
    require(hashes.shape == (n, 32) and hashes.dtype == np.uint8, "Bad input hashes")
    require(losses.shape == (469*n, 2) and losses.dtype == np.float32
            and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid loss trace")
    return losses, hashes


def training(folder, arm, model, tape, digest, letters, discs):
    plan, times = schedule(arm)
    metadata, source = parent(arm, letters, discs)
    weights, previous, prior = initial(folder, source, arm in RETURN)
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=arm, seed=1, mode="Pixels", base_sha256=C.F.SHA256,
                    prior_updates=prior, initial_sha256=previous[0], saves=list(times),
                    tests=list(TESTS), lr=3.e-5, model=model.cfg, source=metadata,
                    reset=arm in RETURN, frames_sha256=digest)
    for key, value in expected.items():
        require(key in info and info[key] == value, f"{arm} wrong metadata for {key}")
    losses, hashes = trace(folder, len(plan))
    stream = hashlib.sha256()
    for i, (rule, episode) in enumerate(plan):
        window = (tape[500*episode:500*(episode+1)] if rule == "Discs"
                  else C.pixels(C.episode(episode, 1)))
        require(hashlib.sha256(window).digest() == hashes[i].tobytes(),
                f"{arm} episode {i} differs from {rule} {episode}")
        if 500*i in times:
            if i:
                weights, previous = C.checkpoint(folder, "Pixels", 500*i, prior, stream.hexdigest(), previous)
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            C.F.loss_probe(model, window[:32].copy(), losses[469*i])
        stream.update(window)
    C.checkpoint(folder, "Pixels", times[-1], prior, stream.hexdigest(), previous)
    print(arm, "verified", len(plan), "episodes and", len(losses), "updates from", prior, flush=True)
    return times, info["device"]


def forecasts(folder, model, times, score):
    require(score["saves"] == list(times) and score["tests"] == list(TESTS), "Wrong exams or saves")
    rows = score["results"]
    require(set(rows) == set(TESTS) and set(rows["Discs"]) == {
        "copy", "correct", "optical", *(f"forecast_{t}" for t in times)}, "Unexpected results")
    X.glyphs(folder, "A", model, times, rows["A"])
    X.motion(folder, model, times, rows["Discs"])
    checks = {str(t): dict(pct={k: X.rate(k, rows, f"forecast_{t}") for k in TESTS}) for t in times}
    require(score["checkpoints"] == checks, "Wrong reported percentages")
    saved = folder/"scores.json"
    if saved.exists():
        require(json.loads(saved.read_text()) == score, "Different per-arm scores")
    return {t: checks[str(t)]["pct"] for t in times}


def reacquisition(rates):
    food = {a: rates[a][2000]["Discs"] for a in RETURN}
    gain = {a: food[a] - rates[a][0]["Discs"] for a in RETURN}
    controls = {}
    for a in ("Letters", "Fresh"):
        lead = food["Experienced"] - food[a]
        more = gain["Experienced"] - gain[a]
        controls[a] = dict(lead_pp=lead, gain_lead_pp=more, passed=min(lead, more) >= 10)
    return dict(tick=2000, food_pct=food, gain_pp=gain, controls=controls,
                faster=all(c["passed"] for c in controls.values()))


def prior_acquisition(discs, fork):
    """Check both adjacent pre-gap readings from the independently audited parent."""
    raw = (discs/"summary.json").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == SUMMARY, "Changed vm-00241 reference")
    rows = json.loads(raw)["Run"]["results"]
    require(X.boundary("A", rows) == A_FLOOR and X.boundary("Discs", rows) == FOOD_FLOOR,
            "Changed acquisition floors")
    clear = rows["A"]["forecast_0"]["plus7"]["external"]["clear_correct"]
    require(fork["correct"]*100 >= A_FLOOR*14336 and 100*(fork["clear_correct"]-clear) >= 2*14336,
            "Restored predictor does not pass the original A checks")
    for tick in (959500, 960000):
        key = f"forecast_{tick}"
        hits = rows["A"][key]["plus7"]["external"]["clear_correct"]
        require(X.rate("A", rows, key) >= A_FLOOR and 100*(hits-clear) >= 2*14336
                and X.rate("Discs", rows, key) >= FOOD_FLOOR, "Unacquired pre-gap task")


def reverse(rates):
    start = rates[0]["A"]
    away = {}
    for tick in (48000, 240000):
        now = rates[tick]["A"]
        delta = start-now
        away[str(tick)] = dict(pct=now, drop_pp=delta, substantial=delta >= 10, lost=now < A_FLOOR)
    return dict(pre_pct=start, floor_pct=A_FLOOR, food_floor_pct=FOOD_FLOOR,
                food_acquired=all(v["Discs"] >= FOOD_FLOOR for v in rates.values()), away=away)


def spacing(rates):
    fork = rates["G240"][0]
    control = rates["G240"][240000]["Discs"]
    schedules, preferred = {}, None
    for arm in SPACING:
        scores = rates[arm]
        require(scores[0] == fork, "Different fork scores")
        gap = 1000*int(arm[1:])
        visits = []
        for a in range(gap, 240001, gap):
            d = (a-gap)//40
            values = scores[a+d]
            visits.append(dict(tick=a+d, a_ticks=a, discs_ticks=d,
                               food_pct=values["Discs"], a_pct=values["A"]))
        worst = min(v["food_pct"] for v in visits)
        lowest = min(v["A"] for v in scores.values())
        lead = worst-control
        safe = lead >= 10 and worst >= fork["Discs"]-10 and lowest >= fork["A"]-5
        schedules[arm] = dict(gap=gap, visits=visits, worst_food_pct=worst,
                              worst_a_pct=min(v["a_pct"] for v in visits),
                              last_food_pct=visits[-1]["food_pct"], endpoint_food_pct=scores[246000]["Discs"],
                              minimum_a_pct=lowest, lead_pp=lead, protective=safe)
        if safe and preferred is None:
            preferred = arm
    return dict(schedules=schedules, preferred=preferred)


def check(out, vision, tape, letters, discs):
    arms = study(out)
    require(X.W.HOLD == 2, "Changed motion tolerance")
    summary = json.loads((out/"summary.json").read_text())
    require(set(summary["arms"]) == set(arms), "Missing or extra scores")
    frames, digest = tape_frames(tape, arms == REVERSE)
    model = C.F.initial(vision)
    rates, devices = {}, set()
    for arm in arms:
        folder = out/arm
        times, device = training(folder, arm, model, frames, digest, letters, discs)
        devices.add(device)
        rates[arm] = forecasts(folder, model, times, summary["arms"][arm])
    if arms == RETURN:
        expected = reacquisition(rates)
    elif arms == REVERSE:
        prior_acquisition(discs, summary["arms"]["Reverse"]["results"]["A"]["forecast_0"]["plus7"]["external"])
        expected = reverse(rates["Reverse"])
    else:
        require(len(devices) == 1, "Different devices across schedules")
        expected = spacing(rates)
    require(summary["decision"] == expected, "Incorrect study decision")
    print("Verified source states, training traces, sampled losses and forecasts, scores and decisions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "tape", "letters", "discs"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
