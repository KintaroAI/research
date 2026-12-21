"""Read-only CPU verification for tasks 00268–271.

Recover the training sequence and adaptive multipliers from the recorded
inputs and losses. Replay the next window after each non-final save, sample
forecasts on CPU, then independently read the open images and decisions.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import balance_check as B
import cross_check as X
import recall_check as R
import shift_check as C
import trace_check as T
from folio_check import require
from switch_check import memory_checkpoint


PRACTICE = ("Practice", "Gentle", "Split")
SMALL = ("SmallReplay",)
ADAPTIVE = ("SurpriseD", "SurpriseA")
LONG = ("Visits", "VisitSlow")
THIRD = (*PRACTICE, "SurpriseD")
MEMORY = ("Split", *ADAPTIVE, "Visits")
GROUPS = (PRACTICE, SMALL, ADAPTIVE, LONG)
CONTROLS = dict(Practice="Standard", Gentle="Reduced", Split="Dual", SurpriseD="Dual", SurpriseA="Live")
OLD_TRACE = "e174de79f1fee916db98c17c9180d3ae78ee9fe421ffe21cf0db03cfba746336"
COMBINED = "1511ea4e3bbe7a77bbe1deaa378718d650a070ad243706a15a7b2eec8b8781c7"
SLOW = "3be7bf5d593a6fbcbc43039d371f077e301e57fb3f310e5665486ed817b2b3aa"
SUMMARY = {
    249: "f78e76058f309eead6d27bc1077e01bd05daf1ea5b0791684460300b05d9ea5d",
    250: "7e0b7ef8c5d8412f5f24aa8414b9384059e4f28e31a1baea5f8496ff29954f6d",
    251: "a9869e7e4435e64f22d8cfad527dddec02ce724869895b5f2cc965f95c3f6a19",
    252: "aff83d717815c29f6e5485605c2c6f725fc927e3fe8bd4931a8f3b200d80f2fd",
}


def study(out):
    found = {name for group in GROUPS for name in group if (out/name).is_dir()}
    for group in GROUPS:
        if found == set(group):
            return group
    raise ValueError(f"Expected one complete study, found {sorted(found)}")


def shift_ids():
    # Only the even episode numbers from the original alternating stream ran A.
    return (2*np.random.default_rng(268).choice(960, 12, replace=False)).tolist()


def stored_ids():
    earlier = [i for k, i in T.schedule("Replay")[0] if k == "Discs"]
    pool = sorted(set(range(960)).difference(earlier))
    return np.random.default_rng(271).choice(pool, 38, replace=False).tolist()


def schedule(name):
    if name in THIRD:
        return B.schedule("Standard")[:2]
    if name == "SurpriseA":
        return T.schedule("Live")
    if name == "SmallReplay":
        return T.schedule("Replay")
    if name == "VisitSlow":
        return [], (0, 163000, 368000, 573000, 778000, 779000)
    require(name == "Visits", "Unknown arm")
    plan, times = [], [0]
    replay = iter(stored_ids())
    for start in range(2400, 3920, 80):
        plan.extend(("A", j) for j in range(start, start+80))
        times.append(500*len(plan))
        plan.extend([("Discs", next(replay)), ("Discs", next(replay))])
    return plan, (*times, 500*len(plan))


def inserted(n):
    """Number of inserted shift updates already consumed after n D windows."""
    return (n+15)//16


def next_window(n, current):
    """At an episode boundary, return the actual next 32-frame training window."""
    if n % 16:
        return current[:32]
    block, start = divmod(n//16, 469)
    past = B.frames("A", shift_ids()[block], None)
    return past[start:start+32]


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def original(discs):
    path = discs/"Run"/"training.npz"
    require(fingerprint(path) == OLD_TRACE, "Wrong vm-00241 training archive")
    with np.load(path, allow_pickle=False) as f:
        losses = f["losses"][1880*469:1920*469].astype(np.float64)
        hashes = f["sha256"][:1920]
    baseline = float((losses[:, 0]+losses[:, 1]).mean())
    require(baseline == 0.014344052387163046, "Different pre-fork baseline")
    return baseline, hashes


def parent(name, discs, dual_replay):
    if name != "Visits":
        return B.parent(name, discs, None)
    previous = dual_replay/"DualReplay"
    require(fingerprint(previous/"246000.pt") == COMBINED
            and fingerprint(previous/"slow_246000.pt") == SLOW, "Wrong vm-00251 endpoint")
    state = C.F.load(previous/"246000.pt")
    require(state["updates"] == 1131228 and state["tick"] == 246000
            and state["base_sha256"] == C.F.SHA256, "Wrong optimizer clock or vision")
    source = dict(experiment=251, tick=246000, sha256=COMBINED, slow_sha256=SLOW)
    return source, state, C.F.load(previous/"slow_246000.pt")


def metadata(name, info, cfg, source, initial, prior, baseline):
    rate = 7.5e-6 if name in ("Gentle", "SmallReplay") else 3.e-5
    adaptive = (dict(initial=baseline, short=32, long=4096, low=.25, high=4.)
                if name in ADAPTIVE else None)
    expected = dict(prior_updates=prior, initial_sha256=initial, lr=rate, model=cfg, source=source,
                    reset=False, device="NVIDIA GeForce RTX " + ("3090" if name in (*THIRD, "SurpriseA") else "4090"),
                    memory=dict(slow=3000, decay=1000) if name in MEMORY else None,
                    frames_sha256=X.TAPE if name in ("SmallReplay", "Visits") else None)
    require(not info.get("inference_only"), "Missing training")
    for key, value in expected.items():
        require(key in info and info[key] == value, f"{name} wrong metadata for {key}")
    require(info.get("adaptive") == adaptive, "Wrong adaptive settings")
    require(info.get("replay_ids") == (shift_ids() if name in PRACTICE else None),
            "Wrong inserted shift episodes")


def gate_trace(losses, initial):
    """Apply the ratio to the old baseline and use the updated persistence."""
    e = losses[:, 0].astype(np.float64)+losses[:, 1].astype(np.float64)
    b, p = initial, 0.
    fast, slow = 1-2**(-1/32), 1-2**(-1/4096)
    rows = np.empty((len(e), 3), dtype=np.float64)
    for i, error in enumerate(e.tolist()):
        z = min(1., max(0., error/(b+1.e-12)-1.))
        p += fast*(z-p)
        b += slow*(error-b)
        rows[i] = b, p, .25+3.75*p
    return rows


def gate_check(losses, gate, initial):
    require(gate.dtype == np.float64 and gate.shape == (len(losses), 3)
            and np.isfinite(gate).all(), "Invalid adaptive trace")
    np.testing.assert_allclose(gate, gate_trace(losses, initial), rtol=5.e-12, atol=1.e-13)
    m = gate[:, 2]
    return dict(updates=len(m), baseline_end=float(gate[-1, 0]), persistence_end=float(gate[-1, 1]),
                multiplier_end=float(m[-1]), minimum=float(m.min()), maximum=float(m.max()),
                mean=float(m.mean()), first_32=float(m[:32].mean()), first_469=float(m[:469].mean()),
                last_469=float(m[-469:].mean()), above_one=int((m > 1.).sum()))


def trace(folder, n, baseline, original_hashes, stats):
    name = folder.name
    windows = n*469
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        idx = np.arange(n*500)
        np.testing.assert_array_equal(data["starts"], idx[idx%500 < 469], strict=True)
        hashes, losses = data["sha256"], data["losses"]
        require(hashes.shape == (n, 32) and hashes.dtype == np.uint8, "Wrong input digest table")
        require(("replay_sha256" in data) == (name in PRACTICE), "Wrong inserted replay trace")
        if name in PRACTICE:
            windows += inserted(windows)
            np.testing.assert_array_equal(data["replay_sha256"], original_hashes[shift_ids()], strict=True)
        require(losses.shape == (windows, 2) and losses.dtype == np.float32
                and np.isfinite(losses).all() and (losses >= 0).all(), "Invalid training losses")
        require(("gate" in data) == (name in ADAPTIVE), "Wrong adaptive trace")
        if name in ADAPTIVE:
            require(gate_check(losses, data["gate"], baseline) == stats, "Incorrect multiplier statistics")
        else:
            require(stats is None, "Spurious gate statistics")
    if name in THIRD:
        number = 240
    elif name == "SurpriseA":
        number = 247
    elif name == "SmallReplay":
        number = 246
    else:
        blocks = hashes.reshape(19, 82, 32)
        np.testing.assert_array_equal(blocks[:, 80:].reshape(38, 32),
                                      original_hashes[2*np.array(stored_ids())+1], strict=True)
        hashes_a = np.ascontiguousarray(blocks[:, :80])
        require(hashlib.sha256(hashes_a).hexdigest() == B.EPISODES[248], "Changed vm-00252 letters")
        return losses, hashes
    require(hashlib.sha256(hashes).hexdigest() == B.EPISODES[number], "Wrong episode order")
    return losses, hashes


def training(folder, info, model, tape, discs, dual_replay, previous_data, stats):
    name = folder.name
    plan, times = schedule(name)
    baseline, original_hashes = previous_data
    source, state, inherited = parent(name, discs, dual_replay)
    weights, previous, prior = R.initial(folder, state, False)
    metadata(name, info, model.cfg, source, previous[0], prior, baseline)
    losses, hashes = trace(folder, len(plan), baseline, original_hashes, stats)
    expected = {f"slow_{t}.pt" for t in times} if name in MEMORY else set()
    require({p.name for p in folder.glob("slow_*.pt")} == expected, "Wrong set of slow states")
    if name in MEMORY:
        slow = B.slow_start(folder, inherited, weights)
    if name in PRACTICE:
        for j in shift_ids():
            require(hashlib.sha256(B.frames("A", j, None)).digest() == original_hashes[j].tobytes(),
                    f"Wrong replay episode {j}")
    stream = hashlib.sha256()
    for i, (kind, number) in enumerate(plan):
        x = B.frames(kind, number, tape)
        require(hashlib.sha256(x).digest() == hashes[i].tobytes(),
                f"{name} episode {i} differs from {kind} {number}")
        if 500*i in times:
            torch.nn.utils.vector_to_parameters(weights, model.predictor.parameters())
            n = i*469
            if name in PRACTICE:
                window, offset = next_window(n, x), n+inserted(n)
            else:
                window, offset = x[:32], n
            C.F.loss_probe(model, window.copy(), losses[offset])
        stream.update(x)
        tick = (i+1)*500
        if tick in times:
            # The input stream and recorded tick count D alone. AdamW counts
            # every update, including all inserted A windows to this point.
            extra = inserted((i+1)*469) if name in PRACTICE else 0
            weights, previous = C.checkpoint(folder, "Pixels", tick, prior+extra, stream.hexdigest(), previous)
            if name in MEMORY:
                slow = memory_checkpoint(folder, tick, weights, slow)
    print(name, "verified", len(plan), "episodes and", len(losses), "updates from", prior, flush=True)


def forecasts(folder, times, model, score):
    if folder.name not in THIRD:
        return R.forecasts(folder, model, times, score)
    require(score["tests"] == ["A", "D", "Discs"] and score["saves"] == list(times),
            "Wrong three-world exams")
    results = score["results"]
    require(set(results) == set(score["tests"]) and set(results["Discs"]) == {
        "copy", "correct", "optical", *(f"forecast_{t}" for t in times)}, "Unexpected exam results")
    hits, targets = {}, {}
    for k in ("A", "D"):
        hits[k], targets[k] = X.glyphs(folder, k, model, times, results[k])
    X.motion(folder, model, times, results["Discs"])
    expected, rates = {}, {}
    for t in times:
        pairs = X.paired(hits, targets, t)
        row = pairs["disagree"]
        require(row["total"] == 13349, "Different letter targets")
        pct = {k: X.rate(k, results, f"forecast_{t}") for k in results}
        expected[str(t)] = dict(pct=pct, pairs=pairs)
        rates[t] = dict(pct, joint=100*row["both"]/row["total"])
    require(score["checkpoints"] == expected, "Wrong percentages or rule pairings")
    if (folder/"scores.json").exists():
        require(json.loads((folder/"scores.json").read_text()) == score, "Inconsistent arm scores")
    return rates


def arm(folder, model, tape, discs, dual_replay, previous_data, score):
    name = folder.name
    _, times = schedule(name)
    info = json.loads((folder/"info.json").read_text())
    tests = ["A", "D", "Discs"] if name in THIRD else list(R.TESTS)
    expected = dict(arm=name, saves=list(times), seed=1, mode="Pixels", base_sha256=C.F.SHA256, tests=tests)
    for key, value in expected.items():
        require(info.get(key) == value, f"{name} wrong metadata for {key}")
    require(("gate" in score) == (name in ADAPTIVE), "Wrong gate report")
    if name == "VisitSlow":
        require(info["inference_only"] is True and not (folder/"training.npz").exists(),
                "Expected inference only")
        for t in times:
            slow = C.F.load(folder.parent/"Visits"/f"slow_{t}.pt")
            T.snapshot(folder, t, slow.float())
    else:
        training(folder, info, model, tape, discs, dual_replay, previous_data, score.get("gate"))
    return forecasts(folder, times, model, score)


def reference(folder, number):
    """Recover percentages from the counts of independently audited controls."""
    if number in (241, 246, 247):
        return B.reference(folder, number)
    data = (folder/"summary.json").read_bytes()
    require(hashlib.sha256(data).hexdigest() == SUMMARY[number], f"Changed vm-{number} scores")
    result = {}
    for name, row in json.loads(data)["arms"].items():
        rates = {}
        for t in row["saves"]:
            values = {k: X.rate(k, row["results"], f"forecast_{t}") for k in row["tests"]}
            if number == 250:
                pair = row["checkpoints"][str(t)]["pairs"]["disagree"]
                require(pair["total"] == 13349, "Wrong control targets")
                values["joint"] = 100*pair["both"]/pair["total"]
            rates[t] = values
        result[name] = rates
    return result


def compare(name, rates, fixed):
    """Replay or adaptive slow transfer against the same fixed control."""
    start = rates[0]
    require(start == fixed[0], "Different forks")
    tick = 96000 if name in THIRD else 240000
    after = rates[tick]
    delta = {k: after[k]-fixed[tick][k] for k in after}
    a_drop = start["A"]-after["A"]
    food_drop = start["Discs"]-after["Discs"]
    success = a_drop <= 5 and food_drop <= 10
    result = dict(control=CONTROLS[name], vs_control_pp=delta, a_drop_pp=a_drop, food_drop_pp=food_drop)
    if name in THIRD:
        first = min((t for t, v in rates.items() if v["D"] >= 70), default=None)
        result.update(first_70=first, joint_pct=after["joint"])
        success = success and after["D"] >= 70 and after["joint"] >= 60
    if name == "SurpriseD":
        result["d_70_at_500"] = rates[500]["D"] >= 70
    if name in ADAPTIVE:
        result["improved"] = delta["Discs"] >= 5 and min(delta["A"], delta.get("D", 0)) >= -5
    return dict(result, success=success)


def small_replay(small, replay, dual, quarter):
    start = small[0]
    require(start == replay[0] == dual[0] == quarter[0], "Mismatched replay starts")
    worst, minimum, before, after = {}, {}, {}, {}
    for name, rows in (("SmallReplay", small), ("Replay", replay), ("DualReplay", dual)):
        worst[name] = min(r["Discs"] for t, r in rows.items() if 0 < t < 246000)
        minimum[name] = min(r["A"] for r in rows.values())
        before[name], after[name] = rows[245000], rows[246000]
    before["Quarter"] = quarter[240000]
    trial = before["SmallReplay"]
    gain = trial["Discs"]-quarter[240000]["Discs"]
    drop = quarter[240000]["A"]-trial["A"]
    protective = start["Discs"]-worst["SmallReplay"] <= 10 and start["A"]-minimum["SmallReplay"] <= 5
    deficits = [before["DualReplay"][k]-trial[k] for k in R.TESTS]
    deficits.append(worst["DualReplay"]-worst["SmallReplay"])
    return dict(fork=start, worst_food_pct=worst, minimum_a_pct=minimum, before_last=before,
                endpoint=after, protective=protective, competitive=max(deficits) <= 5,
                food_gain_pp=gain, a_drop_pp=drop, added=gain >= 5 and drop <= 5)


def visits(rates, previous, long):
    start = previous[0]
    now = rates["Visits"]
    require(previous[246000] == now[0], "Different visit-six endpoint")
    trajectory = {**previous, **{246000+t: r for t, r in now.items()}}
    before = {str(j): trajectory[41000*j-1000] for j in range(1, 26)}
    food = [row["Discs"] for row in before.values()]
    worst = min(food)
    low = min(row["A"] for row in trajectory.values())
    early, late = sum(food[5:10])/5, sum(food[20:25])/5
    control = long[760000]
    gain = before["25"]["Discs"]-control["Discs"]
    drop = control["A"]-before["25"]["A"]
    return dict(fork=start, before=before, worst_food_pct=worst, minimum_a_pct=low,
                mean_6_10=early, mean_21_25=late, control=control, food_gain_pp=gain,
                a_drop_pp=drop, protective=start["Discs"]-worst <= 10 and start["A"]-low <= 5,
                sustained=early-late <= 5, improved=gain >= 10 and drop <= 5,
                before_last={k: rates[k][778000] for k in LONG},
                endpoint={k: rates[k][779000] for k in LONG})


def check(out, vision, tape, discs, replay, consolidate, quarter, third, dual_replay, long):
    group = study(out)
    document = json.loads((out/"summary.json").read_text())
    require(set(document["arms"]) == set(group), "Missing or extra arms")
    require(X.W.HOLD == 2, "Changed motion tolerance")
    model = C.F.initial(vision)
    recording = R.tape_frames(tape, False)[0] if group in (SMALL, LONG) else None
    previous = original(discs)
    rates = {k: arm(out/k, model, recording, discs, dual_replay, previous, document["arms"][k])
             for k in group}
    initial = reference(discs, 241)["Run"][960000]
    if group in (PRACTICE, ADAPTIVE):
        controls = reference(third, 250)
        if group == ADAPTIVE:
            controls.update(reference(consolidate, 247))
        expected = dict(arms={k: compare(k, rates[k], controls[CONTROLS[k]]) for k in group})
        starts = [rows[0] for rows in rates.values()]
    else:
        dual = reference(dual_replay, 251)["DualReplay"]
        if group == SMALL:
            expected = small_replay(rates["SmallReplay"], reference(replay, 246)["Replay"],
                                    dual, reference(quarter, 249)["Quarter"])
        else:
            expected = visits(rates, dual, reference(long, 252)["Long"])
        starts = [expected["fork"]]
    require(all(all(row[k] == initial[k] for k in R.TESTS) for row in starts), "Different vm-00241 fork")
    require(document["decision"] == expected, "Wrong comparisons or decisions")
    print("Verified sources, input schedules, optimizer states, multipliers where applicable, sampled losses "
          "and forecasts, all open readings and decisions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("out", "vision", "tape", "discs", "replay", "consolidate", "quarter", "third",
                   "dual-replay", "long"):
        parser.add_argument("--"+option, type=Path, required=True)
    torch.set_num_threads(2)
    check(**vars(parser.parse_args()))
