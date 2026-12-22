"""Independent CPU audit for task 00274.

Rebuild the half-replay stream from the earlier recordings, check the common
prefix and optimizer checkpoints, then audit the matched open forecasts. The
new experiment's trainer and scorer are deliberately independent of this file.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

import no_replay_check as Q
import recall_check as R
import recovery_check as K
import revisit_check as V
import shift_check as C
from folio_check import require


NAME = "HalfReplay"
NONE, FULL = "QuarterLong", "Quarter"
# Q.SAVES counts only letter ticks. A checkpoint precedes the next visit.
SAVES = tuple(t+500*max(0, j-1) for j, t in enumerate(Q.SAVES))
# SHA256 of the binary digests in parents() order from the archived controls.
REFERENCES = "3d24ca26c5e91003e68c69cb1be5e212643cfb5b75831688313db51c90aeb77d"


def parents(small, none, recovery):
    paths = [small/"SmallReplay/training.npz", small/"SmallReplay/40000.pt",
             none/"QuarterLong/training.npz", none/"QuarterLong/40000.pt", none/"summary.json",
             recovery/"summary.json", recovery/"Main/training.npz", recovery/"weights/Quarter_01_pre.pt",
             recovery/"forecasts/Quarter_01_pre.npz", recovery/"forecasts/Quarter_25_pre.npz"]
    paths.extend(none/f"QuarterLong/{k}_forecast_1000000.npz" for k in R.TESTS)
    digest = hashlib.sha256()
    for path in paths:
        digest.update(bytes.fromhex(V.fingerprint(path)))
    require(digest.hexdigest() == REFERENCES, "Changed archived controls")


def schedule():
    """Select the first of each pair in visits 1–24 from the full episode list."""
    full = K.plan()[:K.episode(25, "pre")]
    selected = [i for i in range(len(full)) if i % 82 != 81]
    plan = [full[i] for i in selected]
    require([i for k, i in plan if k == "A"] == list(range(1920, 3920)), "Wrong letter episodes")
    require([i for i, (k, _) in enumerate(plan) if k == "Discs"] == list(range(80, 2024, 81)),
            "Wrong replay placement")
    return plan, selected


def inputs(losses, hashes, full, absent, tail, old):
    """Validate shared losses and all ordered hashes, including pre-fork Discs."""
    plan, selected = schedule()
    full_loss, full_hashes = full
    no_loss, no_hashes = absent
    # No replay agrees through 40k. Full replay also shares the next episode.
    np.testing.assert_array_equal(losses[:80*469], no_loss[:80*469], strict=True)
    np.testing.assert_array_equal(losses[:81*469], full_loss[:81*469], strict=True)
    recorded = np.concatenate((full_hashes, tail))
    np.testing.assert_array_equal(hashes, recorded[selected], strict=True)
    visits = np.arange(len(plan)) % 81 == 80
    np.testing.assert_array_equal(hashes[~visits], no_hashes, strict=True)
    # In vm-00241 the odd numbered episodes of the original stream were Discs.
    origins = [2*n+1 for kind, n in plan if kind == "Discs"]
    np.testing.assert_array_equal(hashes[visits], old[origins], strict=True)
    return plan


def common_states(folder, small, none, recovery):
    for t in (0, 40000):
        current = C.F.load(folder/f"{t}.pt")
        for source in (small/"SmallReplay", none/NONE):
            previous = C.F.load(source/f"{t}.pt")
            for key in ("weights", "moments"):
                torch.testing.assert_close(current[key], previous[key], rtol=0, atol=0)
            require(all(current[k] == previous[k] for k in ("updates", "tick", "input_sha256")),
                    f"Different pre-replay clock or inputs at {t}")
    first = C.F.load(recovery/"weights/Quarter_01_pre.pt")
    torch.testing.assert_close(C.F.load(folder/"40000.pt")["weights"], first, rtol=0, atol=0)


def training(folder, model, tape, discs, small, none, recovery):
    source, state = R.parent("Reverse", None, discs)
    w, previous, prior = R.initial(folder, state, False)
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=NAME, seed=1, mode="Pixels", base_sha256=C.F.SHA256,
                    tests=list(R.TESTS), saves=list(SAVES))
    for key, value in expected.items():
        require(info.get(key) == value, f"Unexpected {key}")
    V.metadata("SmallReplay", info, model.cfg, source, previous[0], prior, None)
    require(prior == 900480 and {p.name for p in folder.glob("*.pt")} == {f"{t}.pt" for t in SAVES},
            "Wrong inherited clock or set of checkpoints")
    with np.load(folder/"training.npz", allow_pickle=False) as data:
        require(set(data.files) == {"starts", "losses", "sha256"}, "Unexpected training fields")
    losses, hashes = R.trace(folder, 2024)
    common_states(folder, small, none, recovery)
    _, old = V.original(discs)
    with np.load(recovery/"Main/training.npz", allow_pickle=False) as main:
        np.testing.assert_array_equal(main["episode"], np.arange(492, 2070), strict=True)
        plan = inputs(losses, hashes, R.trace(small/"SmallReplay", 492),
                      R.trace(none/NONE, 2000), main["sha256"], old)
    stream = hashlib.sha256()
    for i, (kind, n) in enumerate(plan):
        x = Q.B.frames(kind, n, tape)
        require(hashlib.sha256(x).digest() == hashes[i].tobytes(), f"Wrong {kind} episode {n}")
        if i*500 in SAVES:
            torch.nn.utils.vector_to_parameters(w, model.predictor.parameters())
            C.F.loss_probe(model, x[:32].copy(), losses[469*i])
        stream.update(x)
        t = (i+1)*500
        if t in SAVES:
            w, previous = C.checkpoint(folder, "Pixels", t, prior, stream.hexdigest(), previous)
    require(t == SAVES[-1] and prior+len(losses) == 1849736, "Wrong final clock")
    print("Matched 2,000 A and 24 stored Discs episodes, shared losses and all optimizer clocks.", flush=True)


def common_pixels(folder, small, none, recovery):
    first = K.archive(recovery/"forecasts/Quarter_01_pre.npz")
    for test in R.TESTS:
        for tick in (0, 40000):
            trial = Q.pixels(folder, test, tick)
            for control in (small/"SmallReplay", none/NONE):
                np.testing.assert_array_equal(trial, Q.pixels(control, test, tick), strict=True)
            if tick:
                primary, video = (trial[:, :, 6], trial[:, 0]) if test == "A" else (trial[:, 7], trial[0])
                np.testing.assert_array_equal(primary, first[test], strict=True)
                np.testing.assert_array_equal(video, first[test+"_video"], strict=True)


def paired(fork, end):
    require(set(end) == {NAME, NONE, FULL} and all(x.shape == fork.shape and x.dtype == fork.dtype == np.bool_
            for x in end.values()), "Expected matched boolean targets")

    def table(control):
        code = 2*end[NAME]+end[control]
        neither, other, half, both = np.bincount(code.ravel(), minlength=4).tolist()
        return dict(both=both, half_only=half, control_only=other, neither=neither)

    return dict(total=fork.size, fork=int(fork.sum()), hits={k: int(x.sum()) for k, x in end.items()},
                from_fork={k: int((fork & x).sum()) for k, x in end.items()},
                vs_none=table(NONE), vs_full=table(FULL))


def targets(folder, none, recovery, start, endpoint):
    fork = Q.full_masks(folder, 0)
    saved = K.archive(recovery/"forecasts/Quarter_25_pre.npz")
    end = {NAME: Q.full_masks(folder, SAVES[-1]), NONE: Q.full_masks(none/NONE, 1000000),
           FULL: Q.masks(saved["A"], saved["Discs"])}
    require(start == Q.percentages(fork) and endpoint == {k: Q.percentages(x) for k, x in end.items()},
            "Inconsistent fork or endpoint counts")
    result = {k: paired(fork[k], {arm: v[k] for arm, v in end.items()}) for k in R.TESTS}
    result["Discs"]["recordings"] = {
        str(seed): paired(fork["Discs"][i], {k: v["Discs"][i] for k, v in end.items()})
        for i, seed in enumerate(Q.SEEDS)}
    return result


def references(none, recovery):
    previous = json.loads((none/"summary.json").read_text())
    full = json.loads((recovery/"summary.json").read_text())
    trial = previous["arms"][NONE]
    absent, replay = {}, {}
    for j, t in enumerate(Q.SAVES):
        absent[t] = {k: Q.X.rate(k, trial["results"], f"forecast_{t}") for k in R.TESTS}
        before = full["arms"][FULL]["visits"][str(j)]["pre"] if j else full["fork"]
        replay[t] = dict(A=100*before["A"]["correct"]/14336, Discs=100*before["Discs"]["food"]["hits"]/2048)
        row = previous["curve"][str(t)]
        require(row[NONE] == absent[t] and row[FULL] == replay[t], "Mismatched archived controls")
    return absent, replay


def decisions(trial, absent, replay):
    """Use matched A exposure for every comparison, including the first crossings."""
    rates = {a: trial[t] for a, t in zip(Q.SAVES, SAVES, strict=True)}
    for t in (0, 40000):
        require(rates[t] == absent[t] == replay[t], "Different scores before first replay")
    curve = {}
    for t in Q.SAVES:
        row = {NAME: rates[t], NONE: absent[t], FULL: replay[t]}
        for key, other in (("vs_none_pp", absent), ("vs_full_pp", replay)):
            row[key] = {k: rates[t][k]-other[t][k] for k in R.TESTS}
        curve[str(t)] = row

    readings = Q.SAVES[1:]
    food = [rates[t]["Discs"] for t in readings]
    letters = [rates[t]["A"] for t in readings]
    early, late = fmean(food[5:10]), fmean(food[20:25])
    below = next((t for t in readings if rates[t]["Discs"] < rates[0]["Discs"]-10), None)
    below_a = next((t for t in readings if rates[t]["A"] < rates[0]["A"]-5), None)
    lead = next((t for t in readings if curve[str(t)]["vs_none_pp"]["Discs"] >= 5), None)

    def differences(control):
        return dict(final_food=food[-1]-control[1000000]["Discs"],
                    late_food=late-fmean(control[t]["Discs"] for t in readings[-5:]),
                    final_a=letters[-1]-control[1000000]["A"])

    vs_none, vs_full = differences(absent), differences(replay)
    protective = below is None and below_a is None
    sustained = late >= early-5
    gain = min(vs_none["final_food"], vs_none["late_food"]) >= 5 and vs_none["final_a"] >= -5
    close = min(vs_full.values()) >= -2
    endpoint = {k: curve["1000000"][k] for k in (NAME, NONE, FULL)}
    decision = dict(worst_food_pct=min(food), minimum_a_pct=min(letters), first_below=below, first_a_below=below_a,
                    mean_6_10=early, mean_21_25=late, protective=protective, sustained=sustained, first_lead=lead,
                    vs_none_pp=vs_none, vs_full_pp=vs_full, added=gain, within_two=close,
                    replacement=protective and sustained and gain and close, endpoint=endpoint)
    return curve, decision


def check(out, vision, tape, discs, small, none, recovery):
    parents(small, none, recovery)
    folder = out/NAME
    model = C.F.initial(vision)
    frames, _ = R.tape_frames(tape, False)
    training(folder, model, frames, discs, small, none, recovery)
    common_pixels(folder, small, none, recovery)
    report = json.loads((out/"summary.json").read_text())
    require(set(report["arms"]) == {NAME} and Q.X.W.HOLD == 2, "Wrong model or tolerance")
    rates = R.forecasts(folder, model, SAVES, report["arms"][NAME])
    curve, decision = decisions(rates, *references(none, recovery))
    require(curve == report["curve"], "Different aligned trajectory")
    require(decision == report["decision"], "Different retention or replacement decision")
    require(targets(folder, none, recovery, rates[0], decision["endpoint"]) == report["paired"],
            "Inconsistent paired hits")
    print("Verified all forecasts, 26 matched readings, endpoint pairs and decisions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "tape", "discs", "small", "none", "recovery"):
        parser.add_argument("--"+field, type=Path, required=True)
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
