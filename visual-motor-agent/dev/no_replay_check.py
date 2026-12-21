"""Independent read-only CPU audit of task 00273.

Validate the uninterrupted A stream, the shared training prefix and the
forecast archives. Derive the comparisons from the original target identities,
using the earlier CPU readers without the new training and scoring modules.
"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

import balance_check as B
import cross_check as X
import recall_check as R
import recovery_check as K
import shift_check as C
from folio_check import require


NAME = "QuarterLong"
SAVES = tuple(range(0, 1000001, 40000))
SEEDS = (1001, 3001, 3002, 3003)
# SHA256 of the concatenated binary SHA256 digests in parents() order.
PARENTS = "97f2b71d51c63a10820025a489dbd267dcccf8f9d5ef7f6de6abc97300e61059"


def parents(quarter, long, recovery):
    files = [quarter/"summary.json", quarter/"Quarter/training.npz", quarter/"Quarter/240000.pt",
             long/"summary.json", recovery/"summary.json", recovery/"weights/Quarter_01_pre.pt"]
    files.extend(long/f"Long/{test}_forecast_760000.npz" for test in R.TESTS)
    files.extend(recovery/f"forecasts/{key}.npz" for key in ("Quarter_01_pre", "Quarter_25_pre", "Split_25_pre"))
    digest = hashlib.sha256()
    for path in files:
        with path.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    require(digest.hexdigest() == PARENTS, "Changed original reference files")


def check_prefix(folder, quarter, recovery, losses, hashes):
    original, inputs = R.trace(quarter/"Quarter", 480)
    np.testing.assert_array_equal(losses[:480*469], original, strict=True)
    np.testing.assert_array_equal(hashes[:480], inputs, strict=True)
    for tick in (0, 240000):
        old = C.F.load(quarter/"Quarter"/f"{tick}.pt")
        new = C.F.load(folder/f"{tick}.pt")
        for key in ("weights", "moments"):
            torch.testing.assert_close(new.pop(key), old.pop(key), rtol=0, atol=0)
        require(new == old, f"Different vm-00249 prefix at {tick}")
    first = C.F.load(recovery/"weights/Quarter_01_pre.pt")
    torch.testing.assert_close(C.F.load(folder/"40000.pt")["weights"], first, rtol=0, atol=0)


def training(folder, model, discs, quarter, long, recovery):
    source, state = R.parent("Reverse", None, discs)
    w, previous, prior = R.initial(folder, state, False)
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=NAME, seed=1, mode="Pixels", base_sha256=C.F.SHA256,
                    saves=list(SAVES), tests=list(R.TESTS))
    for key, value in expected.items():
        require(info.get(key) == value, f"Wrong metadata for {key}")
    B.metadata("Quarter", info, previous[0], prior, source, model.cfg)
    require(prior == 900480 and {p.name for p in folder.glob("*.pt")} == {f"{t}.pt" for t in SAVES},
            "Unexpected starting clock or state files")
    with np.load(folder/"training.npz", allow_pickle=False) as trace:
        require(set(trace.files) == {"starts", "losses", "sha256"}, "Unexpected training fields")
    losses, hashes = R.trace(folder, 2000)
    check_prefix(folder, quarter, recovery, losses, hashes)
    _, tail = R.trace(long/"Long", 1520)
    np.testing.assert_array_equal(hashes[480:], tail, strict=True)
    require(hashlib.sha256(tail).hexdigest() == B.EPISODES[248], "Wrong suffix relative to vm-00252")
    # Drop only the visits and the extra 10k follow-up from the replay schedule.
    numbers = [n for rule, n in K.plan()[:K.END] if rule == "A"]
    require(numbers == list(range(1920, 3920)), "Different A stream from vm-00257")
    stream = hashlib.sha256()
    for i, n in enumerate(numbers):
        x = C.pixels(C.episode(n, 1))
        require(hashlib.sha256(x).digest() == hashes[i].tobytes(), f"Wrong training input at episode {n}")
        if 500*i in SAVES:
            torch.nn.utils.vector_to_parameters(w, model.predictor.parameters())
            C.F.loss_probe(model, x[:32].copy(), losses[i*469])
        stream.update(x)
        tick = 500*(i+1)
        if tick in SAVES:
            w, previous = C.checkpoint(folder, "Pixels", tick, prior, stream.hexdigest(), previous)
    print("Matched 2,000 A episodes, 938,000 updates, optimizer clocks and the vm-00249 prefix.", flush=True)


def pixels(folder, name, tick):
    with np.load(folder/f"{name}_forecast_{tick}.npz", allow_pickle=False) as data:
        require(data.files == ["pixels"], "Expected a single pixel archive")
        value = data["pixels"]
    shape = (7, 128, 8, 64, 64) if name == "A" else (1024, 8, 64, 64)
    require(value.shape == shape and value.dtype == np.uint8, "Invalid forecast pixels")
    return value


def same_forecasts(folder, quarter, recovery):
    # All common vm-00249 frames, plus every available vm-00257 pixel
    # before the histories diverge, including the complete example movies.
    first = K.archive(recovery/"forecasts/Quarter_01_pre.npz")
    for name in R.TESTS:
        for t in (0, 240000):
            np.testing.assert_array_equal(pixels(folder, name, t), pixels(quarter/"Quarter", name, t), strict=True)
        p = pixels(folder, name, 40000)
        primary, video = (p[:, :, 6], p[:, 0]) if name == "A" else (p[:, 7], p[0])
        np.testing.assert_array_equal(first[name], primary, strict=True)
        np.testing.assert_array_equal(first[name+"_video"], video, strict=True)


def masks(letters, discs):
    """One hit flag per glyph and per food target in fixed recording order."""
    target = C.IDS[X.letters("A")[1][:, :, 6]]
    answer, _ = C.F.read_pixels(letters, np.broadcast_to(np.arange(16), target.shape))
    food = []
    for seed, exam, block in zip(SEEDS, X.recordings(), np.split(discs, 4), strict=True):
        require(seed == exam.seed, "Unexpected open recording")
        e, s = exam.regular()
        found = []
        for obj in exam.things(e, s+8):
            if obj["kind"] == "food":
                require(obj["ok"].all(), "Unexpected ineligible target")
                shift, gain = X.W.locate(block, obj)
                found.append((gain > 0) & ((shift**2).sum(axis=1) <= 4))
        require(len(found) == 2 and len(block) == 256, "Unexpected food targets")
        food.append(np.stack(found, axis=1))
    return dict(A=answer == target, Discs=np.stack(food))


def full_masks(folder, tick):
    return masks(pixels(folder, "A", tick)[:, :, 6], pixels(folder, "Discs", tick)[:, 7])


def pairs(fork, endpoints):
    for value in endpoints.values():
        require(value.shape == fork.shape and value.dtype == fork.dtype == np.bool_, "Unmatched target flags")
    # Bits encode no-replay and replay outcomes for the same target.
    code = 2*endpoints[NAME]+endpoints["Quarter"]
    neither, replay, without, both = np.bincount(code.ravel(), minlength=4).tolist()
    return dict(total=fork.size, fork=int(fork.sum()),
                hits={k: int(v.sum()) for k, v in endpoints.items()},
                from_fork={k: int((fork & v).sum()) for k, v in endpoints.items()},
                both=both, without_only=without, replay_only=replay, neither=neither)


def percentages(flags):
    return {test: 100*int(value.sum())/value.size for test, value in flags.items()}


def comparisons(folder, discs, long, recovery, rates):
    fork = full_masks(folder, 0)
    # The original fork was evaluated on a different card. Compare its target
    # identities even when arithmetic changes individual gray levels.
    original = full_masks(discs/"Run", 960000)
    for test in R.TESTS:
        np.testing.assert_array_equal(fork[test], original[test], strict=True)
    refs = json.loads((recovery/"summary.json").read_text())
    require(percentages(fork) == rates[0] == refs["fork"]["pct"], "Different original readings")
    replay = {0: rates[0]}
    for i, tick in enumerate(SAVES[1:], 1):
        pre = refs["arms"]["Quarter"]["visits"][str(i)]["pre"]
        replay[tick] = dict(A=100*pre["A"]["correct"]/14336, Discs=100*pre["Discs"]["food"]["hits"]/2048)
        require(replay[tick] == pre["pct"], "Changed vm-00257 reference rates")
    end = {NAME: full_masks(folder, 1000000), "Long": full_masks(long/"Long", 760000)}
    for arm in ("Quarter", "Split"):
        saved = K.archive(recovery/f"forecasts/{arm}_25_pre.npz")
        end[arm] = masks(saved["A"], saved["Discs"])
    reference = json.loads((long/"summary.json").read_text())["arms"]["Long"]
    endpoint = {k: percentages(v) for k, v in end.items()}
    require(endpoint == {NAME: rates[1000000], "Quarter": replay[1000000],
                         "Split": refs["arms"]["Split"]["visits"]["25"]["pre"]["pct"],
                         "Long": reference["checkpoints"]["760000"]["pct"]}, "Different endpoint counts")
    paired = {test: pairs(fork[test], {k: v[test] for k, v in end.items()}) for test in R.TESTS}
    paired["Discs"]["recordings"] = {
        str(seed): pairs(fork["Discs"][i], {k: v["Discs"][i] for k, v in end.items()})
        for i, seed in enumerate(SEEDS)}
    return replay, endpoint, paired


def decisions(rates, replay, endpoint):
    require(rates[0] == replay[0] and rates[40000] == replay[40000], "Different before replay")
    gains = {t: {k: replay[t][k]-rates[t][k] for k in R.TESTS} for t in SAVES}
    curve = {str(t): dict(QuarterLong=rates[t], Quarter=replay[t], replay_gain_pp=gains[t]) for t in SAVES}
    food = [rates[t]["Discs"] for t in SAVES]
    worst, lowest = min(food[1:]), min(rates[t]["A"] for t in SAVES)
    breach = next((t for t in SAVES if rates[t]["Discs"] < food[0]-10), None)
    first = next((t for t in SAVES if gains[t]["Discs"] >= 5), None)
    early, late = fmean(food[6:11]), fmean(food[21:26])
    benefit = fmean(replay[t]["Discs"] for t in SAVES[-5:])-late
    final, cost = gains[1000000]["Discs"], -gains[1000000]["A"]
    verdict = dict(worst_food_pct=worst, minimum_a_pct=lowest, first_below=breach,
                   mean_6_10=early, mean_21_25=late, protective=breach is None and lowest >= rates[0]["A"]-5,
                   sustained=late >= early-5, first_lead=first, final_food_gain_pp=final, late_food_gain_pp=benefit,
                   final_a_drop_pp=cost, added=min(benefit, final) >= 5 and cost <= 5, endpoint=endpoint)
    return curve, verdict


def check(out, vision, discs, quarter, long, recovery):
    parents(quarter, long, recovery)
    folder = out/NAME
    model = C.F.initial(vision)
    training(folder, model, discs, quarter, long, recovery)
    summary = json.loads((out/"summary.json").read_text())
    require(set(summary["arms"]) == {NAME} and X.W.HOLD == 2, "Wrong study or food tolerance")
    same_forecasts(folder, quarter, recovery)
    rates = R.forecasts(folder, model, SAVES, summary["arms"][NAME])
    replay, endpoint, paired = comparisons(folder, discs, long, recovery, rates)
    curve, decision = decisions(rates, replay, endpoint)
    require(summary["curve"] == curve, "Incorrect matched trajectory")
    require(summary["paired"] == paired, "Incorrect paired target counts")
    require(summary["decision"] == decision, "Incorrect decisions")
    print("Matched common forecasts, all 26 readings and controls, paired targets and decisions.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("out", "vision", "discs", "quarter", "long", "recovery"):
        parser.add_argument("--"+option, type=Path, required=True)
    torch.set_num_threads(4)
    check(**vars(parser.parse_args()))
