"""Task 00337. Validate protected coordinates, both controls and D/E acquisition."""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading

import numpy as np
import torch

import absence_check as A
import competition_check as C
import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import vectors_check as V
import veto_check as Q
import writer_check as W

ARMS = ("Ranked", "Shuffled")
WORLDS = ("A", "D", "Discs", "E")
# vm318. The treatment begins after routing. Bind the complete recorded inputs and read choices.
MOVIE = "95e07de3182f52200d5b613570f83e88b2ca9d02a659f6f47560a0973eb23497"
SELECT = "478c4680615f3816d8403d8ddb4438b453ed3b3c45d21fe332fd561d1c9169d0"
TRACE = "56b3f96e253037d73f201cc9a15ec7729640285547d4d22a1b85811b2c22f8e4"
EXTRA = "7677115d692c3c534cd185d8cddda71616d39ffd1eabc5ecfc91c241dd4a6b86"


def partition(net, ids):
    """Count coordinates by membership in complete, nonoverlapping parameter tensors."""
    ends = np.cumsum([p.numel() for p in net.parameters()])
    sizes = np.diff(np.r_[0, ends])
    require(np.all(np.diff(ids) > 0) and 0 <= ids[0] and ids[-1] < ends[-1], "Bad private ids")
    members = np.diff(np.r_[0, np.searchsorted(ids, ends)])
    require(np.all((members == 0) | (members == sizes)), "Partial private tensor")
    return members[members > 0].astype(np.int64)


def masks(lengths, values, second, original):
    require(len(values) == lengths.sum() and values.shape == second.shape == original.shape
            and np.all(second >= 0), "Invalid mask inputs")
    delta = values.astype(np.float64)-original.astype(np.float64)
    score = abs(delta)*np.sqrt(second.astype(np.float64))
    require(np.isfinite(score).all(), "Nonfinite importance")
    rng = np.random.default_rng(335)
    ranked, shuffled = np.zeros((2, len(score)), bool)
    offset = 0
    for width in lengths:
        coords = np.arange(offset, offset+width)
        # Explicitly use original index as a secondary key.
        order = np.lexsort((coords, -score[coords]))
        ranked[offset+order[:width//2]] = True
        shuffled[offset+rng.permutation(width)[:width//2]] = True
        offset += width
    return dict(Ranked=ranked, Shuffled=shuffled)


def protected(states, frozen, slot=1):
    values, moments, _ = states[0]
    for t, (v, m, _) in states.items():
        for x, prior in ((v, values), (m, moments)):
            require(x[slot][..., frozen].tobytes() == prior[slot][..., frozen].tobytes(),
                    f"Protected values or moments moved at {t}")


def replay_masked(codec, net, base, ids, frames, written, losses, states, frozen, slot=1):
    """Use ordinary per-tensor AdamW with the protected coordinates in the immutable base."""
    require(np.all((written == slot) | (written == len(states[0][2]))), "Unexpected active slot")
    locked = torch.from_numpy(ids[frozen])
    opening = states[0][0][slot, frozen]
    fixed = base["weights"].index_copy(0, locked, torch.from_numpy(opening))
    reduced = {t: (v[:, ~frozen], m[:, :, ~frozen], clock)
               for t, (v, m, clock) in states.items() if t <= 1000}
    Q.replay_first(codec, net, dict(base, weights=fixed), ids[~frozen], frames, written,
                   losses, reduced)


def trace(folder, arm, source, digest, frames, writes, ref, ticks, lengths, frozen):
    info = json.loads((folder/"info.json").read_text())
    expected = dict(arm=arm, source=source, resume_sha256=digest, seed=333, mask_seed=335,
                    saves=list(ticks), private=15808, shared=2683392, lr=A.LR)
    require(set(info) == set(expected) | {"device", "cuda", "torch"}
            and all(info[k] == v for k, v in expected.items()), "Wrong training metadata")
    with np.load(folder/"mask.npz") as f:
        require(set(f) == {"frozen", "lengths"}, "Wrong mask fields")
        np.testing.assert_array_equal(f["frozen"], frozen, strict=True)
        np.testing.assert_array_equal(f["lengths"], lengths, strict=True)
    with np.load(folder/"training.npz") as f:
        require(set(f) == {"sha256", "chosen", "losses"}, "Wrong training fields")
        np.testing.assert_array_equal(f["chosen"], writes, strict=True)
        raw = hashlib.sha256(frames[:len(writes)+31]).digest()
        np.testing.assert_array_equal(f["sha256"], np.frombuffer(raw, np.uint8), strict=True)
        costs = f["losses"]
    require(costs.shape == (len(writes), 2) and costs.dtype == np.float32
            and np.isfinite(costs).all() and (costs[writes == 3] == -1).all()
            and (costs[writes < 3] >= 0).all(), "Invalid training losses")
    # First gradient sees the same predictor in both trials and the unrestricted control.
    np.testing.assert_array_equal(costs[:32], ref[:32], strict=True)
    if (folder/"selection.npz").exists():
        E.archived(folder/"selection.npz", SELECT)
    return costs, info["device"]


def decode(saved, cpu, label):
    require(set(saved) == {w+k for w in WORLDS for k in ("_pixels", "_loss", "_sample")},
            "Wrong forecast fields")
    predictions, decoded = {}, {}
    for w in WORLDS:
        n, j, examples = (1024, 7, [0]) if w == "Discs" else (896, 6, [0, 384])
        losses, pixels, samples = (saved[w+k] for k in ("_loss", "_pixels", "_sample"))
        require(losses.shape == (n, 2) and np.all(losses >= 0) and np.isfinite(losses.sum(1)).all()
                and pixels.shape == (n, 64, 64) and samples.shape == (len(examples), 8, 64, 64),
                "Invalid forecast shapes or losses")
        np.testing.assert_array_equal(samples[:, j], pixels[examples], strict=True)
        ii, costs, frames = cpu[w]
        predictions[w] = (ii, costs[None], frames[None])
        answers = W.decode(w, pixels, {})
        if w == "Discs":
            require(all((answers[k][:, 0] == 2).all() for k in ("food", "poison")), "Motion eligibility")
            hits = np.stack([answers[k][:, 1] for k in ("food", "poison")], 1)
        else:
            hits = answers[0]
        decoded[w] = losses.sum(1), hits
    V.check_candidates({k: a[None] for k, a in saved.items()}, predictions, label)
    return decoded


def scores(slots, key, truth):
    n = len(slots)
    methods = dict(Key=key, Auto={w: np.stack([s[w][0] for s in slots]).argmin(0) for w in WORLDS})
    for i, name in enumerate(Q.FORCED[:n]):
        methods[name] = {w: np.full(len(key[w]), i) for w in WORLDS}
    conflict = truth["D"] != truth["A"]
    require(conflict.sum() == 13349 and np.all(truth["D"] != truth["E"]), "Wrong conflicting cases")
    candidates = {w: np.stack([s[w][1] for s in slots]) for w in WORLDS}
    rows = {}
    for name, which in methods.items():
        pred = {w: candidates[w][idx, np.arange(len(idx))] for w, idx in which.items()}
        a, d, e = (pred[w] == truth[w] for w in ("A", "D", "E"))
        food, poison = pred["Discs"].sum(0)
        both = int((d & e).sum())
        pct = dict(A=100*int(a.sum())/14336, D=100*int(d.sum())/14336, E=100*int(e.sum())/14336,
                   joint=100*int((a & d & conflict).sum())/13349, DE=100*both/14336,
                   Discs=100*int(food)/2048, poison=100*int(poison)/2048)
        counts = {w: np.bincount(idx, minlength=n).tolist() for w, idx in which.items()}
        rows[name] = dict(pct=pct, choice=counts, D=int(d.sum()), E=int(e.sum()), both=both,
                          replacement=int((pred["D"] == truth["E"]).sum()),
                          reverse=int((pred["E"] == truth["D"]).sum()))
    return rows


def readings(out, letter, model, base, ids, states, selector, ticks, workers):
    histories, etruth = C.questions(C.substitution())
    inputs = C.probes(model, histories)
    truth = {w: y[0].reshape(896, 16) for w, y in W.targets().items()}
    truth["E"] = etruth
    opened = E.archived(letter/"Steady"/"test_0.npz", C.OPENING)
    opened.update(E.archived(letter/"Steady"/"extra_0.npz", EXTRA))
    opening = [Q.fingerprint(v) for v in next(iter(states.values()))[0][0]]
    private = {Q.fingerprint(v): v for branch in states.values() for t in ticks for v in branch[t][0]}
    directory = out/"forecasts"
    require({p.stem for p in directory.glob("*.npz")} == set(private), "Wrong forecast inventory")
    local = threading.local()

    @torch.no_grad()
    def check(token):
        if not hasattr(local, "model"):
            local.model = copy.deepcopy(model)
        weights = base["weights"].index_copy(0, torch.from_numpy(ids), torch.from_numpy(private[token]))
        cpu = V.predict_cpu(local.model, inputs, weights)
        with np.load(directory/f"{token}.npz") as f:
            saved = dict(f)
        for j, name in enumerate(opening):
            if token == name:
                for k, x in saved.items():
                    np.testing.assert_array_equal(x, opened[k][j], strict=True, err_msg=k)
        return decode(saved, cpu, token[:12])

    with ThreadPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        decoded = dict(zip(private, pool.map(check, private), strict=True))
    results = {}
    for arm, branch in states.items():
        rows = {}
        for t in ticks:
            key = {w: selector[w+"_route"][C.SAVES.index(t)] for w in WORLDS}
            slots = [decoded[Q.fingerprint(v)] for v in branch[t][0]]
            row = scores(slots, key, truth)
            require(row == json.loads((out/arm/f"score_{t}.json").read_text()), f"{arm} score at {t}")
            rows[str(t)] = row
        results[arm] = rows
    return results


def floors(pct):
    return [k for k, minimum in (("joint", 60), ("D", 80), ("E", 80), ("Discs", 45))
            if pct[k] < minimum]


def gate(ranked, shuffled):
    gain = ranked["D"]-shuffled["D"]
    loss = shuffled["E"]-ranked["E"]
    good = gain >= 5 and ranked["E"] >= 70 and loss <= 5
    passed = {k: not floors(p) for k, p in zip(ARMS, (ranked, shuffled), strict=True)}
    return dict(d_gain=gain, e_loss=loss, advantage=good, floors=passed,
                proceed=good or any(passed.values()))


def summarize(scores_by_arm, masks_by_arm, states, writes, ticks):
    arms = {}
    full = ticks[-1] == 48000
    early = gate(*(scores_by_arm[arm]["6000"]["Key"]["pct"] for arm in ARMS))
    require(not full or early["proceed"], "Continued after a failed 6k decision")
    for arm in ARMS:
        rows = scores_by_arm[arm]
        failed = []
        for t in ticks:
            r = rows[str(t)]
            r.update(A.changes(states[arm][t], states[arm][0]))
            r["writes"] = np.bincount(writes[:t], minlength=4)[:3].tolist()
            r["skipped"] = t-sum(r["writes"])
            r["failed"] = floors(r["Key"]["pct"])
            r["passed"] = not r["failed"]
            if t >= 24000 and r["failed"]:
                failed.append(t)
        arms[arm] = dict(rows=rows, failed=failed, sustained=full and not failed,
                         frozen=int(masks_by_arm[arm].sum()))
    overlap = int(np.count_nonzero(masks_by_arm["Ranked"] & masks_by_arm["Shuffled"]))
    return dict(arms=arms, gate=early, proceed=early["proceed"], end=ticks[-1], overlap=overlap,
                advance=any(x["sustained"] for x in arms.values()))


def reference(letter, prefix, end):
    frames = Q.arrays(letter, {"frames": MOVIE})["frames"]
    choices = E.archived(letter/"Steady"/"selection.npz", SELECT)
    ref = E.archived(letter/"Steady"/"training.npz", TRACE)
    writes = Q.writes(prefix, choices["chosen"], 3)
    np.testing.assert_array_equal(ref["chosen"], writes, strict=True)
    require(np.all(writes[:31] == 3) and np.all(writes[31:] == 1), "Not the E collision")
    return frames, choices, ref["losses"], writes[:end]


def audit(out, letter, start, vision, discs, workers, replay):
    require(workers > 0, "Expected positive worker count")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with np.load(out/"Ranked"/"training.npz") as f:
        end = len(f["chosen"])
    require(end in (6000, 48000), "Unexpected horizon")
    ticks = tuple(t for t in C.SAVES if t <= end)
    snapshots = tuple(t for t in C.SNAPSHOTS if t <= end)
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial, old = Q.resume(start, ids)
    digest = A.digest(start/"Steady"/"240000.npz")
    frames, selector, ref, written = reference(letter, old["chosen"], end)
    lengths = partition(model.predictor, ids)
    frozen = masks(lengths, initial[0][1], initial[1][1, 1], base["weights"].numpy()[ids])
    if replay:
        codec, net = V.initial(vision, "cuda")
    states, devices = {}, {}
    for arm in ARMS:
        folder = out/arm
        costs, devices[arm] = trace(folder, arm, source, digest, frames, written, ref,
                                    ticks, lengths, frozen[arm])
        states[arm] = Q.checkpoints(folder, ids, initial, written, snapshots)
        protected(states[arm], frozen[arm])
        print(arm, "Verified mask, applied writes, clocks and frozen optimizer state", flush=True)
        if replay:
            replay_masked(codec, net, base, ids, frames, written, costs, states[arm], frozen[arm])
            print(arm, "Independent AdamW matched at 500 and 1000", flush=True)
    require(len(set(devices.values())) == 1, "Expected identical device type")
    rows = readings(out, letter, model, base, ids, states, selector, ticks, workers)
    result = summarize(rows, frozen, states, written, ticks)
    result.update(device=devices[ARMS[0]], resume_sha256=digest, tensors=len(lengths))
    archive(out/"summary.json", result, False)
    print("6k continuation gate", result["gate"], "sustained success", result["advance"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "letter", "start", "vision", "discs"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--replay", action="store_true")
    audit(**vars(p.parse_args()))
