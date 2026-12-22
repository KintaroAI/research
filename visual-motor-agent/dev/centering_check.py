"""Task 00307. Rebuild all three keys and replay Spread on CPU."""
import argparse
import hashlib
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from folio_check import initial, require
import spread_check as S


METHODS = ("Global", "Local", "Delta")


def centered(z):
    """Contract across time and sites separately for each ordered channel pair."""
    raw = z.astype(float).swapaxes(1, 2).reshape(len(z), 64, 6, 16)
    vectors = [S.lag(z)]
    fallback = [np.zeros(len(z), bool)]
    for x in (raw - raw.mean(2, keepdims=True), np.diff(raw, axis=2)):
        vector = np.einsum("ncti,ndti->ncd", x[:, :, :-1], x[:, :, 1:]).reshape(len(z), -1)
        length = np.sqrt((vector**2).sum(1))
        require(np.isfinite(length).all(), "Invalid centered product")
        zero = length == 0
        vector[zero] = vectors[0][zero]
        vector[~zero] /= length[~zero, None]
        vectors.append(vector)
        fallback.append(zero)
    return np.stack(vectors), np.stack(fallback)


def verify_keys(model, x, saved, mask):
    require(saved.shape == (3, len(x), 4096) and saved.dtype == np.float64, "Incorrect key layout")
    require(mask.shape == saved.shape[:2] and mask.dtype == bool, "Incorrect fallback layout")
    for i in range(0, len(x), 64):
        expected, fallback = centered(model.codes(torch.from_numpy(x[i:i+64])).numpy())
        np.testing.assert_allclose(saved[:, i:i+64], expected, atol=1.e-11, rtol=1.e-11)
        np.testing.assert_array_equal(mask[:, i:i+64], fallback, strict=True)
    return mask.sum(1)


def parity(parent, keys, routes, summary):
    """Compare the Global control with the original Spread, including all open histories."""
    with np.load(parent/"keys.npz") as old:
        np.testing.assert_array_equal(keys["offset"], old["offset"], strict=True)
        np.testing.assert_array_equal(keys["features"][:, 0], old["features"], strict=True)
        for w in S.WORLDS:
            np.testing.assert_array_equal(keys[w][0], old[w], strict=True)
    spread = S.ARMS.index("Spread")
    with np.load(parent/"routes.npz") as old:
        for k in ("chosen", *S.WORLDS):
            np.testing.assert_array_equal(routes[k][:, :, 0], old[k][:, :, spread], strict=True)
    ref = json.loads((parent/"summary.json").read_text())
    for row, old in zip(summary["results"], ref["results"], strict=True):
        for run, prior in zip(row, old, strict=True):
            require(run[0] == prior[spread], "Global scores differ from Spread")
    require(summary["robust"]["Global"] == ref["robust"]["Spread"], "Global decision changed")


def check_routes(keys, routes, summary):
    for name, size in [("chosen", (1632,)), *[(w, (4, n)) for w, n in zip(S.WORLDS, S.SIZES)]]:
        a = routes[name]
        require(a.shape == (2, 6, 3, *size) and a.dtype == np.uint8, "Incorrect route layout")
    lengths = [end-start for _, start, end in S.BLOCKS]
    source = np.split(np.arange(1632), np.cumsum(lengths)[:-1])
    labels = np.repeat([S.WORLDS.index(w) for w, _, _ in S.BLOCKS], lengths)
    robust = dict.fromkeys(METHODS, True)
    require(len(summary["results"]) == 2, "Missing phase")
    for phase, results in enumerate(summary["results"]):
        require(len(results) == 6, "Missing order")
        for p, order in enumerate(permutations(range(3))):
            blocks = [source[i] for i in (*order, 3)]
            seq = np.concatenate(blocks)
            ends = np.cumsum(list(map(len, blocks)))
            require(len(results[p]) == 3, "Missing method")
            for j, method in enumerate(METHODS):
                chosen, states = S.replay(keys["features"][phase, j, seq], "Spread", set(ends))
                np.testing.assert_array_equal(chosen, routes["chosen"][phase, p, j], strict=True)
                held = {w: S.classify(keys[w][j], states) for w in S.WORLDS}
                for w in S.WORLDS:
                    np.testing.assert_array_equal(held[w], routes[w][phase, p, j], strict=True)
                row = S.scores(chosen, labels[seq], ends, held)
                require(row == results[p][j], f"Wrong scores for {phase} {p} {method}")
                robust[method] &= row["passed"]
        print("Verified 18 streams, visit-end choices and scores for phase", phase)
    require(summary["robust"] == robust, "Wrong robustness decision")


@torch.inference_mode()
def check(out, vision, tape, parent):
    model = initial(vision)
    frames = np.load(tape, mmap_mode="r", allow_pickle=False)
    require(frames.shape == (720000, 64, 64) and frames.dtype == np.uint8
            and hashlib.sha256(frames).hexdigest() == S.TAPE, "Wrong Discs tape")
    with np.load(out/"keys.npz") as f:
        keys = dict(f)
    with np.load(out/"routes.npz") as f:
        routes = dict(f)
    summary = json.loads((out/"summary.json").read_text())
    parity(parent, keys, routes, summary)
    print("Matched Global keys, assignments and scores to vm-00290 Spread")
    offsets = np.zeros((2, 1632), np.uint8)
    offsets[1] = np.random.default_rng(305).integers(0, 7, 1632)
    np.testing.assert_array_equal(keys["offset"], offsets, strict=True)
    require(keys["features_fallback"].shape == (2, 3, 1632), "Wrong stream fallback shape")
    counts = np.zeros(3, int)
    for i, offset in enumerate(offsets):
        counts += verify_keys(model, S.histories(frames, offset), keys["features"][i],
                              keys["features_fallback"][i])
        print("Verified all three keys for phase", i)
    for w in S.WORLDS:
        counts += verify_keys(model, S.visible(w), keys[w], keys[w+"_fallback"])
    require(dict(zip(METHODS, counts.tolist())) == summary["fallback"], "Wrong fallback counts")
    print("Verified all open keys and fallback counts", counts.tolist())
    check_routes(keys, routes, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "tape", "parent"):
        p.add_argument("--"+name, type=Path, required=True)
    check(**vars(p.parse_args()))
