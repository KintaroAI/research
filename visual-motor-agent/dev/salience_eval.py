"""Task 00418. Compare the full predictor and the last update's mask on fixed open probes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from priming_audit import require
from salience import ARMS, K, SAVES, WIDTH
import tencontest_eval as E
import tencontest_open as O
import tencontest_verify as V


# Raw float32 predictor vector from vm-00241 Run 972k.
P1 = "94426198b0cffe60a58e3e0147c24f4e5ea16274f3175707a016ddbd20f5480e"


def vectors(folder, tick):
    """Make one immutable choice per save, before consulting any probe history or score."""
    state = json.loads((folder/f"state_{tick}.json").read_text())
    key = state["weights"]
    require(folder.name in ARMS and tick in SAVES and state["tick"] == tick
            and state["steps"] == max(0, tick-31), "Unexpected checkpoint clock")
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "Invalid weight key")
    full = E.weights(folder, key)
    result = {"Full": (full, full)}
    if tick == 0:
        require(key == P1 and state["mask"] is None, "Wrong P1 start or premature mask")
        return result

    packed = np.load(folder/"masks"/f"{tick}.npy", allow_pickle=False)
    require(packed.shape == (WIDTH//8,) and packed.dtype == np.uint8
            and hashlib.sha256(packed).hexdigest() == state["mask"], "Wrong packed update mask")
    keep = np.unpackbits(packed, bitorder="big").astype(bool)
    require(keep.size == WIDTH and keep.sum() == (WIDTH if folder.name == "Dense" else K),
            "Wrong update count")
    if folder.name != "Dense":
        sparse = np.zeros_like(full)
        sparse[keep] = full[keep]
        # Build the verifier's vector independently, clearing bits in file order.
        other = full.copy()
        bits = np.array([128, 64, 32, 16, 8, 4, 2, 1], np.uint8)
        other.reshape(-1, 8)[(packed[:, None] & bits) == 0] = 0
        np.testing.assert_array_equal(sparse, other, strict=True)
        result["Sparse"] = (sparse, other)
    return result


def checkpoints(out, follow):
    """A state file appears atomically after its weight and mask files are complete."""
    pending = [(out/arm, tick) for tick in SAVES for arm in ARMS]
    while pending:
        waiting = []
        for folder, tick in pending:
            path = folder/f"state_{tick}.json"
            if path.is_file():
                yield folder, tick
            elif follow:
                waiting.append((folder, tick))
            else:
                raise FileNotFoundError(path)
        if len(waiting) == len(pending):
            time.sleep(1)
        pending = waiting


def run(out, predict, verify, truth, copied, follow=False):
    """Save the scored horizons and publish a row only after both inference paths agree."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        for folder, tick in checkpoints(out, follow):
            directory = folder/"forecasts"
            directory.mkdir(exist_ok=True)
            pending = {}
            for mode, (value, reference) in vectors(folder, tick).items():
                path = directory/f"{tick}_{mode}.npz"
                data = predict(value)
                # Overlap compression and scoring on CPU with the second inference pass.
                job = pool.submit(E.store, path, data, truth)
                pending[mode] = job, path, verify(reference)
            row = dict(tick=tick, Full=None, Sparse=None, Copy=copied)
            for mode, (job, path, expected) in pending.items():
                row[mode] = job.result()
                V.compare(path, expected)
            E.archive(folder/f"test_{tick}.json", row, False)
            print(folder.name, tick, "matched open forecasts and observed errors",
                  *pending, flush=True)


@torch.inference_mode()
def evaluate(out, vision, follow=False):
    torch.use_deterministic_algorithms(True)
    codec, net = E.initial(vision, "cuda")
    cases = {w: E.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = E.court_inputs(codec)
    verifier = V.folio_check.initial(vision).cuda()
    inputs = V.encode(verifier)
    truth = E.targets("right")[1]["correct"]
    copied = E.measure({w: (E.court.visible() if w == "Breakout" else E.base.visible(w))[:, -1]
                        for w in E.ROWS}, truth)

    def predict(vector):
        return E.forecast(codec, net, vector, cases, breakout)

    def verify(vector):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).cuda(),
                                            verifier.predictor.parameters())
        return V.regenerate(verifier, inputs)

    run(out, predict, verify, truth, copied, follow)


def recount(out):
    """Read each saved image on CPU using independent targets, glyphs and object detectors."""
    target, last = O.questions()
    copied = O.score(O.decode(last, target))

    def score(path):
        _, images = O.read(path)
        return O.score(O.decode(images, target))

    probes = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for arm in ARMS:
            directory = out/arm/"forecasts"
            wanted = {(t, "Full") for t in SAVES}
            if arm != "Dense":
                wanted.update((t, "Sparse") for t in SAVES if t > 0)
            files = {key: directory/f"{key[0]}_{key[1]}.npz" for key in sorted(wanted)}
            require(set(directory.glob("*.npz")) == set(files.values()), f"{arm} forecast files")
            require(set((out/arm).glob("test_*.json")) ==
                    {out/arm/f"test_{t}.json" for t in SAVES}, f"{arm} test files")
            jobs = {key: pool.submit(score, path) for key, path in files.items()}
            probes[arm] = {}
            for t in SAVES:
                sparse = jobs[t, "Sparse"].result() if (t, "Sparse") in jobs else None
                row = dict(tick=t, Full=jobs[t, "Full"].result(), Sparse=sparse, Copy=copied)
                saved = json.loads((out/arm/f"test_{t}.json").read_text())
                require(saved == row, f"Open recount mismatch for {arm} at tick {t}")
                probes[arm][str(t)] = row
            print("Independently recounted", arm, len(files), "forecast sets", flush=True)
    E.archive(out/"probes.json", probes, False)
    return probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vision", type=Path)
    mode.add_argument("--recount", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    if args.recount:
        if args.follow:
            parser.error("--follow applies only to inference")
        recount(args.out)
    else:
        evaluate(args.out, args.vision, args.follow)
