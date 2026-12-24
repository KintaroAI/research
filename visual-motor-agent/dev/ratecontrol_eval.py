"""Task 00419. Full predictions, an independent open recount and the vm-00403 prefix."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from priming_audit import require
from ratecontrol import ARMS, PILOT, SAVES, manifest
from salience import SAVES as PREFIX
from salience_eval import P1
import tencontest_eval as E
import tencontest_open as O
import tencontest_verify as V


def checkpoints(out, follow, arms=ARMS, saves=None):
    """Either trainer can finish a checkpoint while the other is still learning."""
    saves = SAVES if saves is None else saves
    pending = [(out/arm, t) for t in saves for arm in arms]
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


def vector(folder, tick, arms=ARMS, saves=None):
    """Both approaches use all weights at inference, regardless of the last write mask."""
    state = json.loads((folder/f"state_{tick}.json").read_text())
    saves = SAVES if saves is None else saves
    require(folder.name in arms and tick in saves and state["tick"] == tick
            and state["steps"] == max(0, tick-31), "Wrong open checkpoint clock")
    key = state["weights"]
    require(isinstance(key, str) and re.fullmatch("[0-9a-f]{64}", key), "Invalid weight key")
    if tick == 0:
        require(key == P1 and state["mask"] is None, "Expected unmodified P1")
    return E.weights(folder, key)


def run(out, predict, verify, truth, copied, follow=False, arms=ARMS, saves=None):
    with ThreadPoolExecutor(max_workers=1) as pool:
        for folder, tick in checkpoints(out, follow, arms, saves):
            path = folder/"forecasts"/f"{tick}_Full.npz"
            path.parent.mkdir(exist_ok=True)
            weights = vector(folder, tick, arms, saves)
            # Score and compress on CPU while the second model regenerates the same outputs.
            job = pool.submit(E.store, path, predict(weights), truth)
            expected = verify(weights)
            row = dict(tick=tick, Full=job.result(), Copy=copied)
            V.compare(path, expected)
            E.archive(folder/f"test_{tick}.json", row, False)
            print(folder.name, tick, "matched open forecasts and observed errors", flush=True)


@torch.inference_mode()
def evaluate(out, vision, follow=False, arms=ARMS, saves=None):
    torch.use_deterministic_algorithms(True)
    codec, net = E.initial(vision, "cuda")
    cases = {w: E.base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = E.court_inputs(codec)
    verifier = V.folio_check.initial(vision).cuda()
    inputs = V.encode(verifier)
    truth = E.targets("right")[1]["correct"]
    copied = E.measure({w: (E.court.visible() if w == "Breakout" else E.base.visible(w))[:, -1]
                        for w in E.ROWS}, truth)

    def predict(weights):
        return E.forecast(codec, net, weights, cases, breakout)

    def verify(weights):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                            verifier.predictor.parameters())
        return V.regenerate(verifier, inputs)

    run(out, predict, verify, truth, copied, follow, arms, saves)


def compare_pilot(pilot, files, tick, row, loss, images):
    """Authenticate both original files and compare arrays without relying on ZIP metadata."""
    def source(name):
        raw = (pilot/name).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == files[name], f"Changed pilot file {name}")
        return raw

    old = json.loads(source(f"Random/test_{tick}.json"))
    previous, reference = O.read(BytesIO(source(f"Random/forecasts/{tick}_Full.npz")))
    details = {}
    for world in O.SIZES:
        changed = int(np.count_nonzero(images[world] != reference[world]))
        require(changed == 0, f"Random tick {tick} {world} differs in {changed} pilot pixels")
        x, y = loss[world], previous[world]
        count = int(np.count_nonzero(x.view(np.uint32) != y.view(np.uint32)))
        delta = float(np.abs(x.astype(np.float64)-y).max())
        if count:
            print("Random", tick, world, count, "pilot losses differ, max absolute", delta,
                  flush=True)
        # Only the cross-device comparison of observed float32 MSE has any tolerance.
        require(delta <= 1e-7, f"Random tick {tick} {world} pilot loss difference {delta}")
        details[world] = dict(changed_losses=count, max_abs=delta)
    require(row == {k: old[k] for k in ("tick", "Full", "Copy")},
            f"Random tick {tick} pilot score mismatch")
    return details


def recount(out, pilot, compare=compare_pilot):
    """Recreate the targets and count all open hits independently from the saved pixels."""
    require(SAVES[:len(PREFIX)] == PREFIX, "Incomplete pilot schedule")
    files = manifest(pilot, PILOT)
    target, last = O.questions()
    copied = O.score(O.decode(last, target))

    def score(arm, tick, path):
        loss, images = O.read(path)
        decoded = O.decode(images, target)
        full = O.score(decoded)
        # Each age has the same 128 boards. Each board contributes 16 letter positions.
        ages = decoded["A"].reshape(7, 128).sum(1).tolist()
        require(sum(ages) == full["counts"]["A"]["hits"] and all(0 <= n <= 2048 for n in ages),
                f"Incorrect letter ages for {arm} at tick {tick}")
        row = dict(tick=tick, Full=full, Copy=copied)
        saved = json.loads((out/arm/f"test_{tick}.json").read_text())
        require(saved == row, f"Open recount mismatch for {arm} at tick {tick}")
        prefix = None
        if arm == "Random" and tick in PREFIX:
            prefix = compare(pilot, files, tick, row, loss, images)
        return row, ages, prefix

    probes, ages, checks = {}, {}, {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for arm in ARMS:
            folder = out/arm
            paths = {t: folder/"forecasts"/f"{t}_Full.npz" for t in SAVES}
            require(set((folder/"forecasts").glob("*.npz")) == set(paths.values()),
                    f"{arm} forecast files")
            require(set(folder.glob("test_*.json")) == {folder/f"test_{t}.json" for t in SAVES},
                    f"{arm} test files")
            jobs = {t: pool.submit(score, arm, t, path) for t, path in paths.items()}
            probes[arm], ages[arm] = {}, {}
            for t in SAVES:
                row, counts, prefix = jobs[t].result()
                probes[arm][str(t)] = row
                ages[arm][str(t)] = counts
                if prefix is not None:
                    checks[str(t)] = prefix
            print("Independently recounted", arm, len(paths), "full forecasts", flush=True)
    require(len(checks) == len(PREFIX), "Missing Random prefix forecasts")
    differences = sum(d["changed_losses"] for check in checks.values() for d in check.values())
    print("Compared Random pilot at", len(checks), "saves.",
          differences, "observed losses differ.", flush=True)
    E.archive(out/"open_prefix.json", checks, False)
    E.archive(out/"ages.json", ages, False)
    E.archive(out/"probes.json", probes, False)
    return probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vision", type=Path)
    mode.add_argument("--recount", action="store_true")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--pilot", type=Path)
    args = parser.parse_args()
    if args.recount:
        if args.follow or args.pilot is None:
            parser.error("--recount requires --pilot and excludes --follow")
        recount(args.out, args.pilot)
    else:
        if args.pilot is not None:
            parser.error("--pilot applies only to --recount")
        evaluate(args.out, args.vision, args.follow)
