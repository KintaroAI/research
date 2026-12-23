"""Task 00406. Score the ten cold predictors, the current pair and a fresh suffix choice."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

import assignment_eval as base
import cross_discs
from folio_eval import archive, decode
from folio_train import initial
import fourth_eval as court
from priming_audit import require
from shift_scores import targets
from stream_live import save
from veto_eval import court_inputs


MODELS, WIDTH = 10, 2699200
ROWS = {"A": 896, "Discs": 1024, "Breakout": 1024}
TOTALS = {"A": 14336, "food": 2048, "poison": 2048, "ball": 1005, "paddle": 1024}


def forecast(codec, net, vector, cases, breakout):
    """Keep the raw observed pixel MSE and the scored future image for each history."""
    data = base.candidate(codec, net, vector, cases)
    # Both motion worlds use the same +8 horizon and row layout.
    extra = base.candidate(codec, net, vector, {"Discs": breakout})
    data.update({k.replace("Discs", "Breakout"): v for k, v in extra.items()})
    result = {}
    for w, n in ROWS.items():
        loss = data[w+"_loss"][:, 1].copy()
        require(loss.shape == (n,) and loss.dtype == np.float32 and np.isfinite(loss).all()
                and (loss >= 0).all(), "Bad observed pixel error")
        result[w+"_loss"] = loss
        result[w+"_pixels"] = data[w+"_pixels"]
    return result


def measure(pixels, truth):
    """Count +7 glyphs and +8 object centers. A displaced detection is not a miss."""
    for w, n in ROWS.items():
        require(pixels[w].shape == (n, 64, 64) and pixels[w].dtype == np.uint8, "Bad image")
    cells = np.broadcast_to(np.arange(16), (7, 128, 16))
    answer = decode(pixels["A"].reshape(7, 128, 64, 64), cells)[0]
    require(answer.shape == truth.shape, "Bad letter grid")
    counts = {"A": dict(n=answer.size, hits=int((answer == truth).sum()))}
    for kind, row in cross_discs.read(np.arange(ROWS["Discs"]), pixels["Discs"]).items():
        counts[kind] = {k: int(v.sum()) for k, v in row.items()}
    counts.update(court.measure(pixels["Breakout"]))
    require({k: v["n"] for k, v in counts.items()} == TOTALS, "Changed open denominators")
    return dict(counts=counts, pct={k: 100*v["hits"]/v["n"] for k, v in counts.items()})


def store(path, data, truth):
    save(path, data)
    return measure({w: data[w+"_pixels"] for w in ROWS}, truth)


def pair_image(left, right):
    """Mean of two already rounded byte predictions, half-way ties to even."""
    return np.rint((left.astype(np.float32)+right)*0.5).astype(np.uint8)


def auto(images, truth):
    """Select per question on frames 17–24. Ties go to the lowest predictor ID."""
    pixels, choice = {}, {}
    for w, n in ROWS.items():
        loss = np.stack([data[w+"_loss"] for data in images])
        require(loss.shape == (MODELS, n) and loss.dtype == np.float32
                and np.isfinite(loss).all() and (loss >= 0).all(), "Bad suffix scores")
        ids = loss.argmin(0)
        choice[w] = np.bincount(ids, minlength=MODELS).tolist()
        pixels[w] = np.stack([data[w+"_pixels"] for data in images])[ids, np.arange(n)]
    return dict(**measure(pixels, truth), choice=choice)


def state(folder, tick, follow):
    path = folder/f"state_{tick}.json"
    # The trainer atomically publishes this marker after writing all weights.
    while follow and not path.exists():
        time.sleep(1)
    snapshot = json.loads(path.read_text())
    names, active = snapshot["weights"], snapshot["active"]
    require(len(names) == MODELS and all(re.fullmatch("[0-9a-f]{64}", key) for key in names),
            "Bad model fingerprints")
    require(active == [] if tick == 0 else
            len(active) == len(set(active)) == 2 and
            all(type(i) is int and 0 <= i < MODELS for i in active), "Bad active pair")
    return names, active


def weights(folder, key):
    vector = np.load(folder/"weights"/f"{key}.npy", allow_pickle=False)
    require(vector.shape == (WIDTH,) and vector.dtype == np.float32 and np.isfinite(vector).all()
            and hashlib.sha256(vector).hexdigest() == key, "Wrong parameter vector")
    return vector


def run(folder, ticks, predict, truth, copied, workers, follow):
    directory = folder/"forecasts"
    directory.mkdir(parents=True, exist_ok=True)
    cache = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for tick in ticks:
            names, active = state(folder, tick, follow)
            # Only retain images of current models. Reuse unchanged models across saves.
            cache = {k: cache[k] for k in names if k in cache}
            for key in names:
                if key not in cache:
                    data = predict(weights(folder, key))
                    cache[key] = data, pool.submit(store, directory/f"{key}.npz", data, truth)
            images = [cache[k][0] for k in names]
            routed = pool.submit(auto, images, truth)
            pair = None
            if active:
                a, b = (images[i] for i in active)
                pair = measure({w: pair_image(a[w+"_pixels"], b[w+"_pixels"]) for w in ROWS},
                               truth)
            forced = [cache[k][1].result() for k in names]
            # Best is a label-informed diagnostic, independently per skill.
            best = {k: int(np.argmax([x["counts"][k]["hits"] for x in forced])) for k in TOTALS}
            row = dict(tick=tick, active=active, forced=forced, Copy=copied, Pair=pair,
                       Auto=routed.result(), Best=best)
            archive(folder/f"test_{tick}.json", row, False)
            print(folder.name, tick, active, "Auto", row["Auto"]["pct"], flush=True)


@torch.inference_mode()
def evaluate(out, vision, workers=8, follow=False):
    from tencontest import SAVES

    require(workers > 0, "Expected positive workers")
    torch.use_deterministic_algorithms(True)
    codec, net = initial(vision, "cuda")
    cases = {w: base.inputs(codec, w) for w in ("A", "Discs")}
    breakout = court_inputs(codec)
    truth = targets("right")[1]["correct"]
    copied = measure({w: (court.visible() if w == "Breakout" else base.visible(w))[:, -1]
                      for w in ROWS}, truth)

    def predict(vector):
        return forecast(codec, net, vector, cases, breakout)

    run(out/"Cold", SAVES, predict, truth, copied, workers, follow)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--follow", action="store_true")
    evaluate(**vars(parser.parse_args()))
