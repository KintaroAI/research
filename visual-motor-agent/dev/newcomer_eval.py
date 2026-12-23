"""Task 00415. Open +7/+8 probes. Check every forecast with a second inference path."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from newcomer import MANIFEST, NAMES, SAVES
from priming_audit import require
import tencontest_eval as E
import tencontest_verify as V


def choose(images, size=len(NAMES)):
    selected, choices = {}, {}
    for w, n in E.ROWS.items():
        errors = np.stack([q[w+"_loss"] for q in images])
        require(errors.shape == (size, n) and np.isfinite(errors).all(), "Wrong scores")
        ids = errors.argmin(0)
        selected[w] = np.stack([q[w+"_pixels"] for q in images])[ids, np.arange(n)]
        choices[w] = np.bincount(ids, minlength=size).tolist()
    return selected, choices


def compare_parent(root, key, data):
    raw = (root/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "Wrong archive")
    rel = f"Cold/forecasts/{key}.npz"
    with (root/rel).open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(f"{digest}  {rel}" in raw.decode().splitlines(), "Changed parent")
    V.compare(root/rel, data)


@torch.inference_mode()
def run(out, vision, bank, follow=False, *, names=NAMES, saves=SAVES):
    torch.use_deterministic_algorithms(True)
    folder = out/"Mixed"
    forecasts = folder/"forecasts"
    forecasts.mkdir(exist_ok=True)
    truth = E.targets("right")[1]["correct"]
    codec, net = E.initial(vision, "cuda")
    cases = {w: E.base.inputs(codec, w) for w in ("A", "Discs")}
    court = E.court_inputs(codec)
    copy = E.measure({w: (E.court.visible() if w == "Breakout" else E.base.visible(w))[:, -1]
                      for w in E.ROWS}, truth)
    verifier = V.folio_check.initial(vision).cuda()
    inputs = V.encode(verifier)
    seen, cache = set(), {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for tick in saves:
            path = folder/f"state_{tick}.json"
            if follow:
                V.wait_for(path)
            row = json.loads(path.read_text())
            keys, active = row["weights"], row["active"]
            require(len(keys) == len(names) and (not tick or len(set(active)) == 2), "Bad state")
            cache = {k: cache[k] for k in keys if k in cache}
            pending = {}
            for i, key in enumerate(keys):
                if key in cache:
                    continue
                vector = E.weights(folder, key)
                data = E.forecast(codec, net, vector, cases, court)
                if tick == 0 and bank is not None and i < 4:
                    compare_parent(bank, key, data)
                dest = forecasts/f"{key}.npz"
                cache[key] = data, pool.submit(E.store, dest, data, truth)
                torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).cuda(),
                                                    verifier.predictor.parameters())
                pending[key] = V.regenerate(verifier, inputs)
            images = [cache[k][0] for k in keys]
            pixels, choices = choose(images, len(names))
            auto = pool.submit(E.measure, pixels, truth)
            pair = None
            if tick:
                a, b = (images[j] for j in active)
                pair = E.measure({w: E.pair_image(a[w+"_pixels"], b[w+"_pixels"])
                                  for w in E.ROWS}, truth)
            forced = [cache[k][1].result() for k in keys]
            for key, expected in pending.items():
                V.compare(forecasts/f"{key}.npz", expected)
                seen.add(key)
            best = {k: int(np.argmax([r["counts"][k]["hits"] for r in forced])) for k in E.TOTALS}
            result = dict(tick=tick, active=active, forced=forced, Copy=copy, Pair=pair,
                          Auto=dict(**auto.result(), choice=choices), Best=best)
            E.archive(folder/f"test_{tick}.json", result, False)
            print(tick, "matched open forecasts and suffix errors", len(seen), flush=True)
    require(seen == {p.stem for p in forecasts.glob("*.npz")}, "Extra forecasts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("out", "vision", "bank"):
        parser.add_argument("--"+field, type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    run(**vars(parser.parse_args()))
