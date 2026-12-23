"""Task 00408. Use observed suffix errors to combine frozen vm-00391 forecasts."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import torch

from folio_check import initial, require
from tencontest_eval import weights
from tencontest_verify import compare, encode


TICKS = tuple(range(850000, 1000001, 30000))
WORLDS = ("A", "Discs", "Breakout")
METHODS = ("Whole", "Mean", "Global", "Hard", "Soft", "Coarse", "Latent", "All")
EPS = 1e-6
BANK_SHA = "6a30d8a509764461c58a7b46152ebaf5625e367fd1944a00c48b3bce3cf78ec7"


def source(bank):
    """Authenticate the manifest and exactly the files used here, allowing a partial mirror."""
    manifest = (bank/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == BANK_SHA, "Wrong vm-00391 manifest")
    hashes = {name: digest for digest, name in
              (row.split("  ", 1) for row in manifest.decode().splitlines())}

    def checked(relative):
        path = bank/"Cold"/relative
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        require(digest == hashes.get("Cold/"+relative), f"Changed vm-00391 file {relative}")
        return path

    states = {}
    for tick in TICKS:
        keys = json.loads(checked(f"state_{tick}.json").read_text())["weights"]
        require(len(keys) == len(set(keys)) == 10, "Expected ten different Transformers")
        for key in keys:
            require(re.fullmatch("[a-f0-9]{64}", key), "Wrong parameter hash")
            checked(f"weights/{key}.npy")
            checked(f"forecasts/{key}.npz")
        test = json.loads(checked(f"test_{tick}.json").read_text())
        require(test["tick"] == tick, "Wrong Auto reference")
        states[tick] = keys, test["Auto"]["choice"]
    return states


def evidence(predicted, observed):
    """Both means cover the same eight frames, with gray values scaled to [0, 1]."""
    require(predicted.shape == observed.shape == (len(predicted), 8, 64, 64), "Bad suffix")
    err = (predicted-observed).square()
    # Axes: history, time, tile row, pixel row, tile column, pixel column.
    local = err.reshape(len(err), 8, 8, 8, 8, 8).mean((1, 3, 5))
    return err.mean((1, 2, 3)), local


def inverse(a, b):
    """Coefficient of the second candidate after normalizing inverse errors."""
    first, second = a+EPS, b+EPS
    return first/(first+second)


def pool(maps):
    """Adjacent 2×2 groups of patches, in row-major order."""
    horizontal = maps[..., ::2]+maps[..., 1::2]
    return (horizontal[..., ::2, :]+horizontal[..., 1::2, :])*.25


def selection(loss, local):
    """Only observed errors enter selection. Store zero-based IDs, not pair positions."""
    n = len(loss)
    require(loss.shape == (n, 10) and local.shape == (n, 10, 8, 8)
            and loss.dtype == local.dtype == torch.float32, "Bad loss dimensions")
    require(((loss >= 0) & (loss <= 1)).all() and ((local >= 0) & (local <= 1)).all(),
            "Invalid observed errors")
    ids = torch.argsort(loss, dim=1, stable=True)[:, :2].contiguous()
    rows = torch.arange(n, device=loss.device)[:, None]
    a, b = local[rows, ids].unbind(1)
    left, right = ids.byte().unbind(1)

    def choose(x, y):
        return torch.where(y < x, right[:, None, None], left[:, None, None])

    return dict(ids=ids.byte(), hard=choose(a, b), coarse=choose(pool(a), pool(b)),
                all=local.argmin(dim=1).byte(), soft=inverse(a, b),
                global_weight=inverse(*loss[rows, ids].unbind(1)))


def expand(maps):
    """Broadcast a square patch map over the full eight-frame block."""
    side = 64//maps.shape[-1]
    return maps.repeat_interleave(side, -2).repeat_interleave(side, -1)[:, None]


def compose(model, images, codes, maps):
    """Choose or blend the raw images, except for Latent which mixes before decoding."""
    n = len(images)
    require(images.shape == (n, 10, 8, 64, 64) and codes.shape == (n, 10, 2, 64, 4, 4),
            "Bad future tensor layout")
    ids = maps["ids"].long()
    rows = torch.arange(n, device=images.device)[:, None]
    pair, grids = images[rows, ids], codes[rows, ids]
    left, right = pair.unbind(1)
    runner = ids[:, 1, None, None]
    coarse = maps["coarse"] == runner

    def blend(w):
        return left*(1-w)+right*w

    mixed = torch.where(coarse[:, None, None], grids[:, 1], grids[:, 0])
    all_ids = expand(maps["all"]).long().expand(-1, 8, -1, -1)
    result = dict(Whole=left, Mean=(left+right)*.5,
                  Global=blend(maps["global_weight"][:, None, None, None]),
                  Hard=torch.where(expand(maps["hard"] == runner), right, left),
                  Soft=blend(expand(maps["soft"])),
                  Coarse=torch.where(expand(coarse), right, left),
                  Latent=model.paint(mixed),
                  All=images.gather(1, all_ids[:, None])[:, 0])
    return result, pair, grids


def pixels(x):
    return (x*255).round().clamp(0, 255).byte()


def predict(model, vectors, full, observed, horizon):
    """Each row is one 24-frame open history. The horizon affects only the saved slice."""
    prefix = full[:, :4].contiguous()
    costs, maps, future, grids = [], [], [], []
    for vector in vectors:
        torch.nn.utils.vector_to_parameters(vector, model.predictor.parameters())
        guess = model.paint(prefix[:, 3:]+model.predictor.ahead_block(prefix))
        loss, local = evidence(guess, observed)
        costs.append(loss)
        maps.append(local)
        code = full[:, 5:]+model.predictor.ahead_block(full)
        grids.append(code)
        future.append(model.paint(code))
    loss, local = torch.stack(costs, 1), torch.stack(maps, 1)
    images, codes = torch.stack(future, 1), torch.stack(grids, 1)
    routing = selection(loss, local)
    result, pair, selected = compose(model, images, codes, routing)
    require(torch.isfinite(images).all() and torch.isfinite(codes).all()
            and torch.isfinite(result["Latent"]).all(), "Nonfinite forecast")
    data = {key: pixels(result[key][:, horizon]) for key in METHODS}
    data.update(loss=loss, local=local, pair=pair[:, :, horizon], codes=selected, **routing)
    return {k: x.cpu().numpy() for k, x in data.items()}, pixels(images[:, :, horizon]).cpu().numpy()


@torch.inference_mode()
def run(out, bank, vision):
    torch.use_deterministic_algorithms(True)
    states = source(bank)
    folder = bank/"Cold"
    model = initial(vision).cuda()
    inputs = encode(model)  # vm-00391 histories, original batches of 64 and prefix isolation check
    dest = out/"pred"
    dest.mkdir(parents=True, exist_ok=False)
    for tick, (keys, usage) in states.items():
        vectors = [torch.from_numpy(weights(folder, key)).cuda() for key in keys]
        files, checks = {}, [{} for _ in keys]
        for w in WORLDS:
            parts, saved = zip(*(predict(model, vectors, full, observed, 6 if w == "A" else 7)
                                 for full, observed in inputs[w]), strict=True)
            data = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
            original = np.concatenate(saved)
            for i, check in enumerate(checks):
                check[w+"_pixels"] = original[:, i]
                check[w+"_loss"] = data["loss"][:, i]
            winners = data["ids"][:, 0]
            require(np.bincount(winners, minlength=10).tolist() == usage[w], "Auto counts changed")
            require(np.array_equal(data["Whole"], original[np.arange(len(winners)), winners]),
                    "Whole did not use the first candidate")
            files[w] = data
        for key, check in zip(keys, checks, strict=True):
            compare(folder/"forecasts"/f"{key}.npz", check)
        for w, data in files.items():
            path = dest/f"{tick}_{w}.npz"
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **data)
            tmp.replace(path)
        print(tick, "matched all ten vm-00391 suffix errors and forecasts, saved", *WORLDS, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "bank", "vision"):
        parser.add_argument("--"+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
