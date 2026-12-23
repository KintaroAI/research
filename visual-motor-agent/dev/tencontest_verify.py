"""Task 00406. Regenerate every saved pixel prediction and observed suffix MSE on CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

import cross_check
import folio_check
import fourth_check
import shift_check
from tencontest_check import MODELS, SAVES, WIDTH, require


def histories():
    """Independently reconstruct just the 24 observed frames of each open question."""
    pages = cross_check.letters("A")[0].reshape(896, 24, 16)
    yield "A", shift_check.pixels(pages)
    recordings = []
    for exam in cross_check.recordings():
        e, t = exam.regular()
        recordings.append(exam.frames[e[:, None], t[:, None]+np.arange(-23, 1)])
    yield "Discs", np.concatenate(recordings)
    yield "Breakout", fourth_check.open_cases()[0]


def encode(model):
    result = {}
    for world, frames in histories():
        size = 896 if world == "A" else 1024
        require(frames.shape == (size, 24, 64, 64) and frames.dtype == np.uint8, "Wrong inputs")
        result[world] = []
        # Match the original convolution batch size for bitwise comparisons.
        for part in torch.from_numpy(frames).split(64):
            x = part.cuda()
            latent = model.codes(x)
            altered = x.clone()
            altered[:, 16:] = 255-x[:, 16:]
            require(torch.equal(model.codes(altered)[:, :4], latent[:, :4]),
                    "Suffix influenced prefix codes")
            result[world].append((latent, x[:, 16:].float()/255))
    return result


def regenerate(model, inputs):
    arrays = {}
    for world, batches in inputs.items():
        observed, future = [], []
        for full, target in batches:
            prefix = full[:, :4].contiguous()
            guess = model.paint(prefix[:, 3:] + model.predictor.ahead_block(prefix))
            observed.append((guess-target).square().mean(dim=(1, 2, 3)))
            prediction = model.paint(full[:, 5:] + model.predictor.ahead_block(full))
            future.append(prediction[:, 6 if world == "A" else 7])
        images = torch.cat(future)
        loss = torch.cat(observed).cpu().numpy()
        require(np.isfinite(loss).all() and torch.isfinite(images).all().item(), "Nonfinite output")
        arrays[world+"_loss"] = loss
        arrays[world+"_pixels"] = (255*images).round().clip(0, 255).byte().cpu().numpy()
    return arrays


def compare(path, expected):
    with np.load(path, allow_pickle=False) as archive:
        require(set(archive) == set(expected), f"Wrong fields in {path}")
        for key, value in expected.items():
            raw = archive[key]
            require(raw.dtype == value.dtype and np.array_equal(raw, value),
                    f"Forecast mismatch in {path} {key}")


def wait_for(path, timeout=7200):
    deadline = time.monotonic()+timeout
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Still waiting for {path}")
        time.sleep(1)


def check(folder, calculate, follow):
    seen = set()
    for tick in SAVES:
        marker = folder/f"test_{tick}.json"
        if follow:
            wait_for(marker)
        require(marker.is_file(), f"Missing {marker}")
        keys = json.loads((folder/f"state_{tick}.json").read_text())["weights"]
        require(len(keys) == MODELS, "Wrong predictor count")
        previous = len(seen)
        for key in keys:
            require(re.fullmatch("[0-9a-f]{64}", key), "Bad hash")
            if key not in seen:
                vector = np.load(folder/"weights"/f"{key}.npy", allow_pickle=False)
                require(vector.dtype == np.float32 and vector.shape == (WIDTH,)
                        and np.isfinite(vector).all() and hashlib.sha256(vector).hexdigest() == key,
                        f"Invalid parameters for {key}")
                compare(folder/"forecasts"/f"{key}.npz", calculate(vector))
                seen.add(key)
        print("Matched open forecasts and MSE at", tick, "new", len(seen)-previous,
              "distinct so far", len(seen), flush=True)
    require({p.stem for p in (folder/"forecasts").glob("*.npz")} == seen,
            "Unexpected forecast inventory")


@torch.inference_mode()
def verify(out, vision, follow=False):
    torch.use_deterministic_algorithms(True)
    model = folio_check.initial(vision).cuda()
    inputs = encode(model)

    def calculate(vector):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(vector).cuda(),
                                            model.predictor.parameters())
        return regenerate(model, inputs)

    check(out/"Cold", calculate, follow)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    verify(**vars(parser.parse_args()))
