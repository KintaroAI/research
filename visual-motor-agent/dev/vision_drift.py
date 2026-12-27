"""vm-00482. Fixed transformer, independently selectable input and output vision."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import boardvision_eval as board
import cross_data
import cross_discs
import folio_eval
import folio_train
import shared_vision
import shift_scores
import shift_train

TICKS = (500, 3000, 20000)
PROBES = (1001, 3001, 3002, 3003)
ROOT = "exp_00241/Run"
SOURCES = {
    "exp_00222/vision_80000.pt": shared_vision.SHA256,
    f"{ROOT}/960000.pt": "c1634f3bd196a34d5717ea611358c17bd5c6ae3bb44dc6aaa501aafb2a560581",
    f"{ROOT}/A_forecast_960000.npz": "ec1bd47a38ebd3b068b62f90864ff1570db35dfbafa4c93e84f87f280cfa9b26",
    f"{ROOT}/A_optical.npz": "5269f5e82e5cd850638ca79bb16cea846957e1b40bb65794acde79429e862694",
    f"{ROOT}/Discs_forecast_960000.npz": "ebf5eeb5f49ff63ceb852d474aead9a6366611fb4ed306912c30ee6e0c37888f",
    f"{ROOT}/Discs_optical.npz": "36aab00aa51ba1e1704eeb5eec6a48cd7a461919c24b1d01aaacfc6bb66f599c",
    "exp_00437/Clean/vision_500.pt": "53fc3c0beb561a5774106c25413c258da9725b5c856f504f78c09cc46f30c65c",
    "exp_00437/Clean/vision_3000.pt": "c18ca086e68e23501ab4fe89ba78fec6e58131239c6d1effbf78cd55468002fd",
    "exp_00437/Clean/vision_20000.pt": "6f02e0a611ffa436162e65fbd7acc7fbf7794a9bbf8493afdbcb86ddc136873e",
}
KINDS = ("forecast", "optical", "still")
ARMS = {"Original": (0, 0)}
for step in TICKS:
    ARMS.update({f"Encoder{step}": (step, 0), f"Decoder{step}": (0, step), f"Both{step}": (step, step)})


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sources(data):
    for filename, expected in SOURCES.items():
        require(digest((data/filename).read_bytes()) == expected, f"Wrong input {filename}")


def observations():
    require(tuple(cross_discs.OPEN) == PROBES and tuple(cross_data.S.OPEN) == PROBES, "Unexpected probe")
    sample = cross_data.exam("A")
    np.testing.assert_array_equal(sample["recordings"], np.repeat(PROBES, 32))
    letters = tuple(cross_data.render(sample[k]).reshape(-1, n, 64, 64)
                    for k, n in (("history", 24), ("future", 8)))
    return dict(A=letters, Discs=cross_discs.cases())


def examples(world):
    # First row of each recording. Age zero for the letter pages.
    return np.arange(4)*(32 if world == "A" else 256)


def endpoint(world):
    return 6 if world == "A" else 7


@torch.inference_mode()
def outputs(enc, pred, history, future, device):
    """Produce forecasts and the still baseline before encoding any future clip."""
    require(len(history) == len(future) and history.shape[1:] == (24,64,64)
            and future.shape[1:] == (8,64,64), "Wrong clip lengths")
    require(history.dtype == future.dtype == np.uint8, "Expected grayscale bytes")
    forecasts, latest, optical = [], [], []
    for batch in torch.from_numpy(history).split(64):
        z = enc.codes(batch.to(device))
        require(z.shape[1:] == (6,64,4,4), "Wrong observation codes")
        latest.append(z[:, -1:])
        forecasts.append(z[:, -1:] + pred.ahead_block(z))
    for batch in torch.from_numpy(future).split(64):
        optical.append(enc.codes(batch.to(device)))
    return dict(forecast=forecasts, optical=optical, still=latest)


@torch.inference_mode()
def decode(dec, codes):
    images = []
    for z in codes:
        value = dec.paint(z)
        require(torch.isfinite(value).all().item(), "Nonfinite frame")
        images.append((value*255).round().clamp(0,255).byte().cpu().numpy())
    return np.concatenate(images)


def glyph_read(images):
    n = len(images)
    ids, clear = folio_eval.decode(images[:, None], np.broadcast_to(np.arange(16), (n,1,16)))
    return ids[:, 0], clear[:, 0]


def parity(world, expected, actual):
    require(expected.shape == actual.shape and expected.dtype == actual.dtype == np.uint8,
            "Different reference shape")
    delta = np.abs(expected.astype(np.int16) - actual)
    require(delta.max() <= 1, f"Original {world} pixels moved by more than one gray level")
    if world == "A":
        truth = shift_scores.GLYPHS[cross_data.exam("A")["future"][:, :, 6]].reshape(-1,16)
        def hits(image):
            return (glyph_read(image)[0] == truth).sum()
        count = truth.size
    else:
        def hits(image):
            return cross_discs.read(np.arange(1024), image)["food"]["hits"].sum()
        count = 2048
    ref, result = int(hits(expected)), int(hits(actual))
    require(abs(result-ref)*1000 <= count, f"Original {world} hits do not match")
    return dict(reference=ref, current=result, total=count, differing=int((delta != 0).sum()),
                max_difference=int(delta.max()))


def render_arm(world, name, outputs_by_kind, dec, path, original):
    result, panels, checks = {}, {}, {}
    for kind in KINDS:
        frames = decode(dec, outputs_by_kind[kind])
        target = -1 if kind == "still" else endpoint(world)
        result[kind] = frames[:, target].copy()
        if kind != "still":
            panels[kind] = frames[examples(world)]
            if name == "Original":
                key = "forecast_960000" if kind == "forecast" else kind
                with np.load(original/f"{world}_{key}.npz") as f:
                    expected = f["pixels"].reshape(-1,8,64,64)[:, target]
                checks[kind] = parity(world, expected, result[kind])
    with (path/f"{world}_{name}.npz").open("xb") as handle:
        np.savez(handle, **result, **{k+"_samples": v for k, v in panels.items()})
    return checks


def run(out, data, device="cuda"):
    torch.use_deterministic_algorithms(True)
    sources(data)
    out.mkdir(parents=True, exist_ok=True)
    path = out/"pixels"
    path.mkdir()
    obs = observations()
    print("Open cases generated", flush=True)
    ref, predictor = folio_train.initial(data/"exp_00222", device)
    weights = shift_train.checkpoint(data/ROOT, 960000, "Pixels")["weights"]
    shift_train.M.bind(weights.to(device), predictor.parameters())
    before = weights.clone()
    require(not predictor.training and all(not p.requires_grad for p in predictor.parameters()),
            "Predictor is live")
    codes = {k: outputs(ref, predictor, *pair, device) for k, pair in obs.items()}
    checks, panels = {}, {}
    for world, (history, future) in obs.items():
        checks[world] = render_arm(world, "Original", codes[world], ref, path, data/ROOT)
        print("Original parity", world, checks[world], flush=True)
        panels[world+"_history"] = history[examples(world)]
        panels[world+"_future"] = future[examples(world)]
    with (path/"examples.npz").open("xb") as handle:
        np.savez(handle, **panels)
    for step in TICKS:
        new = board.load(data/"exp_00437", "Clean", step, device)
        require(ref.cfg == new.cfg and not new.training, "Incompatible visual weights")
        for world, pair in obs.items():
            shifted = outputs(new, predictor, *pair, device)
            for name, (eye, hand) in ARMS.items():
                if max(eye, hand) == step:
                    render_arm(world, name, shifted if eye else codes[world], new if hand else ref,
                               path, data/ROOT)
        print("Rendered all swaps at", step, flush=True)
    flat = shift_train.M.flat(predictor.parameters()).detach().cpu()
    torch.testing.assert_close(flat, before, rtol=0, atol=0)
    write(out/"config.json", dict(inputs=SOURCES, original=checks, arms=ARMS, probes=PROBES,
                                   predictor_sha256=digest(before.numpy()), torch=str(torch.__version__),
                                   device=torch.cuda.get_device_name() if device == "cuda" else device,
                                   numpy=np.__version__))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "data"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    return args.out, args.data


if __name__ == "__main__":
    run(*arguments())
