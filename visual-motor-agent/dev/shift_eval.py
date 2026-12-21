"""Tasks 00241–243. Score frozen pages in both directions without teacher forcing."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from folio_train import initial
from shift_data import AGE, EXAMPLES, OPEN, exam
from shift_train import M, Symbols, inputs, checkpoint


@torch.inference_mode()
def forecasts(codec, predictor, mode, boards, device="cuda"):
    ticks = 8 if predictor is None else 24
    rows = len(OPEN)*EXAMPLES
    if boards.shape != (AGE, rows, ticks, 16):
        raise ValueError("Wrong observation length or exam")
    result = dict(pixels=np.empty((AGE, rows, 8, 64, 64), np.uint8))
    if mode == "Symbols":
        result["direct"] = np.empty((AGE, rows, 8, 16), np.int64)
    for p in range(AGE):
        for i in range(0, rows, 64):
            span = slice(i, i+64)
            z = codec.codes(inputs(mode, boards[p, span], device))
            if predictor is not None:
                z = z[:, -1:]+predictor.ahead_block(z)
            if mode == "Symbols":
                result["direct"][p, span] = codec.scores(z).argmax(-1).cpu().numpy()
            rendered = codec.paint(z)
            if not rendered.isfinite().all():
                raise ValueError("Invalid frames")
            result["pixels"][p, span] = (rendered*255).round().clamp_(0, 255).byte().cpu().numpy()
    return result


def store(path, data, verify):
    if verify or path.exists():
        with np.load(path, allow_pickle=False) as ref:
            if set(ref.files) != set(data):
                raise ValueError("Missing forecast fields")
            for k, x in data.items():
                np.testing.assert_array_equal(x, ref[k], strict=True)
    else:
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    print(path.name, "matched" if verify else "recorded", flush=True)


def evaluate(out, vision, verify):
    folder = out/"Run"
    info = json.loads((folder/"info.json").read_text())
    mode = info["mode"]
    codec, predictor = initial(vision, "cuda")
    if mode == "Symbols":
        codec = Symbols("cuda")
    for direction in info["tests"]:
        data = exam(direction)
        store(folder/f"{direction}_optical.npz",
              forecasts(codec, None, mode, data["future"]), verify)
        for tick in info["saves"]:
            state = checkpoint(folder, tick, mode)
            M.bind(state["weights"].cuda(), predictor.parameters())
            store(folder/f"{direction}_forecast_{tick}.npz",
                  forecasts(codec, predictor, mode, data["history"]), verify)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vision", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
