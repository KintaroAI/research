"""Task 00240. Frozen copies of the same network forecast one eight-frame block."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from folio_data import SAVES
from folio_eval import archive
from folio_train import restore
from held_data import ARM, HOLD, exam
import shared_vision


@torch.inference_mode()
def pixels(codec, video, predictor=None):
    """Prediction receives exactly the past. Reconstruction receives the true future."""
    if video.shape[1:] != (8 if predictor is None else 24, 64, 64) or video.dtype != torch.uint8:
        raise ValueError("Unexpected video")
    z = codec.codes(video)
    if predictor is not None:
        z = z[:, -1:] + predictor.ahead_block(z)
    result = codec.paint(z)
    if result.shape != (len(video), 8, 64, 64) or not result.isfinite().all():
        raise ValueError("Unexpected reconstruction")
    return (result*255.).round().clamp_(0, 255).byte()


def evaluate(out, corpus, vision, verify=False, optical_only=False, device="cuda"):
    folder = out / ARM
    folder.mkdir(exist_ok=True, parents=True)
    data = exam(corpus)
    hashes = {k+"_sha256": hashlib.sha256(data[k]).hexdigest() for k in ("history", "future")}
    archive(folder / "exam.json", hashes, verify)
    if not optical_only:
        info = json.loads((folder/"info.json").read_text())
        if info["history_sha256"] != hashes["history_sha256"] or info["hold"] != HOLD:
            raise ValueError("Unexpected training registration")

    def save(name, video, codec, predictor=None):
        images = np.empty((HOLD, 512, 8, 64, 64), dtype=np.uint8)
        for age, frames in enumerate(video):
            for i in range(0, 512, 64):
                x = torch.from_numpy(frames[i:i+64]).to(device)
                images[age, i:i+64] = pixels(codec, x, predictor).cpu().numpy()
        archive(folder/f"{name}.npy", images, verify)
        print(name, images.shape, hashlib.sha256(images).hexdigest(), flush=True)

    save("optical", data["future"], shared_vision.load(device, folder=vision))
    if not optical_only:
        for tick in SAVES:
            save(f"forecast_{tick}", data["history"], *restore(out, ARM, tick, vision, device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "corpus"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--optical-only", action="store_true")
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
