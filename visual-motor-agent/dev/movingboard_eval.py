"""Task 00459. Run frozen vision on four distinct game frames without temporal pooling."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from boardvision_scores import THRESHOLD
from cmdtexture import N, SAVES, SIGMAS
from correction_model import check_base
from cursor_check import array, require
from stream_live import save
from twopass_eval import load_checkpoint
import visionloop as feedback


ARMS = ("Static", "Moving")
DISPLAYS = ("Off", "Speckled")
MASKS = ("exact", "cursor", "goal", "block", "tied", "winner", "bright", "command_tie")


class MovingReadout(feedback.Readout):
    """Object masks use the post-action state of each frame. Off has action -1."""
    def __init__(self, target, starts, actions):
        super().__init__(target, starts[:, 1, :3], actions)
        cells = torch.arange(36, device=target.device)
        present = starts[:, 1:, :, None] == cells
        self.layout = (present[:, :, 0], present[:, :, 1], present[:, :, 2:].any(2))
        self.bits = torch.tensor([1 << j for j in range(8)], device=target.device, dtype=torch.int32)

    def measure(self, image, previous, older):
        n = len(image)
        board = image[..., 16:, 8:56]
        cells = board.reshape(n, 4, 6, 8, 6, 8).transpose(3, 4)[..., 1:, 1:]
        costs = self.offset-2*(cells.reshape(n, 4, 36, 49).float() @ self.book.T)
        minimum, label = costs.min(-1)
        tied = ((costs == minimum.unsqueeze(-1)).sum(-1) > 1).any(-1)
        masks = ((label == 1) | (label == 3), (label == 2) | (label == 3), label == 4)
        good = [(m == t).all(-1) & ~tied for m, t in zip(masks, self.layout, strict=True)]
        exact = good[0] & good[1] & good[2]

        squares = image[:, :, 4:12, 8:56].unfold(-1, 8, 10)
        totals = squares.sum((2, 4), dtype=torch.int32)
        peak, chosen = totals.max(-1)
        unique = (totals == peak[..., None]).sum(-1) == 1
        bright = peak >= THRESHOLD*64
        lit = self.actions >= 0
        winner = lit & unique & (chosen == self.actions)
        # The shared CUDA loop stores five byte columns. Fit our eight four-bit
        # masks into the first four columns and expand to public arrays on CPU.
        flags = torch.stack((exact, *good, tied, winner, bright, lit & ~unique), dim=1)
        packed = (flags.reshape(n, 4, 8)*self.bits).sum(-1, dtype=torch.int32)

        def total(x):
            return x.sum((1, 2, 3), dtype=torch.int32)

        delta = (image-self.target).abs()
        shift = (image-previous.short()).abs()
        change = total(shift)
        cycle = (change > 0) & (image == older).flatten(1).all(1)
        return torch.stack([*packed.unbind(1), tied.sum(1, dtype=torch.int32), winner.all(1),
                            (~lit & bright).any(1), (lit & ~bright).any(1), cycle,
                            total(delta), total(delta[..., 16:, 8:56]),
                            change, total(shift[..., 16:, 8:56])], 1)


def unpack(trace):
    """Restore all 13 legacy fields plus one boolean per frame in each of MASKS."""
    packed = np.stack([trace[k] for k in feedback.COUNTS[:4]], axis=-1)
    bits = np.unpackbits(packed, axis=-1, bitorder="little").reshape(*packed.shape[:2], len(MASKS), 4)
    result = dict(trace)
    for i, key in enumerate(MASKS):
        result[key] = bits[:, :, i].astype(bool)
    for key in MASKS[:5]:
        result[key+"_frames"] = result[key].sum(-1, dtype=np.uint8)
    require(np.array_equal(trace["tied_frames"], result["tied_frames"]), "Corrupted frame masks")
    return result


def repeat(model, data, display, sigma, device, saves=SAVES, capture=True):
    target = data[display+"_0"]
    source = data[f"{display}_{sigma}"]
    actions = data["actions"] if display == "Speckled" else np.full_like(data["actions"], -1)
    snapshots, records = [], []
    for lo in range(0, len(target), 64):
        batch = slice(lo, lo+64)
        reader = MovingReadout(*(torch.from_numpy(x[batch]).to(device)
                                 for x in (target, data["starts"], actions)))
        images = torch.from_numpy(source[batch]).to(device)
        frames, packed = feedback.loop(model, images, reader, saves=saves, capture=capture)
        snapshots.append(frames)
        records.append(unpack(packed))
    return ({k: np.concatenate([p[k] for p in snapshots]) for k in saves},
            {k: np.concatenate([r[k] for r in records], axis=1) for k in records[0]})


def samples(out):
    with np.load(out/"samples.npz", allow_pickle=False) as f:
        data = dict(f)
    array(data["starts"], (N, 5, 12), np.int16, "five states")
    array(data["counts"], (N,), np.uint8, "counts")
    actions = array(data["actions"], (N, 4), np.int8, "actions")
    require(actions.min() >= 0 and actions.max() < 5, "Invalid actions")
    for name in DISPLAYS:
        for sigma in SIGMAS:
            array(data[f"{name}_{sigma}"], (N, 4, 64, 64), np.uint8, "probe images")
    return data


@torch.inference_mode()
def evaluate(out, arm, weights):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = samples(out)
    require(weights.name == "vision_40000.pt", "Expected the 40k checkpoint")
    name = torch.load(weights, map_location="cpu", weights_only=True)["arm"]
    require(name in (("Ten", "Noisy") if arm == "Static" else ("Moving",)), "Wrong training arm")
    model = load_checkpoint(weights.parent, name, 40000, "cuda")
    frozen = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    folder = out/arm
    (folder/"frames").mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for display in DISPLAYS:
            for sigma in SIGMAS:
                key = f"{display}_{sigma}"
                print("Starting", arm, name, key, flush=True)
                frames, trace = repeat(model, data, display, sigma, "cuda")
                check_base(model, frozen)
                pending.append(pool.submit(save, folder/f"trace_{key}.npz", trace))
                for step, pixels in frames.items():
                    path = folder/"frames"/f"{key}_{step}.npz"
                    pending.append(pool.submit(save, path, dict(frames=pixels)))
                while len(pending) > 5:
                    pending.pop(0).result()
                print("Completed", key, trace["exact"].shape, flush=True)
        for future in pending:
            future.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "weights"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(**vars(parser.parse_args()))
