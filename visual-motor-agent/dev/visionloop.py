"""Task 00453. Repeated 8-bit board reconstruction with frozen Denoise vision."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from boardvision_eval import load
from boardvision_scores import COMMANDS, THRESHOLD, templates
from correction_model import check_base
from priming_audit import require
from ratecontrol_check import manifest, verified
from stream_live import save


PARENT = "8bcea6dd1060d8249c0a2faf84ef6cd4fde446d6223fe54c57e84d3bf9b5ae02"
SIGMAS = (0, 50)
SAVES = (1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 999, 1000)
COUNTS = ("exact_frames", "cursor_frames", "goal_frames", "block_frames", "tied_frames")
FLAGS = ("command_correct", "false_positive", "lit_below_threshold", "two_cycle")
ERRORS = ("pixel_error", "board_error", "change", "board_change")


class Readout:
    """Record every pass with the same sharp tile and brightness rules as vm-00437."""
    def __init__(self, target, starts, actions):
        self.target = target.short()
        self.layout = starts[:, :, None] == torch.arange(36, device=target.device)
        self.actions = actions
        self.book = torch.as_tensor(templates(), device=target.device, dtype=torch.float32)
        self.offset = self.book.square().sum(1)

    def measure(self, image, previous, older):
        n = len(image)
        board = image[..., 16:64, 8:56]
        cells = board.reshape(n, 4, 6, 8, 6, 8).transpose(3, 4)[..., 1:, 1:]
        # Omit the common squared image term. All dot products are exact integers in FP32.
        costs = self.offset-2*(cells.reshape(n, 4, 36, 49).float() @ self.book.T)
        minimum, label = costs.min(-1)
        tied = ((costs == minimum.unsqueeze(-1)).sum(-1) > 1).any(-1)
        masks = ((label == 1) | (label == 3), (label == 2) | (label == 3), label == 4)
        correct = [(m == self.layout[:, None, j]).all(-1) & ~tied for j, m in enumerate(masks)]
        exact = correct[0] & correct[1] & correct[2]
        patches = image[:, :, 4:12, 8:56].unfold(-1, 8, 10)
        totals = patches.sum((1, 2, 4), dtype=torch.int32)
        peak, chosen = totals.max(-1)
        unique = (peak[:, None] == totals).sum(-1) == 1
        bright = peak >= THRESHOLD*256
        lit = self.actions >= 0
        delta = (image-self.target).abs()
        shift = (image-previous.short()).abs()

        def total(x):
            return x.sum((1, 2, 3), dtype=torch.int32)

        change = total(shift)
        cycle = (change > 0) & (image == older).flatten(1).all(1)
        counts = [v.sum(1, dtype=torch.int32) for v in (exact, *correct, tied)]
        return torch.stack([*counts, lit & unique & (chosen == self.actions), ~lit & bright,
                            lit & ~bright, cycle, total(delta), total(delta[..., 16:64, 8:56]),
                            change, total(shift[..., 16:64, 8:56])], 1)


def step(codec, image, previous, readout, feedback=None):
    # Keep the history and all measurements on raw decoded pixels even when
    # the next encoder input has been processed.
    source = image if feedback is None else feedback(image)
    pixels = codec.paint(codec.codes(source))
    decoded = (pixels*255).round().clamp(0, 255).byte()
    return decoded, readout.measure(decoded, image, previous), torch.isfinite(pixels).all()


def loop(codec, initial, readout, saves=SAVES, capture=True, feedback=None):
    """Apply optional feedback only between passes. Always score the raw decoder output."""
    current = initial.clone()
    older = torch.zeros_like(current)
    record = torch.empty((saves[-1], len(current), len(COUNTS+FLAGS+ERRORS)),
                         device=current.device, dtype=torch.int32)
    finite = torch.empty(saves[-1], dtype=torch.bool, device=current.device)
    if capture:
        for _ in range(3):
            step(codec, current, older, readout, feedback)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = step(codec, current, older, readout, feedback)
    snapshots = {}
    for i in range(saves[-1]):
        if i == 0 and feedback is not None:
            decoded, stats, ok = step(codec, current, older, readout)
        elif capture:
            graph.replay()
            decoded, stats, ok = captured
        else:
            decoded, stats, ok = step(codec, current, older, readout, feedback)
        finite[i].copy_(ok)
        record[i].copy_(stats)
        older.copy_(current)
        current.copy_(decoded)
        if i+1 in saves:
            snapshots[i+1] = current.clone()
    require(finite.all().item(), "Nonfinite reconstruction")
    raw = record.cpu().numpy()
    data = {k: raw[:, :, j].astype(np.uint8 if k in COUNTS else bool if k in FLAGS else np.int32)
            for j, k in enumerate(COUNTS+FLAGS+ERRORS)}
    data["two_cycle"][0] = False
    return {k: v.cpu().numpy() for k, v in snapshots.items()}, data


@torch.inference_mode()
def evaluate(out, parent):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    files = manifest(parent, PARENT)
    verified(parent, files, "Denoise/vision_20000.pt")
    codec = load(parent, device="cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    require(not codec.training and not any(p.requires_grad for p in codec.parameters()), "Expected frozen vision")
    dest = out/"frames"
    dest.mkdir(exist_ok=True, parents=True)
    with np.load(verified(parent, files, "samples.npz"), allow_pickle=False) as f:
        target, starts, actions = f["target"], f["starts"], f["actions"]
        inputs = {s: f[f"input_{s}"] for s in SIGMAS}
    require(len(target) == 1224 and np.array_equal(inputs[0], target), "Unexpected test set")
    ids = np.where(actions == b"?", -1, (actions[:, None] == COMMANDS).argmax(1))
    require(np.isin(actions, [*COMMANDS, b"?"]).all(), "Unknown action")
    # Keep the original batch boundaries, including the last eight, throughout feedback.
    begin = time.monotonic()
    with ThreadPoolExecutor(3) as pool:
        pending = []
        for sigma in SIGMAS:
            snapshots, records = [], []
            for lo in range(0, len(target), 64):
                sl = slice(lo, lo+64)
                batch = Readout(*(torch.from_numpy(x[sl]).cuda() for x in (target, starts, ids)))
                frames, trace = loop(codec, torch.from_numpy(inputs[sigma][sl]).cuda(), batch)
                snapshots.append(frames)
                records.append(trace)
                if len(records) % 5 == 0:
                    print("sigma", sigma, "completed", min(len(target), lo+64), "clips in",
                          round(time.monotonic()-begin, 2), "s")
            check_base(codec, frozen)
            data = {k: np.concatenate([r[k] for r in records], axis=1) for k in records[0]}
            for i in SAVES:
                images = np.concatenate([a[i] for a in snapshots])
                if i == 1:
                    path = verified(parent, files, f"recon/Denoise_20000_{sigma}.npz")
                    with np.load(path, allow_pickle=False) as ref:
                        np.testing.assert_array_equal(images, ref["frames"], strict=True)
                    print("Matched all first-pass pixels at sigma", sigma)
                pending.append(pool.submit(save, dest/f"{sigma}_{i}.npz", dict(frames=images)))
            pending.append(pool.submit(save, out/f"trace_{sigma}.npz", data))
        for work in pending:
            work.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "parent"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        evaluate(**vars(parser.parse_args()))
