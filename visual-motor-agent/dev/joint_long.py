"""Task 00218. Extend the matched 60k runs with their entire replay histories."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import learning_mask as M


RESUME = 60000
ROWS = RESUME - M.T.WIDTH + 1


def source(run, joint, known):
    _, rule, seed = M.LONG_SPECS[run]
    return (joint if rule == "C" else known) / f"Cold{rule}_s{seed}"


def verify_history(data, draws, rule, seed):
    """Copy only rows that have already happened. The next row ends on tick 60,001."""
    np.testing.assert_array_equal(data["starts"], draws)
    choice, error = data["choice"], data["error"]
    if (choice.dtype != np.int8 or choice.shape != draws.shape or error.dtype != np.int64
            or error.shape != draws.shape+(2,) or error.min() < 0 or error.max() > 8*64**2*255**2):
        raise ValueError("Invalid prefix events")
    if rule == "C":
        expected = error.argmin(2).astype(np.int8)
        expected[:500] = 2
        np.testing.assert_array_equal(data["action"], np.where(np.arange(len(expected)) < 500, 3, 0))
    elif rule == "Known":
        expected = M.labels(seed, draws)
    else:
        raise ValueError("Unexpected prefix rule")
    np.testing.assert_array_equal(choice, expected)
    return choice, error


def load_state(tr, checkpoint, probe, before):
    tr.restore(torch.load(checkpoint, map_location=tr.live.device, weights_only=True), M.F.MASK_HASH)
    snapshot = dict(step=RESUME, updates=tr.count, halves=[tr.signature(i) for i in range(2)],
                    forecasts=tr.probe(probe))
    for key, value in snapshot.items():
        if before[key] != value:
            raise ValueError(f"Restored state differs in {key}")
    return snapshot


class Resume:
    def __init__(self, path):
        self.path = path

    def restore(self, tr, info, frames, origins, choices, errors, probe, path, checks):
        old = json.loads((self.path / "info.json").read_text())
        expected = dict(info, start="Cold", stream_sha256=M.T.digest(frames[:RESUME]),
                        draws_sha256=M.T.digest(origins[:ROWS]))
        expected["config"] = dict(info["config"], online=dict(info["config"]["online"], steps=RESUME))
        # Hardware metadata is descriptive and can change on another machine.
        for key in expected.keys() - {"device", "torch", "cuda"}:
            if old[key] != expected[key]:
                raise ValueError(f"Unexpected {key} in {self.path}")
        with np.load(self.path / "events.npz") as data:
            choice, error = verify_history(data, origins[:ROWS], info["rule"], info["seed"])
        choices[:ROWS] = choice
        errors[:ROWS].copy_(torch.from_numpy(error))
        history = (self.path / "boundaries.jsonl").read_text()
        rows = list(map(json.loads, history.splitlines()))
        if not history.endswith("\n") or [r["step"] for r in rows] != list(range(0, RESUME+1, M.BLOCK)):
            raise ValueError("Missing visit in prefix")
        saved = load_state(tr, self.path / "training.pt", probe, rows[-1])
        M.C.json_file(path / "restored.json", saved)
        info.update(prefix=self.path.name, resume_tick=RESUME)
        checks.write(history)
        checks.flush()
        print(f"{path.name} resumed {self.path.name} at {RESUME}, next tick {ROWS+M.T.WIDTH}", flush=True)
        return ROWS, rows[-1]


def extend(out, previous, tapes, joint, known, run):
    folder = source(run, joint, known)
    if (out / "mask.bin").read_bytes() != (folder.parent / "mask.bin").read_bytes():
        raise ValueError("Partition differs from prefix")
    M.life(out, previous, tapes, run, resume=Resume(folder))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes", "joint", "known"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--run", choices=M.LONG_SPECS, required=True)
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        extend(**vars(parser.parse_args()))
