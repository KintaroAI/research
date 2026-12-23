"""Tasks 00412–414. Verify the saved pair and forecast the open histories independently."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from folio_check import require
from folio_train import initial
import motiontime as M
from patchlearn import IDS
from patchlearn_eval import batch, wait_file
import tilemix


class Reader:
    def __init__(self, vision, bank):
        torch.use_deterministic_algorithms(True)
        self.codec, self.net = initial(vision, "cuda")
        self.seeds = [M.parent(bank, n) for n in IDS]
        self.histories = {}

    def read(self, folder, tick):
        state = folder/f"state_{tick}.json"
        wait_file(state)
        record = json.loads(state.read_text())
        values = np.load(folder/f"weights_{tick}.npy", allow_pickle=False)
        require(values.shape == (2, 2699200) and values.dtype == np.float32
                and record["steps"] == M.updates(tick) and np.isfinite(values).all()
                and record["sha256"] == [hashlib.sha256(v).hexdigest() for v in values],
                "Changed saved parameters")
        if tick == 0:
            require(record["sha256"] == [k for k, _, _ in self.seeds], "Changed start")
        return record, torch.from_numpy(values).cuda()

    def predict(self, world, vectors, tick, dest):
        if world not in self.histories:
            past = M.READERS[world].cases()[0]
            self.histories[world] = torch.from_numpy(past).cuda().split(64)
        rows = [batch(self.codec, self.net, vectors, h) for h in self.histories[world]]
        data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
        if tick == 0:
            for i, (_, _, path) in enumerate(self.seeds):
                with np.load(path, allow_pickle=False) as src:
                    np.testing.assert_array_equal(data[f"T{IDS[i]}"], src[world+"_pixels"], strict=True)
                    np.testing.assert_array_equal(data["scores"][:, i], src[world+"_loss"], strict=True)
        dest.mkdir(parents=True, exist_ok=True)
        path = dest/f"forecast_{tick}.npz"
        tmp = dest/f"forecast_{tick}.tmp.npz"
        require(not path.exists(), "Choose a new output folder")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)


def check_counts(folder, arm, records):
    trace = np.load(folder/"training.npy", allow_pickle=False)
    info = json.loads((folder/"info.json").read_text())
    require(records == info["saves"] and info["arm"] == arm, "Incorrect training summary")
    for tick, row in records.items():
        end = M.updates(int(tick))
        skips = (trace[:end, [3, 2]] == 64).sum(0) if arm == "Ratio100" else np.zeros(2)
        require((end-skips).tolist() == row["clocks"], "Missed a zero-support step")
    if arm == "Shuffled":
        x = np.load(folder.parent/"assigned.npy", allow_pickle=False)
        require(x.shape == (23628, 8, 8) and np.isin(x, (-1, 0, 1)).all(), "Bad permutation")


@torch.inference_mode()
def evaluate(out, vision, bank, study):
    reader = Reader(vision, bank)
    for world in M.PARENTS:
        for arm in tilemix.ARMS[study]:
            folder = out/world/arm
            records = {}
            for tick in M.TICKS:
                record, vectors = reader.read(folder, tick)
                records[str(tick)] = record
                reader.predict(world, vectors, tick, folder)
                print(world, arm, tick, "verified", flush=True)
            check_counts(folder, arm, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "bank"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--study", type=int, choices=tilemix.ARMS, required=True)
    evaluate(**vars(parser.parse_args()))
