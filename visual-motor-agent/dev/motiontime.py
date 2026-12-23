"""Task 00409. Same history, same motion stream, one or four future frames per code grid."""
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn.utils import vector_to_parameters

from cadence_tape import environments
from cliptime import Fit, TICKS, arguments, parity, positions
from cliptime_eval import MANIFEST
from correction_model import check_base
import cross_discs
from folio_check import require
from folio_train import initial
import fourth_eval
from tencontest_inputs import overlaps, simulate
from tencontest_eval import weights

PARENTS = {"Discs": 8, "Breakout": 10}
READERS = {"Discs": cross_discs, "Breakout": fourth_eval}
FORMATS = (4, 1)
VISITS, LENGTH, OFFSET = 12, 2000, 31
SEED = 409


def parent(bank, number):
    """Verify vm391 manifest, snapshot ID, vector and reference images."""
    raw = (bank/"SHA256RESULT").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST, "Unexpected vm391")
    expected = {name: sha for sha, name in
                [line.split("  ", 1) for line in raw.decode().splitlines()]}

    def checked(name):
        path = bank/"Cold"/name
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected["Cold/"+name],
                "Input has changed")
        return path

    require(number in PARENTS.values(), "Expected T8 or T10")
    key = json.loads(checked("state_1000000.json").read_text())["weights"][number-1]
    checked(f"weights/{key}.npy")
    return key, weights(bank/"Cold", key), checked(f"forecasts/{key}.npz")


def tape(world, seed=SEED):
    env = environments()[{"Discs": "discs", "Breakout": "court"}[world]]
    inputs = READERS[world].cases()[0]
    frames = np.empty((VISITS, LENGTH, 64, 64), np.uint8)
    pending = np.arange(VISITS)
    batches = []
    while len(pending):
        current = seed+len(batches)
        require(current not in cross_discs.OPEN and current not in fourth_eval.FRAMES
                and len(batches) < 16, "Bad training seed")
        x = np.empty((len(pending), LENGTH, 64, 64), np.uint8)
        simulate(x, env, current)
        hits = overlaps(x, inputs)
        frames[pending] = x
        batches.append(dict(seed=current, visits=pending.tolist(), matches=hits))
        pending = pending[sorted({i for i, j, k in hits})]
    require(not overlaps(frames, inputs), "Training contains an open history")
    return frames, dict(world=world, batches=batches, sha256=hashlib.sha256(frames).hexdigest())


def start(vision, vector, group):
    codec, net = initial(vision, "cuda")
    vector_to_parameters(torch.from_numpy(vector).cuda(), net.parameters())
    positions(net, group)
    return codec, net


def updates(tick):
    visits, within = divmod(tick, LENGTH)
    return visits*(LENGTH-OFFSET)+max(0, within-OFFSET)


def train(out, vision, bank):
    for world, number in PARENTS.items():
        key, vector, _ = parent(bank, number)
        frames, meta = tape(world)
        base = out/world
        base.mkdir(parents=True, exist_ok=False)
        np.save(base/"frames.npy", frames)
        (base/"inputs.json").write_text(json.dumps(meta, indent=2)+"\n")
        movie = torch.from_numpy(frames).cuda()
        for group in FORMATS:
            folder = base/f"g{group}"
            folder.mkdir()
            codec, net = start(vision, vector, group)
            fixed = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
            parity(codec, net, group, movie)
            tr = Fit(codec, net, group)
            losses = torch.empty((VISITS, LENGTH-OFFSET, 2), device="cuda")
            info = dict(world=world, parent=key, number=number, group=group,
                        predictor=tr.bank.rows.shape[-1], frames=meta["sha256"], ticks=TICKS,
                        device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                        cuda=torch.version.cuda, lr=3.e-5, saves={})
            before = time.monotonic()
            for tick in range(VISITS*LENGTH+1):
                if tick in TICKS:
                    check_base(codec, fixed)
                    require(tr.bank.steps.item() == tr.count == updates(tick), "Bad clock")
                    rows = tr.bank.rows[0].detach().cpu().numpy()
                    require(np.isfinite(rows).all() and (rows[2] >= 0).all(), "Invalid AdamW")
                    np.save(folder/f"weights_{tick}.npy", rows[0])
                    if tick == TICKS[-1]:
                        np.save(folder/"moments.npy", rows[1:])
                    seconds = time.monotonic()-before
                    info["saves"][tick] = dict(steps=tr.count, seconds=seconds,
                                              sha256=hashlib.sha256(rows[0]).hexdigest())
                    print(world, group, tick, tr.count, round(seconds, 2), flush=True)
                i, j = divmod(tick, LENGTH)
                if j >= OFFSET:
                    losses[i, j-OFFSET].copy_(tr.step(movie[i:i+1, j-OFFSET:j+1]))
            require(torch.isfinite(losses).all(), "Nonfinite losses")
            np.save(folder/"losses.npy", losses.cpu().numpy())
            (folder/"info.json").write_text(json.dumps(info, indent=2)+"\n")


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        train(**vars(arguments()))
