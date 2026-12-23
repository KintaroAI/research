"""Task 00414. One continuous pair, 24 alternating visits and no replay."""
import hashlib
import time

import numpy as np
import torch

from correction_model import check_base
from folio_check import require
from folio_eval import archive
import motiontime as M
from patchlearn import ARMS, IDS, Pair, parity

VISITS = ("Discs", "Breakout")*12
TICKS = tuple(range(0, 48001, 2000))
HASHES = {"Discs": "f8efae29296900bcbecd1c183858cf00d4e21e94e062a18590cd19b00ec63390",
          "Breakout": "d6b2728647ed9af06b2286bb3a566d0939b51270b12ebcd2a26ca805c7119282"}


def weave(streams):
    return np.stack([streams[w][j//2] for j, w in enumerate(VISITS)])


def movie(out):
    streams, inputs = {}, {}
    for w in HASHES:
        streams[w], inputs[w] = M.tape(w)
        require(inputs[w]["sha256"] == HASHES[w], "Different stream from vm396")
    frames = weave(streams)
    for i, w in enumerate(HASHES):
        np.testing.assert_array_equal(frames[i::2], streams[w], strict=True)
    digest = hashlib.sha256(frames).hexdigest()
    archive(out/"inputs.json", dict(order=VISITS, inputs=inputs, sha256=digest), False)
    return torch.from_numpy(frames).cuda(), digest


def fit(out, vision, bank):
    seeds = [M.parent(bank, number) for number in IDS]
    out.mkdir(parents=True, exist_ok=True)
    video, digest = movie(out)
    for arm in ARMS:
        dest = out/arm
        dest.mkdir()
        (codec, a), (_, b) = [M.start(vision, v, 4) for _, v, _ in seeds]
        fixed = {k: x.cpu().clone() for k, x in codec.state_dict().items()}
        parity(codec, (a, b), video, arm)
        tr = Pair(codec, (a, b), arm)
        trace = torch.empty((M.updates(TICKS[-1]), 5), device="cuda")
        info = dict(arm=arm, parents=[s[0] for s in seeds], frames=digest, ticks=TICKS,
                    device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    cuda=torch.version.cuda, saves={})
        start = time.monotonic()
        for j, t in enumerate(TICKS):
            if j:
                x = video[j-1:j]
                for end in range(32, M.LENGTH+1):
                    step = tr.count
                    trace[step].copy_(tr.step(x[:, end-32:end]))
            check_base(codec, fixed)
            require(all(b.steps.item() == tr.count == M.updates(t) for b in tr.banks),
                    "Bad private clock")
            rows = np.stack([b.rows[0].detach().cpu().numpy() for b in tr.banks])
            require(np.isfinite(rows).all() and (rows[:, 2] >= 0).all(), "Bad optimizer state")
            archive(dest/f"weights_{t}.npy", rows[:, 0], False)
            elapsed = time.monotonic()-start
            row = dict(steps=tr.count, seconds=elapsed,
                       sha256=[hashlib.sha256(v).hexdigest() for v in rows[:, 0]],
                       moments=[hashlib.sha256(v).hexdigest() for v in rows[:, 1:]])
            info["saves"][str(t)] = row
            if t == TICKS[-1]:
                require(torch.isfinite(trace).all() and (trace[:, 2:].sum(1) == 64).all(),
                        "Bad winner counts")
                archive(dest/"training.npy", trace.cpu().numpy(), False)
                archive(dest/"moments.npy", rows[:, 1:], False)
                archive(dest/"info.json", info, False)
            archive(dest/f"state_{t}.json", row, False)
            print(arm, t, tr.count, round(elapsed, 2), flush=True)


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(**vars(M.arguments()))
