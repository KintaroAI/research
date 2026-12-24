"""Task 00426. Match the letter study, substituting a four-frame square signal."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from command_schedule import AUDIT
import command_train as base
from correction_model import check_base
import cursor_train as C
from folio_eval import archive
from folio_train import initial
from priming_audit import require
from ratecontrol import FRAMES, RATES, source_data
from salience import Trainer, WIDTH, SEED
import shared_vision
import square_world as S
from thirdworld_check import INITIAL


def indices(windows):
    """Keep the original history resets. Each demonstration has a distinct noisy clip."""
    ids = windows.copy()
    row = np.arange(len(ids))
    for lag in range(4):
        column = 6 - lag*2
        live = ids[:, column] >= 1296
        require(not live[:lag].any(), "Missing earlier command")
        ids[live, column] = 1296 + row[live] - lag
    return ids


def render(boards, labels, masks):
    """The first 1296 clips are unmarked boards, followed by the chronological commands."""
    result = np.empty((1296+len(labels), 4, 64, 64), dtype=np.uint8)
    result[:1296] = boards[:, None]
    require(np.all((1296 <= labels) & (labels < 6*1296)), "Expected one command per step")
    result[1296:] = boards[labels % 1296, None]
    for action, x in enumerate(S.X, 1):
        which = np.flatnonzero(labels // 1296 == action)
        result[1296+which, :, S.Y:S.Y+8, x:x+8] = masks[which]
    return result


def resume(folder, opt):
    """Fresh inherits the 100k Ordinary snapshot before any new motion update."""
    with np.load(folder/"optimizer/100000.npz", allow_pickle=False) as saved:
        require(saved["steps"].item() == 100000 and np.array_equal(
            saved["weights"], np.load(folder/"weights/100000.npy", allow_pickle=False)),
            "Wrong switch checkpoint")
        for key in ("weights", "m", "v"):
            getattr(opt, key).copy_(torch.from_numpy(saved[key]))
        opt.steps.fill_(100000)
        opt.mask.fill_(True)


def train(out, arm, vision, discs, million):
    gate = json.loads((out/"vision.json").read_text())
    require(gate["passed"] and gate["sha256"] == shared_vision.SHA256 and gate["clip"] == 4,
            "Expected verified vision")
    card = torch.cuda.get_device_name()
    require(("3090" if arm == "Slow" else "4090") in card, "Wrong training card")
    weights, recording = source_data(discs, million)
    with np.load(out/"demos.npz", allow_pickle=False) as demos:
        first, last = C.windows(demos["teach"]), C.windows(demos["return"])
    windows = np.concatenate((first, last))
    ids = indices(windows)
    masks = S.lights(len(ids), S.LIGHT_SEED)
    boards = S.boards().reshape(1296, 64, 64)
    clips = render(boards, windows[:, 6], masks)
    tail = clips[ids[len(first)-1]].reshape(32, 64, 64)
    tape = C.motion(recording, torch.from_numpy(tail))
    folder = out/arm
    folder.mkdir()
    for part in ("optimizer", "weights"):
        (folder/part).mkdir()
    # Reuse the exact vm-00408 branch and vm-00410 full checkpoint formats.
    template = 408 if arm == "Fresh" else 410
    begin = 100000 if arm == "Fresh" else 0
    saves = S.SCHEDULE[arm]
    codec, net = initial(vision, "cuda")
    frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
    lr = RATES["Dense"] if arm == "Slow" else C.LR
    k = base.BUDGET.get(arm, WIDTH)
    learner = Trainer(codec, net, weights.cuda().clone(), "Random" if k < WIDTH else "Dense",
                      lr=lr, k=k)
    if begin:
        resume(out/"Ordinary", learner.opt)
    torch.cuda.manual_seed(SEED)
    info = dict(model=codec.cfg, vision=shared_vision.SHA256, initial=INITIAL[0],
                frames=FRAMES, motion=C.digest(tape.numpy()), lr=lr, width=WIDTH,
                book=C.digest(boards), first=C.digest(first), last=C.digest(last),
                lights=C.digest(masks), light_seed=S.LIGHT_SEED, ids=C.digest(ids),
                saves=list(saves), optimizer=list(AUDIT[template]), device=card,
                torch=str(torch.__version__), cuda=torch.version.cuda,
                arm=arm, number=411, k=k, seed=SEED, resumed=begin)
    archive(folder/"info.json", info, False)
    print(info, flush=True)
    base.snapshot(folder, template, arm, begin, learner.opt)
    tape = tape.cuda()
    frames = torch.from_numpy(clips).cuda()
    index = torch.from_numpy(ids).cuda()
    trace = torch.empty((saves[-1]-begin, 6), device="cuda")
    start = time.monotonic()
    for t in range(begin+1, saves[-1]+1):
        if 100000 < t <= 300000:
            i = base.motion_start(t, arm)
            window = tape[i:i+32]
        else:
            i = t-1 if t <= 100000 else t-200001
            window = frames.index_select(0, index[i]).reshape(32, 64, 64)
        trace[t-begin-1].copy_(learner.step(window.unsqueeze(0)))
        if t in saves or t in AUDIT[template]:
            base.snapshot(folder, template, arm, t, learner.opt)
        if t % 5000 == 0 or t in saves:
            check_base(codec, frozen)
            batch = trace[max(0, t-begin-5000):t-begin]
            require(learner.count == t-begin and torch.isfinite(batch).all()
                    and (batch[:, 2] == k).all(), "Nonfinite or missing update")
            print(arm, t, "seconds", round(time.monotonic()-start, 2), flush=True)
    archive(folder/"trace.npy", trace.cpu().numpy(), False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "train"))
    parser.add_argument("--arm", choices=tuple(S.SCHEDULE))
    for flag in ("out", "parent", "vision", "discs", "million"):
        parser.add_argument("--"+flag, type=Path, required=flag == "out")
    args = parser.parse_args()
    if args.mode == "prepare":
        base.prepare(args.out, args.parent, 410)
    else:
        torch.use_deterministic_algorithms(True)
        with torch.cuda.stream(torch.cuda.Stream()):
            train(args.out, args.arm, args.vision, args.discs, args.million)
