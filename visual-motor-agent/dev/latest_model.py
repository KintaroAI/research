"""Task 00227. Train the vm-00211 corrector on one newest window at every valid tick."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import composite_world as W
import correction_model as M
from composite_train import C, PENALTY

EPISODES = 960
WIDTH = 32
VALID = W.EPISODE - WIDTH + 1
UPDATES = EPISODES * VALID
STEPS = tuple(1000*i for i in (10, 20, 25, 30, 35, 40, 45, 50, 55, 60, 120, 240, 360,
                              455, 460, 465, 470, 475, 480))


def episode(seed, i):
    """Continue the original sequence of independent episodes, without recycling video."""
    if seed not in W.TRAIN_SEEDS or not 0 <= i < EPISODES:
        raise ValueError("Expected a registered training episode")
    xy, depth = W._episode(seed, i, False)
    perm = W.training_perm(i) if i < W.EPISODES else 1 + i % 2
    return W._paint(xy, depth, perm)


class LatestTrainer(M.Trainer):
    """The same AdamW, objective and graph, with room for one input window only."""
    def __init__(self, base, bank, graph=True):
        super().__init__(base, bank, graph)
        self.batch = self.batch[:1].clone()

    def step(self, batch):
        if batch.shape != self.batch.shape or batch.dtype != torch.uint8:
            raise ValueError("Expected exactly one 32-frame window")
        return super().step(batch)


def train(out, previous, replay, seed, *, observer=None):
    run = out / f"Latest_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    dense = json.loads((previous / f"Dense_s{seed}" / "info.json").read_text())
    old = json.loads((replay / f"Correct_s{seed}" / "info.json").read_text())
    base, digest = M.frozen(previous, seed, "cuda")
    original = {k: v.cpu() for k, v in base.state_dict().items()}
    bank = M.build(seed).cuda()
    tr = LatestTrainer(base, bank)
    initial = C.T.digest(torch.nn.utils.parameters_to_vector(bank.parameters()).detach().cpu().numpy())
    if (old["initial"], old["base_sha256"], old["frames"], old["penalty"], old["model"]) != (
            initial, digest, dense["frames"], PENALTY, base.cfg):
        raise ValueError("Mismatched vm-00211 reference")
    meta = dict(arm="Latest", seed=seed, base_sha256=digest)
    info = dict(**meta, model=base.cfg, steps=STEPS, batch=1, parameters=C.L.n_params(bank),
                frozen=dense["parameters"], penalty=PENALTY, initial=initial,
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    if observer is not None:
        observer.start(bank, digest)
    starts = np.empty(UPDATES, dtype="<i8")
    stream = hashlib.sha256()
    totals = torch.zeros(23, dtype=torch.float64, device="cuda")
    begin = time.monotonic()
    n = 0
    with (run / "metrics.jsonl").open("w") as log:
        for i in range(EPISODES):
            frames = episode(seed, i)
            stream.update(frames)
            # Only the current episode is staged. The step consumes a contiguous
            # slice ending at the current tick, without a sampling operation.
            video = torch.from_numpy(frames).cuda()
            for offset in range(VALID):
                batch = video[None, offset:offset+WIDTH]
                if tr.count == 0:
                    with torch.no_grad():
                        history = base.codes(batch[:, :-8])
                        draft = base.block_codes(history)
                        if not torch.equal(bank(history, draft)[0], draft):
                            raise ValueError("Nonzero initial correction")
                starts[tr.count] = i*W.EPISODE + offset
                totals.add_(tr.step(batch))
                if observer is not None:
                    observer.advance()
                n += 1
            tick = (i+1)*W.EPISODE
            if tick == 60000:
                info["prefix"] = stream.hexdigest()
                if info["prefix"] != dense["frames"]:
                    raise ValueError("First 60k frames differ from Dense")
            if tick % 1000 == 0:
                stats = totals.tolist()
                if not np.isfinite(stats).all() or sum(stats[3:]) != 32*n or n != 2*VALID:
                    raise ArithmeticError(f"Unexpected loss, update or dispatch count at {tick}")
                row = dict(tick=tick, updates=tr.count, interval=n, elapsed=time.monotonic()-begin,
                           peak_bytes=torch.cuda.max_memory_allocated(), losses=[v/n for v in stats[:3]],
                           choices=stats[3:])
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, tr.count, round(tr.count/row["elapsed"], 1), "updates/s", flush=True)
                totals.zero_()
                n = 0
            if tick in STEPS:
                M.check_base(base, original)
                if any(v["step"].item() != tr.count for v in tr.opt.state.values()):
                    raise RuntimeError("Optimizer lost synchronization")
                C.save(run / f"{tick}.pt", dict(**meta, tick=tick, updates=tr.count, state=bank.state_dict()))
                if observer is not None:
                    observer.save(tick, tr.count)
    if tr.count != UPDATES or not np.all(np.diff(starts) > 0):
        raise RuntimeError("Invalid online schedule")
    np.save(run / "starts.npy", starts)
    info.update(starts=C.T.digest(starts), frames=stream.hexdigest())
    C.json_file(run / "info.json", info)
    C.save(run / "optimizers.pt", [tr.opt.state_dict()])


def parity(previous, seed):
    """Check single-window GPU dispatch and graph replay, including zero-load experts."""
    base, _ = M.frozen(previous, seed, "cuda")
    original = {k: v.cpu() for k, v in base.state_dict().items()}
    bank = M.build(seed).cuda()
    with torch.no_grad():
        bank.down.normal_(0., .035)
    history = torch.randn(1, 6, 64, 4, 4, device="cuda")
    draft = torch.randn_like(history[:, :2])
    y = bank(history, draft)[0]
    ref = bank(history, draft, slow=True)[0]
    torch.testing.assert_close(y, ref, atol=1.e-5, rtol=1.e-4)
    dy = torch.randn_like(y)
    for a, b in zip(torch.autograd.grad(y, tuple(bank.parameters()), dy),
                    torch.autograd.grad(ref, tuple(bank.parameters()), dy), strict=True):
        torch.testing.assert_close(a, b, atol=2.e-4, rtol=1.e-4)
    bank = M.build(seed).cuda()
    captured, eager = LatestTrainer(base, bank), LatestTrainer(base, copy.deepcopy(bank), graph=False)
    for i in range(11):
        batch = torch.randint(256, (1, 32, 64, 64), device="cuda", dtype=torch.uint8)
        if i % 2:
            batch.fill_(20)
        torch.testing.assert_close(captured.step(batch), eager.step(batch), rtol=0, atol=0)
    for a, b in zip(captured.bank.parameters(), eager.bank.parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    M.check_base(base, original)
    print("Single-window dispatch and gradients agree. Graph matches 11 eager steps exactly. Base unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--replay", type=Path, help="Only the earlier run metadata is read for training")
    parser.add_argument("--seed", type=int, required=True, choices=W.TRAIN_SEEDS)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.seed)
        elif args.out is None or args.replay is None:
            parser.error("Training requires --out and --replay")
        else:
            train(args.out, args.previous, args.replay, args.seed)
