"""Tasks 00235 and 00238. The vm-00218 Cold bank on Breakout, Discs and printed Shakespeare."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from challenge_bank import (C, M, PERIOD, VALID, Policy, Trainer, archive, correction,
                            digest, errors, selection)
import printed_train as vision_model
from world.printed_world import DEFAULT_CORPUS, PrintedWorld
from pages_inputs import check


DOMAIN = ("court", "discs", "text")
STEPS = tuple(i*1000 for i in (0, 6, 30, 60, 120, 150, 176, 178, 180, 210, 240, 242, 246))
END = STEPS[-1]
UPDATES, PROBES = END//500*VALID, END//500*30-1
TRACE = (180000, 240000, END)


def schedule(seed):
    """500-tick episodes. A visit is four episodes. Text leaves at 180k, returns at 240k."""
    if seed not in (1, 2):
        raise ValueError("Expected a registered training seed")
    moving = DOMAIN[:2] if seed == 1 else DOMAIN[1::-1]
    visits = (*moving, "text")*30 + moving*15 + ("text",)*3
    return tuple(name for name in visits for _ in range(4))


def stream(cache, seed, corpus):
    """Only grayscale arrays reach the model. No history or update crosses a cut."""
    episodes = schedule(seed)
    tapes = {d: np.load(cache / f"{d}_s{seed}.npy", mmap_mode="c") for d in DOMAIN[:2]}
    text = PrintedWorld("train", vision_model.CELL, corpus)
    position = dict(court=0, discs=0, text=(seed-1)*200000)
    for domain in episodes:
        start = position[domain]
        if domain == "text":
            frames = text.episode(start)
        else:
            frames = tapes[domain][start:start+500]
        if frames.shape != (500, 64, 64) or frames.dtype != np.uint8:
            raise ValueError("Unexpected episode")
        position[domain] += 500
        yield domain, frames


def visual_interface(vision, size, device):
    """The historical 20-model run stays paired with its original 40k vision."""
    if size == 4:
        import shared_vision
        return shared_vision.load(device, folder=vision), shared_vision.SHA256
    if size != 20:
        raise ValueError("Only the four and twenty predictor runs are specified")
    report = json.loads((vision / "letters.json").read_text())
    tick = 40000
    base = digest(vision / f"vision_{tick}.pt")
    if (not report["accepted"] or report["tick"] != tick or report["cell"] != 16
            or report["checkpoints"][str(tick)]["codec"] != base):
        raise ValueError("Expected the verified, frozen shared codec")
    return vision_model.load(vision, tick, device), base


def create(vision, seed, device, size=20):
    codec, base = visual_interface(vision, size, device)
    # Preserve the exact independent initialization and per-ID AdamW of vm-00218.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(torch.Generator().manual_seed(23300+seed).get_state())
        template = C.L.Model(codec.cfg).predictor.to(device).eval().requires_grad_(False)
        bank = M.Bank(template, size, 3)
        for row in bank.rows[1:]:
            predictor = C.L.Model(codec.cfg).predictor
            row[0].copy_(M.flat(predictor.parameters()).detach())
    hashes = [hashlib.sha256(row.cpu().numpy()).hexdigest() for row in bank.rows[:, 0]]
    if len(set(hashes)) != size:
        raise ValueError("Duplicate initialization")
    return codec, template, bank, base, hashes


def train(out, vision, cache, seed, corpus, size=20):
    check(cache, seed)
    run = out / f"Pages_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    codec, template, bank, base_hash, hashes = create(vision, seed, "cuda", size)
    original = {k: x.cpu() for k, x in codec.state_dict().items()}
    trainer, policy = Trainer(codec, template, bank), Policy(seed, size)
    base = dict(arm="Pages", seed=seed, base_sha256=base_hash)
    inputs = hashlib.sha256()
    batch_names = schedule(seed)
    info = dict(**base, model=codec.cfg, steps=STEPS, batch=1, lr=M.LR, period=PERIOD,
                episodes=batch_names, bank=size, active=3, challenger=1,
                initial_hashes=hashes, per_predictor=bank.rows.shape[-1], frozen=C.L.n_params(codec),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), cuda=torch.version.cuda)
    C.json_file(run / "info.json", info)
    ticks = np.arange(END)
    starts = ticks[ticks % 500 < VALID]
    ids = np.empty((UPDATES, 3), np.uint8)
    losses = bank.rows.new_empty((UPDATES, 3, 2))
    trials = dict(origin=np.empty(PROBES, np.int64), ids=np.empty((PROBES, 4), np.uint8),
                  errors=np.empty((PROBES, 4), np.float32), after=np.empty((PROBES, 3), np.uint8),
                  swap=np.empty(PROBES, np.int8))
    samples, sample_indices = [], []
    n = 0

    def save(tick):
        correction.check_base(codec, original)
        current = torch.from_numpy(np.bincount(ids[:trainer.count].ravel(), minlength=size))
        if not torch.equal(current, bank.steps.cpu()) or trainer.count != tick//500*VALID:
            raise ValueError("Lost private update or skipped window")
        C.save(run / f"{tick}.pt", dict(**base, tick=tick, updates=trainer.count, steps=current,
               weights=bank.rows[:, 0].contiguous().cpu(), active=torch.tensor(active)))
        if tick in TRACE:
            if n != tick//500*30-1:
                raise ValueError("Missing contest")
            archive(run / f"training_{tick}.npz", starts=starts[:trainer.count], ids=ids[:trainer.count],
                    losses=losses[:trainer.count].cpu().numpy())
            archive(run / f"contests_{tick}.npz", **{k: v[:n] for k, v in trials.items()})
            archive(run / f"samples_{tick}.npz", indices=np.array(sample_indices), pixels=np.stack(samples))
            C.save(run / f"optimizers_{tick}.pt", dict(steps=current, moments=bank.rows[:, 1:].contiguous().cpu()))
        prefix = inputs.hexdigest() if tick else hashlib.sha256(frames[:32]).hexdigest()
        (run / f"ready_{tick}").write_text(prefix+"\n")

    begin = time.monotonic()
    with (run / "metrics.jsonl").open("x") as log:
        for ep, (domain, frames) in enumerate(stream(cache, seed, corpus)):
            if domain != batch_names[ep]:
                raise ValueError("Unexpected world")
            video = torch.from_numpy(frames).cuda()
            if ep == 0:
                initial = trainer.predict(video[None, :24], torch.arange(size, device="cuda"))
                scores = errors(initial, video[None, 24:32])
                active = selection(scores)
                archive(run / "calibration.npz", errors=scores, selected=np.array(active), pixels=initial.cpu().numpy())
                save(0)
                trainer.ids.copy_(torch.tensor(active, device="cuda"))
            inputs.update(frames)
            for t in range(23, 500):
                if (t-23) % PERIOD == 0 and (ep or t != 23):
                    entrants = [*active, policy.outsider(active)]
                    forecast = trainer.predict(video[None, t-23:t+1], torch.tensor(entrants, device="cuda"))
                if t < 31:
                    continue
                j = trainer.count
                ids[j] = active
                losses[j].copy_(trainer.step(video[None, t-31:t+1]))
                if (t-31) % PERIOD == 0 and j:
                    scores = errors(forecast, video[None, t-7:t+1])
                    active, slot = policy.verdict(entrants, scores)
                    if n % 500 == 0:
                        samples.append(forecast.cpu().numpy())
                        sample_indices.append(n)
                    trials["origin"][n] = ep*500+t-8
                    trials["ids"][n], trials["errors"][n] = entrants, scores
                    trials["after"][n], trials["swap"][n] = active, slot
                    trainer.ids.copy_(torch.tensor(active, device="cuda"))
                    n += 1
            tick = (ep+1)*500
            if tick % 1000 == 0:
                j = trainer.count
                part = losses[j-938:j].cpu().numpy()
                if not np.isfinite(part).all():
                    raise ArithmeticError("Non-finite loss")
                row = dict(tick=tick, domain=domain, updates=j, contests=n, elapsed=time.monotonic()-begin,
                           counts=np.bincount(ids[j-938:j].ravel(), minlength=size).tolist(),
                           losses=part.mean((0, 1)).tolist(), peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, j, domain, round(j/row["elapsed"], 1), "updates/s", flush=True)
            if tick in STEPS:
                save(tick)


def parity(vision, corpus, seed, device="cuda", size=20):
    """Check the vm-00218 updates with the new vision interface and a training passage."""
    codec, template, bank, _, _ = create(vision, seed, device, size)
    gpu = bank.rows.is_cuda
    tr = Trainer(codec, template, bank, graph=gpu)
    direct, optimizers = [], []
    for row, counter in zip(bank.rows, bank.steps):
        net = copy.deepcopy(template).requires_grad_(True)
        M.bind(row[0].clone(), net.parameters())
        opt = M.adam(net.parameters(), gpu)
        offset = 0
        for p in net.parameters():
            stop = offset + p.numel()
            opt.state[p] = dict(step=counter.clone(), exp_avg=row[1, offset:stop].clone().view_as(p),
                                exp_avg_sq=row[2, offset:stop].clone().view_as(p))
            offset = stop
        direct.append(net)
        optimizers.append(opt)
    video = torch.from_numpy(PrintedWorld("train", 16, corpus).episode(0)).to(device)
    groups = [(1, 4, 2, 7), (7, 1, 9, 4), (19, 2, 4, 1), (1, 7, 2, 9)]
    if size == 4:
        groups = [(0, 1, 3, 2), (2, 1, 3, 0), (1, 0, 2, 3), (3, 2, 0, 1)]
    for t in range(32):
        group = groups[t//8]
        window = video[None, t:t+32]
        z = codec.codes(window[:, :24])
        if not t % 8:
            with torch.no_grad():
                actual = tr.predict(window[:, :24], torch.tensor(group, device=device))
                # Match the frozen inference path, including parameter gradient flags.
                pred = torch.cat([direct[i].requires_grad_(False).ahead_block(z) for i in group])
                for i in group:
                    direct[i].requires_grad_(True)
                torch.testing.assert_close(actual, codec.paint(z[:, -1:]+pred), atol=0, rtol=0)
        tr.ids.copy_(torch.tensor(group[:3], device=device))
        got = tr.step(window)
        nxt = z[:, -1:]+torch.cat([direct[i].ahead_block(z) for i in group[:3]])
        code = (nxt-codec.codes(window[:, 24:])).square().flatten(1).mean(1)
        pixel = (codec.paint(nxt)-window[:, 24:].float()/255.).square().flatten(1).mean(1)
        reference = torch.stack((code, pixel), 1)
        torch.testing.assert_close(got, reference.detach(), atol=0, rtol=0)
        reference.sum().backward()
        for i in group[:3]:
            optimizers[i].step()
            optimizers[i].zero_grad(set_to_none=True)
    for i, (net, opt) in enumerate(zip(direct, optimizers)):
        torch.testing.assert_close(M.flat(net.parameters()), bank.rows[i, 0], atol=0, rtol=0)
        for j, key in enumerate(("exp_avg", "exp_avg_sq"), 1):
            expected = M.flat(opt.state[p][key] for p in net.parameters())
            torch.testing.assert_close(expected, bank.rows[i, j], atol=0, rtol=0)
        if any(opt.state[p]["step"] != bank.steps[i] for p in net.parameters()):
            raise ValueError("Private Adam step changed")
    print("Matched 32 independent updates, challenger forecasts, weights, clocks and AdamW histories", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "cache"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(1, 2), required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--size", type=int, choices=(4, 20), default=20)
    parser.add_argument("--parity", action="store_true")
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.vision, args.corpus, args.seed, size=args.size)
        else:
            train(args.out, args.vision, args.cache, args.seed, args.corpus, args.size)
