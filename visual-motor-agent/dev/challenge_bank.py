"""Task 00233. Three independent learners and one read-only challenger."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

import correction_model as correction
import latest_model as V
import twenty_model as M
from twenty_model import C, W

ARMS = ("Warm", "Cold", "WarmRandom", "ColdRandom")
STEPS = tuple(1000*j for j in (0, 1, 5, 10, 20, 35, 40, 45, 50, 55, 60, 120, 240, 360,
                                395, 400, 405, 410, 415, 420))
END, WIDTH, PERIOD, VALID = STEPS[-1], 32, 16, 469
UPDATES = END//500 * VALID
PROBES = END//500 * 30 - 1


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def archive(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def ranks(ids, errors):
    if len(set(ids)) != len(ids) or not np.isfinite(errors).all():
        raise ValueError("Invalid forecast contest")
    return sorted(range(len(ids)), key=lambda j: (errors[j], ids[j]))


def selection(errors):
    if len(errors) not in (4, 20):
        raise ValueError("Unexpected calibration size")
    order = ranks(list(range(len(errors))), errors)
    return [order[0], order[1], order[-1]]


class Policy:
    """Randomize only the order of trials and, in the control, which incumbent is displaced."""
    def __init__(self, seed, size=20):
        if size not in (4, 20):
            raise ValueError("Expected a bank of four or twenty")
        self.size = size
        self.rng = np.random.default_rng([233, seed])
        self.replace = np.random.default_rng([233, seed, 1])
        self.queue = []

    def outsider(self, active):
        if not self.queue:
            self.queue = self.rng.permutation([i for i in range(self.size) if i not in active]).tolist()
        return self.queue.pop()

    def verdict(self, ids, errors, *, intervention=None):
        order = ranks(ids[:3], errors[:3])
        if intervention is None:
            slot = 0 if errors[3] < errors[order[0]] else 2 if errors[3] > errors[order[2]] else -1
        else:
            slot = int(self.replace.integers(3)) if intervention else -1
        if slot != -1:
            order[slot] = 3
            self.queue.clear()
        order.sort(key=lambda i: (errors[i], ids[i]))
        return [ids[i] for i in order], slot


class Events:
    """Read only finished 1k blocks of the corresponding policy, including when it is still running."""
    def __init__(self, source):
        self.source = source
        self.position = 0

    def block(self, tick):
        while True:
            with (self.source / "metrics.jsonl").open() as f:
                f.seek(self.position)
                line = f.readline()
                if line.endswith("\n"):
                    data = json.loads(line)
                    if data["tick"] != tick+1000 or len(data["swaps"]) != 60-int(tick == 0):
                        raise ValueError("Mismatched intervention block")
                    self.position = f.tell()
                    return iter(data["swaps"])
            if self.source.with_suffix(".status").exists():
                raise ValueError("Missing policy events")
            time.sleep(.5)


def create(previous, clock, arm, seed, device):
    codec, template, _, base_hash = M.initial(previous, "Solo", seed, device)
    bank = M.Bank(template, 20, 3)
    files = {}
    if arm.startswith("Warm"):
        folder = clock / f"Clock_s{seed}"
        entries = (line.split(maxsplit=1) for line in (clock / "SHA256RESULT").read_text().splitlines())
        expected = {Path(p): h for h, p in entries}
        for f in ("60000.pt", "optimizers_60000.pt", "training_60000.npz", "info.json"):
            files[f] = digest(folder / f)
            if files[f] != expected[Path(folder.name)/f]:
                raise ValueError("Changed Clock source")
        ref = json.loads((folder / "info.json").read_text())
        w = torch.load(folder / "60000.pt", map_location="cpu", weights_only=True)
        opt = torch.load(folder / "optimizers_60000.pt", map_location="cpu", weights_only=True)
        expected = dict(arm="Clock", seed=seed, tick=60000, updates=56280, period=16, base_sha256=base_hash)
        if (any(w[k] != v for k, v in expected.items()) or ref["model"] != codec.cfg
                or ref["lr"] != M.LR or opt["gate"] is not None):
            raise ValueError("Wrong Clock initialization")
        with np.load(folder / "training_60000.npz") as f:
            counts = np.bincount(f["ids"].ravel(), minlength=20)
        for data in (w, opt):
            np.testing.assert_array_equal(data["steps"].numpy(), counts)
        bank.rows[:, 0].copy_(w["weights"])
        bank.rows[:, 1:].copy_(opt["moments"])
        bank.steps.copy_(opt["steps"])
    elif arm.startswith("Cold"):
        # The model constructor initializes positional embeddings, attention and MLPs.
        # Each predictor has its own draw. Discard all newly constructed codec weights.
        with torch.random.fork_rng(devices=[]):
            gen = torch.Generator().manual_seed(23300+seed)
            torch.set_rng_state(gen.get_state())
            for row in bank.rows:
                net = C.L.Model(codec.cfg).predictor
                row[0].copy_(M.flat(net.parameters()).detach())
    else:
        raise ValueError("Unknown initialization")
    hashes = [hashlib.sha256(row.cpu().numpy()).hexdigest() for row in bank.rows[:, 0]]
    if len(set(hashes)) != 20:
        raise ValueError("Identical predictors")
    return codec, template, bank, base_hash, files, hashes


class Trainer:
    def __init__(self, codec, template, bank, *, graph=True):
        self.codec, self.bank = codec, bank
        device = bank.rows.device
        self.batch = torch.empty((1, WIDTH, 64, 64), device=device, dtype=torch.uint8)
        self.ids = torch.empty(3, device=device, dtype=torch.long)
        self.graph, self.capture, self.count = graph, None, 0
        self.readers = [copy.deepcopy(template).requires_grad_(False) for _ in range(4)]
        self.buffers = bank.rows.new_empty((4, bank.rows.shape[2]))
        for row, net in zip(self.buffers, self.readers):
            M.bind(row, net.parameters())

    @torch.no_grad()
    def predict(self, history, ids):
        """Issue contest predictions without receiving any targets or touching the Adam slots."""
        if history.shape != (1, 24, 64, 64) or len(ids) not in (4, 20):
            raise ValueError("Expected a complete observed history and a contest")
        past = self.codec.codes(history)
        outputs = []
        for block in ids.split(4):
            torch.index_select(self.bank.rows[:, 0], 0, block, out=self.buffers)
            nxt = past[:, -1:] + torch.cat([net.ahead_block(past) for net in self.readers])
            outputs.append(self.codec.paint(nxt))
        return torch.cat(outputs)

    def update(self):
        b = self.bank
        torch.index_select(b.rows, 0, self.ids, out=b.work)
        torch.index_select(b.steps, 0, self.ids, out=b.clocks)
        past = self.codec.codes(self.batch[:, :24])
        target = self.batch[:, 24:]
        nxt = past[:, -1:] + torch.cat([net.ahead_block(past) for net in b.slots])
        code = (nxt-self.codec.codes(target)).square().flatten(1).mean(1)
        pixel = (self.codec.paint(nxt)-target.float()/255.).square().flatten(1).mean(1)
        losses = torch.stack((code, pixel), 1)
        losses.sum().backward()
        b.advance(self.ids)
        return losses.detach()

    def step(self, window):
        if window.shape != self.batch.shape or window.dtype != torch.uint8:
            raise ValueError("Expected one 32-frame training window")
        self.batch.copy_(window)
        self.count += 1
        if self.count <= 5 or not self.graph:
            return self.update()
        if self.capture is None:
            self.capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.capture, stream=torch.cuda.current_stream()):
                self.result = self.update()
        self.capture.replay()
        return self.result


def errors(forecast, future):
    return (forecast-future.float()/255.).square().flatten(1).mean(1).cpu().numpy()


def train(out, previous, latest, clock, arm, seed):
    run = out / f"{arm}_s{seed}"
    run.mkdir(parents=True, exist_ok=False)
    codec, template, bank, base_hash, source, hashes = create(previous, clock, arm, seed, "cuda")
    original = {k: x.cpu() for k, x in codec.state_dict().items()}
    trainer = Trainer(codec, template, bank)
    policy = Policy(seed)
    reference = latest / f"Latest_s{seed}"
    tape = json.loads((reference / "info.json").read_text())
    starts = np.load(reference / "starts.npy")[56280:]-60000
    valid = np.arange(END)
    np.testing.assert_array_equal(starts, valid[valid % 500 < VALID], strict=True)
    stream = hashlib.sha256()
    for i in range(120):
        stream.update(V.episode(seed, i))
    if tape["prefix"] != stream.hexdigest():
        raise ValueError("Incompatible vm-00212 tape")
    base = dict(arm=arm, seed=seed, base_sha256=base_hash)
    counts = bank.steps.cpu().long()
    info = dict(**base, source=source, model=codec.cfg, steps=STEPS, batch=1, lr=M.LR, period=PERIOD,
                prefix=tape["prefix"], frames=tape["frames"], bank=20, active=3, challenger=1,
                initial_steps=counts.tolist(), initial_hashes=hashes, per_predictor=bank.rows.shape[-1],
                frozen=C.L.n_params(codec), device=torch.cuda.get_device_name(),
                torch=str(torch.__version__), cuda=torch.version.cuda)
    C.json_file(run / "info.json", info)
    events = Events(out / f"{arm[:-6]}_s{seed}") if arm.endswith("Random") else None
    ids = np.empty((UPDATES, 3), np.uint8)
    losses = bank.rows.new_empty((UPDATES, 3, 2))
    trials = dict(origin=np.empty(PROBES, np.int64), ids=np.empty((PROBES, 4), np.uint8),
                  errors=np.empty((PROBES, 4), np.float32), after=np.empty((PROBES, 3), np.uint8),
                  swap=np.empty(PROBES, np.int8))
    samples, sample_indices = [], []
    n = 0

    def save(tick):
        correction.check_base(codec, original)
        current = counts+torch.from_numpy(np.bincount(ids[:trainer.count].ravel(), minlength=20))
        if not torch.equal(current, bank.steps.cpu()) or trainer.count != tick//500*VALID:
            raise ValueError("Lost private update or skipped window")
        C.save(run / f"{tick}.pt", dict(**base, tick=tick, updates=trainer.count, steps=current,
               weights=bank.rows[:, 0].contiguous().cpu(), active=torch.tensor(active)))
        if tick in (60000, END):
            if n != tick//500*30-1:
                raise ValueError("Missing contest")
            archive(run / f"training_{tick}.npz", starts=starts[:trainer.count], ids=ids[:trainer.count],
                    losses=losses[:trainer.count].cpu().numpy())
            archive(run / f"contests_{tick}.npz", **{k: v[:n] for k, v in trials.items()})
            archive(run / f"samples_{tick}.npz", indices=np.array(sample_indices), pixels=np.stack(samples))
            C.save(run / f"optimizers_{tick}.pt", dict(steps=current, moments=bank.rows[:, 1:].contiguous().cpu()))
            (run / f"ready_{tick}").write_text("ok\n")

    begin = time.monotonic()
    all_ids = torch.arange(20, device="cuda")
    with (run / "metrics.jsonl").open("x") as log:
        for ep in range(END//500):
            if ep % 2 == 0:
                block_start = n
                block = events.block(ep*500) if events else None
            frames = V.episode(seed, ep+120)
            stream.update(frames)
            video = torch.from_numpy(frames).cuda()
            if ep == 0:
                initial = trainer.predict(video[None, :24], all_ids)
                scores = errors(initial, video[None, 24:32])
                active = selection(scores)
                archive(run / "calibration.npz", errors=scores, selected=np.array(active), pixels=initial.cpu().numpy())
                save(0)
                trainer.ids.copy_(torch.tensor(active, device="cuda"))
            # A forecast issued at observation t sees no updates ending at t or later.
            # Its verdict follows the update at t+8. Nothing crosses an episode boundary.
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
                    active, slot = policy.verdict(entrants, scores, intervention=next(block) if events else None)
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
                if events and next(block, None) is not None:
                    raise ValueError("Extra events")
                j = trainer.count
                part = losses[j-938:j].cpu().numpy()
                if not np.isfinite(part).all():
                    raise ArithmeticError("Non-finite loss")
                swaps = (trials["swap"][block_start:n] >= 0).tolist()
                row = dict(tick=tick, updates=j, contests=n, swaps=swaps, elapsed=time.monotonic()-begin,
                           counts=np.bincount(ids[j-938:j].ravel(), minlength=20).tolist(),
                           losses=part.mean((0, 1)).tolist(), peak_bytes=torch.cuda.max_memory_allocated())
                print(json.dumps(row, allow_nan=False), file=log, flush=True)
                print(run.name, tick, j, round(j/row["elapsed"], 1), "updates/s", flush=True)
            if tick == END and stream.hexdigest() != tape["frames"]:
                raise ValueError("Wrong episode sequence")
            if tick in STEPS:
                save(tick)


def parity(previous, clock, seed, device="cuda"):
    """Exercise one graph across rotations, including previously inactive private moments."""
    codec, template, bank, _, _, _ = create(previous, clock, "Warm", seed, device)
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
    video = torch.from_numpy(V.episode(seed, 120)).to(device)
    groups = [(1, 4, 2, 7), (7, 1, 9, 4), (19, 2, 4, 1), (1, 7, 2, 9)]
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
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("previous", "clock", "latest", "out"):
        p.add_argument("--"+name, type=Path, required=name in ("previous", "clock"))
    p.add_argument("--seed", type=int, choices=W.TRAIN_SEEDS, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--parity", action="store_true")
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    with torch.cuda.stream(torch.cuda.Stream()):
        if args.parity:
            parity(args.previous, args.clock, args.seed)
        elif args.out and args.latest and args.arm:
            train(args.out, args.previous, args.latest, args.clock, args.arm, args.seed)
        else:
            p.error("Specify --arm, --out and --latest")
