"""C113. Two stages of local cross-attention on synthetic marker images."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

CORNERS = ("NW", "NE", "SW", "SE")
ROUTES = ("top", "bottom", "left", "right", "down", "up")
PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (2, 1))
BROKEN = tuple((a, next(c for c in range(4) if c not in (a, b))) for a, b in PAIRS)
QUADS = ((0, 1, 4, 5), (2, 3, 6, 7), (8, 9, 12, 13), (10, 11, 14, 15))
TRUTH = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype(np.int8)
SEEDS = (11301, 11302)
ARMS = ("Contrast", "Random", "Linear")
STEPS = (0, 64, 256, 768)


def scenes(seed, n, parity, balanced=True):
    """One background and four offsets per scene. Render all 16 assignments."""
    rng = np.random.default_rng(seed)
    offsets = np.array([(y, x) for y in range(5) for x in range(5)
                        if (x+y) % 2 == parity])
    if balanced:
        if n % len(offsets):
            raise ValueError("an incomplete pose cycle")
        ids = np.repeat(np.arange(len(offsets)), n // len(offsets))
        use = np.stack([rng.permutation(ids) for _ in CORNERS], axis=1)
    else:
        use = rng.integers(len(offsets), size=(n, 4))
    return rng.uniform(-.1, .1, (n, 40, 40)).astype(np.float32), offsets[use]


def render(background, offsets):
    n = len(background)
    images = np.repeat(background[:, None], 16, axis=1)
    for k in range(4):
        yy = 8 + 16 * (k // 2) + offsets[:, k, 0]
        xx = 8 + 16 * (k % 2) + offsets[:, k, 1]
        for dy in range(4):
            for dx in range(4):
                images[np.arange(n), :, yy+dy, xx+dx] = (1 - 2*TRUTH[:, k]) * (1 if dy < 2 else -1)
    bits = np.tile(TRUTH, (n, 1))
    target = np.stack([bits[:, i] ^ bits[:, j] for i, j in PAIRS], axis=-1)
    return images.reshape(-1, 40, 40), bits, target


def patches(images):
    return images.unfold(1, 16, 8).unfold(2, 16, 8).reshape(len(images), 16, 256)


class Block(nn.Module):
    """Two queries from a single state. Tokens supply the fixed keys and values."""
    def __init__(self):
        super().__init__()
        self.q = nn.Linear(6, 6)
        self.mix = nn.Linear(6, 6)
        self.ff = nn.Sequential(nn.Linear(6, 10), nn.ReLU(), nn.Linear(10, 6))
        for layer in (self.mix, self.ff[0], self.ff[2]):
            nn.init.zeros_(layer.bias)

    def forward(self, state, keys, values):
        queries = self.q(state).view(-1, 2, 3)
        weights = torch.bmm(queries, keys.transpose(1, 2)).softmax(-1)
        read = torch.bmm(weights, values).flatten(1)
        state = state + self.mix(read)
        return state + self.ff(state)


class Cell(nn.Module):
    def __init__(self, outputs):
        super().__init__()
        self.start = nn.Parameter(torch.zeros(6))
        self.blocks = nn.ModuleList([Block(), Block()])
        self.out = nn.Linear(6, outputs)
        nn.init.zeros_(self.out.bias)

    def forward(self, keys, values):
        state = self.start.expand(len(keys), -1)
        for block in self.blocks:
            state = block(state, keys, values)
        return self.out(state)


class Network(nn.Module):
    def __init__(self, arm, seed):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        torch.manual_seed(seed)
        self.receiver = Cell(1)  # identical starting receiver, even with a different sender
        self.sender = nn.Linear(256, 3) if arm == "Linear" else Cell(3)
        if arm == "Contrast":
            with torch.no_grad():
                self.sender.blocks[0].q.bias.copy_(torch.tensor([5., 0., 0., -5., 0., 0.]))
        axis = (torch.arange(16) - 7.5) / 8
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("xy", torch.stack([x.flatten(), y.flatten()], dim=-1), persistent=False)
        # Keep absolute intensity small in the read values. Keys retain unit contrast.
        self.register_buffer("scale", torch.tensor([1/16, 1., 1.]), persistent=False)
        groups = [QUADS[a] + QUADS[b] for a, b in PAIRS + BROKEN]
        self.register_buffer("groups", torch.tensor(groups), persistent=False)

    def encode(self, image):
        p = patches(image)
        if isinstance(self.sender, nn.Linear):
            return self.sender(p)
        raw = p.reshape(-1, 256, 1)
        keys = torch.cat([raw, self.xy.expand(len(raw), -1, -1)], dim=-1)
        return self.sender(keys, keys * self.scale).reshape(len(p), 16, 3)

    def compare(self, plane, all_routes=False):
        groups = self.groups if all_routes else self.groups[:4]
        tokens = plane[:, groups].reshape(-1, 8, 3)
        return self.receiver(tokens, tokens).reshape(len(plane), -1)

    def forward(self, image):
        return self.compare(self.encode(image))


@torch.no_grad()
def oracle():
    """Express the sign of a difference of centers, then compare signs by averaging."""
    model = Network("Contrast", 11300)
    for p in model.parameters():
        p.zero_()
    sender, receiver = model.sender, model.receiver
    first = sender.blocks[0]
    first.q.bias[:] = torch.tensor([8., 0., 0., -8., 0., 0.])
    first.mix.weight[0, 2] = 1.
    first.mix.weight[0, 5] = -1.
    sender.out.weight[0, 0] = 1.
    second = receiver.blocks[0]
    second.mix.weight[0, 0] = 1.
    second.ff[0].weight[0, 0] = 1.
    second.ff[0].weight[1, 0] = -1.
    second.ff[2].weight[1, :2] = 1.
    receiver.out.weight[0, 1] = -1.
    receiver.out.bias[0] = 1/8
    return model.eval()


def read_pixels(images):
    """Setup only. Inspect the uppermost saturated row of each inner tile."""
    bits = []
    for y, x in ((8, 8), (8, 24), (24, 8), (24, 24)):
        crop = images[:, y:y+8, x:x+8].reshape(len(images), -1)
        mask = abs(crop) == 1
        if not (mask.sum(1) == 16).all():
            raise ValueError("incomplete marker")
        bits.append(crop[np.arange(len(images)), mask.argmax(1)] < 0)
    return np.stack(bits, axis=1)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save_json(dest, obj):
    dest.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def weights(model):
    return {key: value.detach().cpu().numpy().copy() for key, value in model.state_dict().items()}


@torch.no_grad()
def predict(model, images):
    planes, logits = [], []
    for start in range(0, len(images), 64):
        plane = model.encode(images[start:start+64])
        planes.append(plane)
        logits.append(model.compare(plane, all_routes=True))
    return torch.cat(planes).cpu().numpy(), torch.cat(logits).cpu().numpy()


def setup(out, spec, device):
    model = oracle().to(device)
    np.savez(out / "oracle.npz", **weights(model))
    rows = []

    def record(metric, group, values):
        values = np.asarray(values)
        rows.append(dict(metric=metric, group=group, count=values.size, value=float(values.mean())))

    for parity, (split, n) in enumerate((("even", 26), ("odd", 24))):
        bg, offsets = scenes(11300, n, parity)
        images, bits, target = render(bg, offsets)
        frames = torch.from_numpy(images).to(device)
        plane, logits = predict(model, frames)
        np.savez(out / (split + ".npz"), background=bg, offsets=offsets,
                 images=images, bits=bits, target=target, plane=plane, logits=logits,
                 patches_hash=digest(patches(frames).cpu().numpy().tobytes()))
        answers = logits[:, :6] >= 0
        for k, corner in enumerate(CORNERS):
            visible = plane[:, QUADS[k], 0] >= 0
            record("all four messages correct", split+" "+corner, (visible == bits[:, k:k+1]).all(1))
            flipped = answers[np.arange(len(images)) ^ (1 << k)]
            expected = [k in pair for pair in PAIRS]
            record("correct response to one flip", split+" "+corner, ((flipped ^ answers) == expected).all(1))
        for k, (route, (i, j)) in enumerate(zip(ROUTES, PAIRS)):
            classes = bits[:, i]*2 + bits[:, j]
            groups = [(answers[:, k] == target[:, k])[classes == c] for c in range(4)]
            rows.append(dict(metric="worst ordered pair accuracy", group=split+" "+route,
                             count=min(map(len, groups)), value=min(float(x.mean()) for x in groups)))
            record("broken accuracy", split+" "+route, (logits[:, k+6] >= 0) == target[:, k])
        slices = np.stack([images[:, y:y+16, x:x+16].reshape(len(images), -1)
                           for y in (0, 8, 16, 24) for x in (0, 8, 16, 24)], axis=1)
        record("pixel slices agree", split, (patches(frames).cpu().numpy() == slices).all(-1))
        read = read_pixels(images)
        decoded = np.stack([read[:, a] ^ read[:, b] for a, b in PAIRS], axis=1)
        record("all pixel-derived labels correct", split, (bits == read).all(1) & (decoded == target).all(1))
        record("placements covered twice", split,
               [np.all(offsets[:, k] == (y, x), axis=1).sum() == 2
                for k in range(4) for y in range(5) for x in range(5) if (x+y) % 2 == parity])
        print(split, "lowest correct logit margin", float((logits[:, :6] * (2*target-1)).min()))
    save_json(out / "evidence.json", dict(spec_sha256=digest(spec.read_bytes()), observations=rows))


def score(logits, bits, target):
    correct = (logits[:, :6] >= 0) == target
    broken = (logits[:, 6:] >= 0) == target
    groups = []
    for k, (i, j) in enumerate(PAIRS):
        classes = bits[:, i]*2 + bits[:, j]
        groups.append([int(correct[classes == c, k].sum()) for c in range(4)])
    return dict(sides=int(correct[:, :4].sum()), whole=int(correct[:, :4].all(1).sum()),
                diagonal=int(correct[:, 4:].sum()), group_correct=groups, worst=min(map(min, groups[:4])),
                broken=broken.sum(0).tolist(), passed=bool(correct[:, :4].mean() >= .99
                    and correct[:, :4].all(1).mean() >= .96 and min(map(min, groups[:4])) >= .95*len(bits)/4
                    and (broken[:, :4].mean(0) == .5).all()))


def fit(out, seed, arm, train, held, device):
    model = Network(arm, seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    held_images, bits, target = held
    frames = torch.from_numpy(held_images).to(device)
    prefix = f"{seed}_{arm}"
    np.savez(out / (prefix + "_start.npz"), **weights(model))
    count = lambda module: sum(p.numel() for p in module.parameters())
    record = dict(sender=count(model.sender), receiver=count(model.receiver), scores={})
    losses = []
    mistakes = []
    predictions = {}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            plane, logits = predict(model.eval(), frames)
            if not np.isfinite(logits).all() or not np.isfinite(plane).all():
                raise ValueError("non-finite evaluation")
            predictions[f"logits_{step}"] = logits
            record["scores"][step] = check = score(logits, bits, target)
            print(seed, arm, step, "sides", check["sides"], "whole", check["whole"],
                  "worst", check["worst"], "diagonal", check["diagonal"], "broken", check["broken"])
            if step == STEPS[-1]:
                predictions["plane"] = plane
                break
        batch = slice(4*step, 4*step+4)
        images, _, labels = render(train[0][batch], train[1][batch])
        x = torch.from_numpy(images).to(device)
        y = torch.from_numpy(labels[:, :4]).to(device, dtype=torch.float32)
        model.train()
        opt.zero_grad(set_to_none=True)
        guess = model(x)
        loss = F.binary_cross_entropy_with_logits(guess, y)
        losses.append(loss.detach())
        mistakes.append(((guess.detach() >= 0) != y).sum())
        loss.backward()
        opt.step()
    losses = torch.stack(losses).cpu().numpy()
    if not np.isfinite(losses).all():
        raise ValueError("non-finite loss")
    wrong = torch.stack(mistakes).cpu().numpy()
    record.update(seconds=time.perf_counter()-started, peak_allocated=torch.cuda.max_memory_allocated(),
                  live_errors=int(wrong.sum()), n_updates=len(losses),
                  optimizer_scalars=sum(t.numel() for state in opt.state.values() for t in state.values()))
    np.savez(out / (prefix + "_final.npz"), **weights(model))
    np.savez(out / (prefix + "_pred.npz"), **predictions, losses=losses, mistakes=wrong)
    return record


def run(out, device):
    summary = {}
    for seed in SEEDS:
        train = scenes(seed+10000, 4*STEPS[-1], 0, balanced=False)
        bg, offsets = scenes(seed+20000, 120, 1)
        held = render(bg, offsets)
        np.savez(out / f"{seed}_data.npz", background=bg, offsets=offsets, train_offsets=train[1],
                 train_bg_hash=digest(train[0].tobytes()), bits=held[1], target=held[2])
        summary[seed] = {}
        for arm in ARMS:
            summary[seed][arm] = fit(out, seed, arm, train, held, device)
            save_json(out / "progress.json", summary)
    save_json(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("isolate the RTX 3090")
    source = digest(Path(__file__).read_bytes())
    spec_hash = digest(args.spec.read_bytes())
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=source, spec_sha256=spec_hash)
    if args.stage == "setup":
        args.out.mkdir(exist_ok=False, parents=True)
    else:
        earlier = json.loads((args.out / "setup.json").read_text())
        if any(info[k] != earlier[k] for k in info if k not in ("command", "revision")):
            raise RuntimeError("configuration changed after setup")
        if not (args.out / "setup_verified.json").exists():
            raise RuntimeError("verify setup first")
    with (args.out / (args.stage+".json")).open("x") as handle:
        json.dump(info, handle, indent=2)
    if args.stage == "setup":
        setup(args.out, args.spec, device)
    else:
        run(args.out, device)
