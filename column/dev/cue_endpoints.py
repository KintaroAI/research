"""C114. Infer endpoint addresses from two cue images and comparison feedback."""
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

import patch_logic as p

SEEDS = (11401, 11402)
ARMS = ("Contrast", "Linear")
KEY = {11401: (2, 0, 3, 1), 11402: (3, 2, 0, 1)}  # renderer and evaluator only
ORDERS = np.array([order for pair in p.PAIRS for order in (pair, pair[::-1])])
EXCHANGE = np.arange(12) ^ 2
GROUPS = {"sides": slice(0, 8), "diagonals": slice(8, 12)}
STEPS = (0, 16, 64, 256, 512)


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def data(marker_seed, cue_seed, n, odd, train=False):
    """Draw independent position cycles for the four markers and four symbols."""
    background, offsets = p.scenes(marker_seed, n, odd, balanced=not train)
    rng = np.random.default_rng(cue_seed)
    legal = np.argwhere(np.indices((5, 5)).sum(0) % 2 == odd)
    if train:
        ids = rng.integers(len(legal), size=(n, 4))
    else:
        cycle = np.repeat(np.arange(len(legal)), n//len(legal))
        ids = np.stack([rng.permutation(cycle) for _ in range(4)], axis=-1)
    cue_bg = rng.uniform(-.1, .1, (n, 4, 16, 16)).astype(np.float32)
    return dict(bg=background, positions=offsets, cue_bg=cue_bg, cue_positions=legal[ids])


def render(batch, train=False):
    """Render one board bank and one independent strip of symbols per scene."""
    n = len(batch["bg"])
    images = np.repeat(batch["bg"][:, None], 16, 1)
    tiles = batch["cue_bg"].copy()
    for k in range(4):
        y, x = batch["positions"][:, k].T
        yy, xx = batch["cue_positions"][:, k].T
        for a in range(4):
            for b in range(4):
                row = y + a + 8 + 16*(k//2)
                col = x + b + 8 + 16*(k%2)
                images[np.arange(n), :, row, col] = (1-2*p.TRUTH[:, k]) * (1 if a < 2 else -1)
                positive = (a < 2, a >= 2, b < 2, b >= 2)[k]
                tiles[np.arange(n), k, yy+4+a, xx+4+b] = 1. if positive else -1.
    order = ORDERS[:8] if train else ORDERS
    labels = p.TRUTH[:, order[:, 0]] ^ p.TRUTH[:, order[:, 1]]
    return images, tiles, np.broadcast_to(labels, (n, *labels.shape)).copy()


def requests(tiles, seed, train=False):
    order = ORDERS[:8] if train else ORDERS
    return tiles[:, np.asarray(KEY[seed])[order]]


class CueReader(nn.Module):
    """No board, request number, other symbol or target in a tile's score."""
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.cue = p.Cell(4)
        with torch.no_grad():
            self.cue.blocks[0].q.bias.copy_(torch.tensor([5., 0., 0., -5., 0., 0.]))
        row, col = torch.meshgrid(*(2 * [(torch.arange(16)-7.5)/8]), indexing="ij")
        self.register_buffer("xy", torch.stack([col.flatten(), row.flatten()], 1), persistent=False)
        self.register_buffer("scale", torch.tensor([1/16, 1., 1.]), persistent=False)

    def forward(self, tiles):
        raw = tiles.reshape(-1, 256, 1)
        keys = torch.cat([raw, self.xy.expand(len(raw), -1, -1)], -1)
        return self.cue(keys, keys * self.scale).reshape(*tiles.shape[:-2], 4)


@torch.no_grad()
def oracle(seed):
    cell = CueReader(11400)
    for param in cell.parameters():
        param.zero_()
    first = cell.cue.blocks[0]
    first.q.bias.copy_(torch.tensor([8., 0., 0., -8., 0., 0.]))
    first.mix.weight[0, 2], first.mix.weight[0, 5] = 1., -1.  # white minus black y
    first.mix.weight[1, 1], first.mix.weight[1, 4] = 1., -1.  # white minus black x
    for address, symbol in enumerate(KEY[seed]):
        cell.cue.out.weight[address, symbol//2] = 1. if symbol % 2 else -1.
    return cell.eval()


def frozen(base, seed, arm, spec, device):
    path = base / f"{seed-100}_{arm}_final.npz"
    if digest(path) != spec["weights"][path.name]:
        raise ValueError("C113 archive changed")
    model = p.Network(arm, seed-100)
    with np.load(path) as src:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in src.items()})
    return model.to(device).requires_grad_(False).eval()


def pair_scores(scores, train=False):
    choices = torch.as_tensor(ORDERS[:8] if train else ORDERS, device=scores.device)
    return scores[..., 0, choices[:, 0]] + scores[..., 1, choices[:, 1]]


def marginal_loss(routes, comparisons, answers):
    """For each requested answer sum its likelihood across all eight candidate sides."""
    if routes.shape[-1] != 8 or comparisons.shape[-1] != 4 or answers.shape[-1] != 8:
        raise ValueError("only side comparisons can be used during training")
    log_routes = routes.log_softmax(-1)[:, None, :, :]  # scene, 1, request, candidate
    sign = answers.float() * 2 - 1
    logits = comparisons.repeat_interleave(2, dim=-1)[:, :, None, :]
    likelihood = F.logsigmoid(sign[..., None] * logits)
    return -torch.logsumexp(log_routes + likelihood, dim=-1).mean()


def read_selected(model, plane, paths):
    """Run the frozen receiver on one selected pair per request, in C113's canonical order."""
    n, n_queries = paths.shape
    groups = model.groups[:6][paths//2]
    rows = torch.arange(n, device=paths.device)
    tokens = plane[rows[:, None, None, None], torch.arange(16, device=paths.device)[None, :, None, None],
                   groups[:, None, :, :]].reshape(-1, 8, 3)
    return model.receiver(tokens, tokens).reshape(n, 16, n_queries)


@torch.no_grad()
def evaluate(model, selector, plane, cues):
    scores = selector(cues)
    paths = pair_scores(scores).argmax(-1)
    logits = read_selected(model, plane, paths)
    # Exchange entire two-tile requests, keeping the original labels.
    swapped = pair_scores(selector(cues[:, EXCHANGE])).argmax(-1)
    damaged = read_selected(model, plane, swapped)
    return {k: v.cpu().numpy() for k, v in
            dict(scores=scores, paths=paths, logits=logits, swapped=swapped, damaged=damaged).items()}


def ordered_groups(correct):
    """One count per requested route and ordered input bits, including both presentation orders."""
    counts = []
    for k, (a, b) in enumerate(ORDERS):
        code = 2*p.TRUTH[:, a] + p.TRUTH[:, b]
        counts.append([int(correct[:, code == c, k].sum()) for c in range(4)])
    return counts


def score(evaluation, labels, fixed, symbols):
    """Count independent tile exposures once, and hard answers per marker assignment."""
    paths = evaluation["paths"]
    guessed = evaluation["logits"] >= 0
    swapped = evaluation["damaged"] >= 0
    correct = guessed == labels
    changed = labels != labels[..., EXCHANGE]
    responds = guessed != swapped
    counts = ordered_groups(correct)
    summary = dict(whole=int(correct.all(2).sum()), addresses=int(symbols.sum()), groups=counts)
    ok = summary["whole"] >= .96*len(paths)*16 and summary["addresses"] >= .99*len(paths)*4
    for name, sl in GROUPS.items():
        target = labels[..., sl]
        total = target.size
        hit = int(correct[..., sl].sum())
        wrong_wire = int((swapped[..., sl] == target).sum())
        top = int((fixed == target).sum())
        yes = target.sum(-1)
        best_blind = int(np.maximum(yes, target.shape[-1]-yes).sum())
        ordered = int((paths[:, sl] == np.arange(12)[sl]).sum())
        unordered = int((paths[:, sl]//2 == np.arange(12)[sl]//2).sum())
        alters = int((responds[..., sl] & changed[..., sl]).sum())
        preserves = int((~responds[..., sl] & ~changed[..., sl]).sum())
        worst = min(map(min, counts[sl]))
        summary[name] = dict(total=total, correct=hit, choices=total//16, ordered=ordered,
                             unordered=unordered, fixed=top, blind=best_blind, scrambled=wrong_wire,
                             changes=alters, unchanged=preserves, worst=worst)
        ok &= (hit >= total*.99 and ordered >= (total//16)*.99 and worst >= .95*len(paths)*4
               and hit-max(top, best_blind) >= total*.20 and .48 <= wrong_wire/total <= .52
               and alters >= total*.49)
    return dict(**summary, passed=bool(ok))


def encode(model, images, device):
    return torch.cat([model.encode(part) for part in
                      torch.from_numpy(images).to(device).flatten(0, 1).split(64)]).reshape(len(images), 16, 16, 3)


def marked_correct(plane, arm, seed):
    values = plane[..., 0]
    if arm == "Linear":
        predicted = values > 0
    else:
        predicted = values < (18 if seed == 11401 else 0)
    hits = [(predicted[..., group] == p.TRUTH[None, :, k:k+1]).all(-1)
            for k, group in enumerate(p.QUADS)]
    return np.stack(hits, -1)


def fixed_answers(net, plane):
    top = torch.zeros(len(plane), 1, device=plane.device, dtype=torch.long)
    return read_selected(net, plane, top).cpu().numpy() >= 0


def tile_hits(selector, tiles, seed, device):
    scores = selector(torch.from_numpy(tiles).to(device))
    return scores.argmax(-1).cpu().numpy() == np.argsort(KEY[seed])


@torch.no_grad()
def setup(args, spec, device):
    observations = []

    def observe(metric, group, value, count):
        observations.append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    for parity, (split, n) in enumerate((("even", 26), ("odd", 24))):
        source = data(11400, 14400, n, parity)
        images, tiles, labels = render(source)
        np.savez(args.out/f"{split}.npz", **source, images=images, tiles=tiles, labels=labels)
        multiplicities = []
        for key in ("positions", "cue_positions"):
            for k in range(4):
                for y, x in np.argwhere(np.indices((5, 5)).sum(0) % 2 == parity):
                    multiplicities.append((source[key][:, k] == (y, x)).all(-1).sum())
        observe("placement multiplicity", split, min(multiplicities), len(multiplicities))
        recovered = p.read_pixels(images.reshape(-1, 40, 40)).reshape(n, 16, 4)
        decoded = recovered[:, :, ORDERS[:, 0]] ^ recovered[:, :, ORDERS[:, 1]]
        checks = (labels == decoded) & (labels.sum(1, keepdims=True) == 8)
        observe("pixel answers and balance", split, checks.sum((0, 1)).min() / (n*16), n*16)
        for seed in SEEDS:
            known = oracle(seed).to(device)
            symbols = tile_hits(known, tiles, seed, device)
            observe("worst cue", f"{split} {seed}", symbols.mean(0).min(), n)
            cues = torch.from_numpy(requests(tiles, seed)).to(device)
            np.savez(args.out/f"{split}_{seed}_known.npz", **p.weights(known))
            for arm in ARMS:
                desc = f"{split} {seed} {arm}"
                net = frozen(args.base, seed, arm, spec, device)
                plane = encode(net, images, device)
                fixed = fixed_answers(net, plane)
                pred = evaluate(net, known, plane, cues)
                np.savez(args.out/f"{split}_{seed}_{arm}.npz", plane=plane.cpu().numpy(), fixed=fixed, **pred)
                hits = marked_correct(plane.cpu().numpy(), arm, seed)
                observe("worst marker", desc, hits.mean((0, 1)).min(), n*16)
                guess = pred["logits"] >= 0
                both = (guess == labels) & (pred["paths"] == np.arange(12))[:, None]
                observe("worst oracle", desc, np.min(ordered_groups(both))/(n*4), n*4)
                flip_hits = []
                for k in range(4):
                    responses = guess != guess[:, np.arange(16) ^ (1 << k)]
                    expected = (ORDERS == k).any(1)
                    flip_hits.append((responses == expected).all(-1))
                observe("single flips", desc, min(h.mean() for h in flip_hits), n*16)
                totals = score(pred, labels, fixed, symbols)
                for name in GROUPS:
                    group = desc+" "+name
                    record = totals[name]
                    total = record["total"]
                    for m in ("fixed", "blind", "scrambled"):
                        metric = "blind ceiling" if m == "blind" else m
                        observe(metric, group, record[m]/total, total)
                    weaker = min(record["changes"], record["unchanged"])
                    observe("worst intervention", group, weaker/(total//2), total//2)
                print(desc, "correct", int((guess == labels).sum()), "of", labels.size,
                      "all markers", bool(hits.all()), "weakest group", min(map(min, totals["groups"])))
    p.save_json(args.out/"evidence.json", dict(spec_sha256=digest(args.spec), observations=observations))


def train_selector(net, seed, arm, source, out, device):
    selector = CueReader(seed).to(device)
    opt = torch.optim.Adam(selector.parameters(), lr=.005)
    losses, mistakes, snapshots = [], [], {}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(STEPS[-1]+1):
        if step in STEPS:
            snapshots[step] = p.weights(selector)
            if step == STEPS[-1]:
                break
        cut = slice(4*step, 4*step+4)
        images, tiles, labels = render({k: v[cut] for k, v in source.items()}, train=True)
        cues = torch.from_numpy(requests(tiles, seed, train=True)).to(device)
        target = torch.from_numpy(labels).to(device)
        with torch.no_grad():
            # Only the four sides are evaluated. No calls on diagonal pairs.
            candidate = net(torch.from_numpy(images).to(device).flatten(0, 1)).reshape(4, 16, 4)
        opt.zero_grad(set_to_none=True)
        routes = pair_scores(selector(cues), train=True)
        loss = marginal_loss(routes, candidate, target)
        with torch.no_grad():
            chosen = (routes.argmax(-1)//2)[:, None].expand_as(target)
            hard = candidate.gather(2, chosen) >= 0
            mistakes.append((hard != target).sum())
            losses.append(loss.detach())
        loss.backward()
        opt.step()
    errors = torch.stack(mistakes).cpu().numpy()
    nll = torch.stack(losses).cpu().numpy()
    if not np.isfinite(nll).all():
        raise RuntimeError("nonfinite training loss")
    record = dict(seconds=time.perf_counter()-started, live_errors=int(errors.sum()),
                  peak_allocated=torch.cuda.max_memory_allocated(),
                  trainable=sum(v.numel() for v in selector.parameters()),
                  frozen=sum(v.numel() for v in net.parameters()),
                  optimizer_scalars=sum(t.numel() for state in opt.state.values() for t in state.values()))
    prefix = f"{seed}_{arm}"
    for step, weights in snapshots.items():
        np.savez(out/f"{prefix}_{step}.npz", **weights)
    np.savez(out/f"{prefix}_training.npz", errors=errors, nll=nll)
    print(prefix, "live errors", int(errors.sum()), "seconds", record["seconds"])
    return record


@torch.no_grad()
def held(net, seed, arm, images, tiles, labels, out, device):
    prefix = f"{seed}_{arm}"
    plane = encode(net, images, device)
    fixed = fixed_answers(net, plane)
    cues = torch.from_numpy(requests(tiles, seed)).to(device)
    known = oracle(seed).to(device)
    positive = evaluate(net, known, plane, cues)
    known_score = score(positive, labels, fixed, tile_hits(known, tiles, seed, device))
    if known_score["whole"] != len(images)*16 or not known_score["passed"]:
        raise RuntimeError("held oracle failure")
    np.savez(out/f"{prefix}_board.npz", plane=plane.cpu().numpy(), fixed=fixed,
             oracle=positive["logits"], oracle_paths=positive["paths"])
    history = {}
    saved = {}
    fitted = CueReader(seed).to(device).eval()
    for step in STEPS:
        with np.load(out/f"{prefix}_{step}.npz") as archive:
            fitted.load_state_dict({k: torch.from_numpy(v) for k, v in archive.items()})
        pred = evaluate(net, fitted, plane, cues)
        symbols = tile_hits(fitted, tiles, seed, device)
        summary = score(pred, labels, fixed, symbols)
        history[step] = summary
        for key, value in pred.items():
            saved[f"{step}_{key}"] = value
        print(prefix, step, "exact addresses", int(symbols.sum()), "sides", summary["sides"]["correct"],
              "diagonals", summary["diagonals"]["correct"], "whole", summary["whole"])
    np.savez(out/f"{prefix}_pred.npz", **saved)
    return dict(steps=history, oracle=known_score)


def run(args, spec, device):
    summary = {}
    for seed in SEEDS:
        source = data(seed+10000, seed+30000, STEPS[-1]*4, 0, train=True)
        summary[seed] = {}
        p.save_json(args.out/f"{seed}_train_hashes.json",
                    {k: p.digest(v.tobytes()) for k, v in source.items()})
        for arm in ARMS:
            net = frozen(args.base, seed, arm, spec, device)
            stats = train_selector(net, seed, arm, source, args.out, device)
            # Recheck every frozen tensor from the original independently pinned archive.
            with np.load(args.base/f"{seed-100}_{arm}_final.npz") as weights:
                for name, value in p.weights(net).items():
                    np.testing.assert_array_equal(value, weights[name])
            summary[seed][arm] = stats
            p.save_json(args.out/"progress.json", summary)

    # Materialize held requests only after all fits finish.
    for seed in SEEDS:
        source = data(seed+20000, seed+40000, 120, 1)
        images, tiles, labels = render(source)
        np.savez(args.out/f"{seed}_held.npz", **source, tiles=tiles, labels=labels)
        for arm in ARMS:
            net = frozen(args.base, seed, arm, spec, device)
            metrics = held(net, seed, arm, images, tiles, labels, args.out, device)
            summary[seed][arm].update(metrics)
    p.save_json(args.out/"summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("isolate the RTX 3090")
    spec = json.loads(args.spec.read_text())
    if digest(p.__file__) != spec["patch_logic_sha256"]:
        raise ValueError("C113 code mismatch")
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=digest(__file__), spec_sha256=digest(args.spec))
    if args.stage == "setup":
        args.out.mkdir(exist_ok=False, parents=True)
    else:
        before = json.loads((args.out/"setup.json").read_text())
        if any(info[k] != before[k] for k in info if k not in ("command", "revision")):
            raise RuntimeError("configuration changed")
        if not (args.out/"setup_verified.json").is_file():
            raise RuntimeError("verify setup first")
    with (args.out/(args.stage+".json")).open("x") as handle:
        json.dump(info, handle, indent=2)
    if args.stage == "setup":
        setup(args, spec, device)
    else:
        run(args, spec, device)
