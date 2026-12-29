"""C115. Keep paired requests fixed and vary the allowed training candidates."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

import cue_endpoints as c
import patch_logic as p


MODES = ("Mask", "All")


def routes(tile_scores):
    """First eight route scores use the exact C114 computation in both fits."""
    sides = c.pair_scores(tile_scores, train=True)
    diagonals = torch.stack([tile_scores[..., 0, a] + tile_scores[..., 1, b]
                             for a, b in c.ORDERS[8:]], dim=-1)
    return torch.cat([sides, diagonals], dim=-1)


@torch.no_grad()
def candidates(net, boards):
    """Preserve C114's four-output shape, then read two extra pairs on that plane."""
    plane = net.encode(boards.flatten(0, 1))
    sides = net.compare(plane)
    diagonal = plane[:, net.groups[4:6]].reshape(-1, 8, 3)
    extras = net.receiver(diagonal, diagonal).reshape(len(plane), 2)
    return torch.cat([sides, extras], -1).reshape(len(boards), 16, 6)


def nll(scores, predictions, target, mode):
    """Return a loss per board and side request. Both arms compute all six comparisons."""
    if scores.shape[1:] != (8, 12) or predictions.shape[1:] != (16, 6) or target.shape[1:] != (16, 8):
        raise ValueError("expected eight requests and twelve possible routes per scene")
    if mode not in MODES:
        raise ValueError(mode)
    n_pairs = 4 if mode == "Mask" else 6
    permitted = scores[..., :2*n_pairs].contiguous()
    candidate = predictions[..., :n_pairs].contiguous()
    log_routes = permitted.log_softmax(-1)[:, None, :, :]
    sign = target.float()*2-1
    logits = candidate.repeat_interleave(2, dim=-1)[:, :, None, :]
    return -torch.logsumexp(log_routes + F.logsigmoid(sign[..., None]*logits), dim=-1)


def analytic(pred, target, mode):
    """Uniform-score objective and derivatives using likelihoods, outside autograd."""
    k = 8 if mode == "Mask" else 12
    n = len(pred)
    signed = pred.double()[..., :k//2].repeat_interleave(2, dim=-1)[:, :, None]
    prob = torch.sigmoid(signed * (target[..., None].double()*2-1))
    normalized = prob / prob.sum(-1, keepdim=True)
    gradient = torch.zeros((n, 8, 12), device=target.device, dtype=torch.float64)
    gradient[..., :k] = (1/k - normalized).mean(1)/(8*n)
    return -prob.mean(-1).log().mean(), gradient


def measure(predictions, target, mode):
    n = len(target)
    scores = torch.zeros((n, 8, 12), device=target.device, requires_grad=True)
    ordinary = nll(scores, predictions, target, mode)
    grad, = torch.autograd.grad(ordinary.mean(), scores)
    loss, derivative = analytic(predictions, target, mode)
    error = max(float(abs(ordinary.detach().mean()-loss)), float(abs(grad-derivative).max()))
    perturbed = scores.detach().clone()
    perturbed[..., 8] = 12
    challenge = nll(perturbed, predictions, target, mode)
    return ordinary.detach().cpu().numpy(), challenge.cpu().numpy(), grad.cpu().numpy(), error


def validate_inputs(args, spec):
    if c.digest(p.__file__) != spec["patch_logic_sha256"] or c.digest(c.__file__) != spec["cue_endpoints_sha256"]:
        raise ValueError("frozen upstream code changed")
    for file, expected in spec["reference"].items():
        if c.digest(args.reference/file) != expected:
            raise ValueError("C114 reference mismatch for "+file)


def setup(args, spec, device):
    # Rerun the complete C114 setup against the four archived networks.
    upstream = args.out/"upstream"
    upstream.mkdir()
    c.setup(argparse.Namespace(out=upstream, base=args.base, spec=args.spec), spec, device)
    evidence = json.loads((upstream/"evidence.json").read_text())

    def observe(metric, group, value, count):
        evidence["observations"].append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    for parity, (split, n) in enumerate((("even", 26), ("odd", 24))):
        inputs = c.data(11400, 14400, n, parity)
        images, _, target = c.render(inputs, train=True)
        # Only setup has diagnostic labels for the six candidate outcomes.
        reference = c.render(inputs)[2]
        for seed in c.SEEDS:
            for arm in c.ARMS:
                group = f"{split} {seed} {arm}"
                net = c.frozen(args.base, seed, arm, spec, device)
                predicted = candidates(net, torch.from_numpy(images).to(device))
                labels = torch.from_numpy(target).to(device)
                values = predicted.cpu().numpy()
                hit = np.repeat(values >= 0, 2, axis=-1) == reference
                worst = np.min(c.ordered_groups(hit))/(4*n)
                observe("worst candidate", group, worst, n*4)
                saved = dict(predictions=values)
                for mode in MODES:
                    base, altered, gradient, error = measure(predicted, labels, mode)
                    for key, arr in (("base", base), ("altered", altered), ("gradient", gradient)):
                        saved[mode+"_"+key] = arr
                    if mode == "Mask":
                        effect = abs(altered-base).max()
                        observe("masked loss change", group, effect, n*16*8)
                    else:
                        effect = (altered-base).astype(float).mean((0, 1)).min()
                        observe("minimum all loss rise", group, effect, n*16)
                    observe("loss and gradient mismatch", group+" "+mode, error, n*8*12)
                    print(group, mode, "worst candidate", worst, "effect", effect, "error", error)
                np.savez(args.out/f"{split}_{seed}_{arm}_measure.npz", **saved)
    p.save_json(args.out/"evidence.json", evidence)


def compare_weights(path, weights):
    with np.load(path) as old:
        if set(old.files) != set(weights):
            raise ValueError("different parameter names")
        for name, arr in weights.items():
            np.testing.assert_array_equal(arr, old[name], err_msg=f"{path.name} {name}")


def fit(net, seed, arm, source, dest, reference, mode, device):
    prefix = f"{seed}_{arm}"
    selector = c.CueReader(seed).to(device)
    opt = torch.optim.Adam(selector.parameters(), lr=.005)
    losses, mistakes, snapshots = [], [], {}
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for step in range(c.STEPS[-1]+1):
        if step in c.STEPS:
            snapshots[step] = p.weights(selector)
            if step == c.STEPS[-1]:
                break
        cut = slice(4*step, 4*step+4)
        images, glyphs, answers = c.render({k: v[cut] for k, v in source.items()}, train=True)
        cues = torch.from_numpy(c.requests(glyphs, seed, train=True)).to(device)
        target = torch.from_numpy(answers).to(device)
        choices = candidates(net, torch.from_numpy(images).to(device))
        opt.zero_grad(set_to_none=True)
        scores = routes(selector(cues))
        loss = nll(scores, choices, target, mode).mean()
        with torch.no_grad():
            permitted = scores[..., :8] if mode == "Mask" else scores
            hard = (permitted.argmax(-1)//2)[:, None].expand_as(target)
            selected = choices.gather(2, hard) >= 0
            mistakes.append((selected != target).sum())
            losses.append(loss.detach())
        loss.backward()
        opt.step()
    errors = torch.stack(mistakes).cpu().numpy()
    history = torch.stack(losses).cpu().numpy()
    if not np.isfinite(history).all():
        raise RuntimeError("nonfinite training objective")
    stats = dict(seconds=time.perf_counter()-started, live_errors=int(errors.sum()),
                 peak_allocated=torch.cuda.max_memory_allocated(),
                 trainable=sum(x.numel() for x in selector.parameters()),
                 frozen=sum(x.numel() for x in net.parameters()),
                 optimizer_scalars=sum(x.numel() for state in opt.state.values() for x in state.values()))
    for step, weights in snapshots.items():
        np.savez(dest/f"{prefix}_{step}.npz", **weights)
    np.savez(dest/f"{prefix}_training.npz", errors=errors, nll=history)
    compare_weights(reference/f"{prefix}_0.npz", snapshots[0])
    if mode == "Mask":
        for step, weights in snapshots.items():
            compare_weights(reference/f"{prefix}_{step}.npz", weights)
        with np.load(reference/f"{prefix}_training.npz") as archived:
            np.testing.assert_array_equal(errors, archived["errors"])
            np.testing.assert_allclose(history, archived["nll"], rtol=0, atol=1e-6)
            stats["max_reference_difference"] = float(abs(history-archived["nll"]).max())
    print(mode, prefix, "live mistakes", stats["live_errors"], "seconds", stats["seconds"])
    return stats


def held_seeds(seed, fresh):
    return (seed+60000, seed+70000) if fresh else (seed+20000, seed+40000)


def evaluate(args, spec, mode, fresh, device):
    dest = args.out/mode
    report = dest/"fresh" if fresh else dest
    if fresh:
        report.mkdir()
    split = "fresh" if fresh else "original"
    stats = json.loads((dest/"fits.json").read_text())
    archived = json.loads((args.reference/"summary.json").read_text())
    print(mode, split)
    for seed in c.SEEDS:
        source = c.data(*held_seeds(seed, fresh), 120, 1)
        images, tiles, labels = c.render(source)
        np.savez(report/f"{seed}_held.npz", **source, tiles=tiles, labels=labels)
        for arm in c.ARMS:
            if fresh:
                # The same immutable snapshots feed the original and fresh replays.
                for step in c.STEPS:
                    name = f"{seed}_{arm}_{step}.npz"
                    (report/name).write_bytes((dest/name).read_bytes())
            net = c.frozen(args.base, seed, arm, spec, device)
            metrics = c.held(net, seed, arm, images, tiles, labels, report, device)
            stats[str(seed)][arm].update(metrics)
    p.save_json(report/"summary.json", stats)
    stats = json.loads((report/"summary.json").read_text())
    if mode == "Mask" and not fresh:
        for seed, arms in stats.items():
            for arm, rec in arms.items():
                for field in ("steps", "oracle"):
                    if rec[field] != archived[seed][arm][field]:
                        raise ValueError(f"unmatched C114 {seed} {arm} {field}")
        print("Mask reproduced all C114 scores")
    return stats


def decide(original, fresh):
    """Contrast is primary. Report equivalent margins on Linear as a control."""
    results = {}
    for arm in c.ARMS:
        results[arm] = {}
        for split, stats in (("original", original), ("fresh", fresh)):
            group = {}
            for seed in c.SEEDS:
                before = stats["Mask"][str(seed)][arm]["steps"]["512"]
                after = stats["All"][str(seed)][arm]["steps"]["512"]
                diffs = {key: after[key]["correct"]-before[key]["correct"] for key in c.GROUPS}
                limit = .20 if seed == 11402 else -.01
                margin = all(diffs[key] >= limit*after[key]["total"] for key in c.GROUPS)
                group[seed] = dict(answer_gains=diffs, passes_C114=after["passed"], margin=margin,
                                   qualifies=bool(after["passed"] and margin))
            results[arm][split] = group
    return results


def run(args, spec, device):
    original = {}
    for mode in MODES:
        dest = args.out/mode
        dest.mkdir()
        stats = {}
        for seed in c.SEEDS:
            source = c.data(seed+10000, seed+30000, c.STEPS[-1]*4, 0, train=True)
            fingerprints = {k: p.digest(v.tobytes()) for k, v in source.items()}
            name = f"{seed}_train_hashes.json"
            if fingerprints != json.loads((args.reference/name).read_text()):
                raise ValueError("unmatched training fields")
            p.save_json(dest/name, fingerprints)
            stats[seed] = {}
            for arm in c.ARMS:
                net = c.frozen(args.base, seed, arm, spec, device)
                stats[seed][arm] = fit(net, seed, arm, source, dest, args.reference, mode, device)
                compare_weights(args.base/f"{seed-100}_{arm}_final.npz", p.weights(net))
                p.save_json(dest/"fits.json", stats)
        # Do not spend any All training time on a failed C114 reproduction.
        original[mode] = evaluate(args, spec, mode, False, device)
    fresh = {mode: evaluate(args, spec, mode, True, device) for mode in MODES}
    verdict = decide(original, fresh)
    p.save_json(args.out/"summary.json", dict(original=original, fresh=fresh, verdict=verdict))
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "reference", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(600)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda:0")
    if torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("isolate the RTX 3090")
    spec = json.loads(args.spec.read_text())
    validate_inputs(args, spec)
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                code_sha256=c.digest(__file__), spec_sha256=c.digest(args.spec))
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
