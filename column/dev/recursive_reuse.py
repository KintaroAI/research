"""C116. Two independent visual questions supply messages to a third reader."""
import argparse
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

import cue_endpoints as c
import patch_logic as p


SEEDS = (11601, 11602)
ARMS = ("Reuse", "Shuffle", "Relearn", "Continue")
STEPS = (0, 24, 48, 120, 240)
SAME = np.arange(6)[:, None]//2 == np.arange(6)[None, :]//2
GROUPS = {"withheld": SAME, "practiced": ~SAME}
OTHER = np.arange(6) ^ 1
PERMUTE = np.arange(12) ^ 2
DEVICE = torch.device("cpu")


def make_source(seed, n, odd, train=False):
    shift = 40000 if odd else 0
    return [c.data(seed+shift+d, seed+shift+d+20000, n, int(odd), train) for d in (10000, 20000)]


def schedule(seed):
    rng = np.random.default_rng(seed)
    return np.vstack([rng.permutation(np.argwhere(~SAME)) for _ in range(10)])


def archive_path(args, seed, backbone, step):
    return args.selectors/f"{seed-200}_{backbone}_{step}.npz"


def selector(args, seed, backbone, step):
    path = archive_path(args, seed, backbone, step)
    model = c.CueReader(seed-200)
    with np.load(path) as weights:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in weights.items()})
    return model.double()


def frozen(args, spec, seed, backbone):
    return c.frozen(args.base, seed-200, backbone, spec, DEVICE).double()


@torch.no_grad()
def prepare(net, source, seed, backbone):
    """Cache all six comparisons per board state. No cue or label enters this computation."""
    all_values, all_hits, all_labels, all_tiles, all_requests = [], [], [], [], []
    for fields in source:
        images, tiles, labels = c.render(fields)
        n = len(images)
        plane = c.encode(net, images.astype(float), DEVICE)
        all_hits.append(c.marked_correct(plane.numpy(), backbone, seed-200))
        tokens = plane[:, :, net.groups[:6]].reshape(-1, 8, 3)
        logits = torch.cat([net.receiver(x, x) for x in tokens.split(2048)])
        all_values.append((logits.reshape(n, 16, 6)/8).tanh())
        all_labels.append(labels[..., ::2])
        all_tiles.append(tiles)
        all_requests.append(c.requests(tiles, seed-200)[:, ::2])
    return dict(values=torch.stack(all_values, 1), markers=np.stack(all_hits, 1),
                labels=np.stack(all_labels, 1), tiles=torch.tensor(np.stack(all_tiles, 1)).double(),
                cues=torch.tensor(np.stack(all_requests, 1)).double())


def targets(labels):
    return (1 + labels[:, 0, :, None, :, None] - labels[:, 1, None, :, None, :]).reshape(-1, 256, 6, 6)


@torch.no_grad()
def known_upper():
    """Known setting on bounded scalar inputs. The two roles get opposite query biases."""
    model = p.Cell(3)
    for v in model.parameters():
        v.zero_()
    block = model.blocks[0]
    block.q.bias[1] = -8.
    block.q.bias[4] = 8.
    block.mix.weight[0, 0] = 1.
    block.mix.weight[0, 3] = -1.
    model.out.weight[0, 0] = -1.
    model.out.bias[1] = 1.
    model.out.weight[2, 0] = 1.
    return model.double().eval()


def upper_logits(upper, values, swap=False):
    """Use only the scalar messages, their A/B roles and a constant."""
    first, second = torch.broadcast_tensors(values[:, 0, :, None, :, None], values[:, 1, None, :, None, :])
    if swap:
        first, second = second, first
    x = torch.stack([first, second], dim=-1).reshape(-1, 2)
    one = torch.ones_like(x)
    role = one.clone()
    role[:, 0] *= -1
    tokens = torch.stack([x, role, one], dim=-1)
    return upper(tokens, tokens).reshape(len(values), 256, 6, 6, 3)


def route_logits(router, cues, shuffle):
    """Last four input axes are board, cue position, height, width."""
    scores = c.pair_scores(router(cues))
    if shuffle:
        return torch.stack([scores[..., 0, PERMUTE], scores[..., 1, :]], dim=-2)
    return scores


def mixture(scores, logits):
    """Probability of each class, marginalizing the two ordered route distributions."""
    log_w = torch.logsumexp(scores.log_softmax(-1).reshape(-1, 2, 6, 2), dim=-1)
    joint = log_w[:, 0, :, None] + log_w[:, 1, None, :]
    return torch.logsumexp(logits.log_softmax(-1) + joint[:, None, :, :, None], dim=(2, 3))


def gather(outputs, routes):
    """Select one pair of messages for each request on each board."""
    pair_ids = (routes[:, 0, :, None]//2)*6 + routes[:, 1, None, :]//2
    selected = np.take_along_axis(outputs.reshape(-1, 256, 36), pair_ids.reshape(-1, 1, 36), axis=2)
    return selected.reshape(-1, 256, 6, 6)


@torch.no_grad()
def predict(bank, router, upper, shuffle=False):
    n = len(bank["labels"])
    scores = c.pair_scores(router(bank["cues"])).numpy()
    if shuffle:
        scores[:, 0] = scores[:, 0, :, :][:, :, PERMUTE]
    routes = scores.argmax(-1)
    addresses = router(bank["tiles"]).argmax(-1).numpy()
    predictions = []
    for swap in (False, True):
        outputs = np.concatenate([upper_logits(upper, batch, swap).argmax(-1).numpy()
                                  for batch in bank["values"].split(2)])
        predictions.append(gather(outputs, routes).astype(np.int8))
    return dict(addresses=addresses, scores=scores, routes=routes,
                answers=predictions[0], swapped=predictions[1])


def across_groups(hit, labels, mask):
    """Return the minimum in the request-pair by underlying bit-pair table."""
    counts = []
    for i, j in np.argwhere(mask):
        bits = (2*labels[:, 0, :, None, i] + labels[:, 1, None, :, j]).reshape(-1)
        counts.extend(np.bincount(bits[hit[:, :, i, j].reshape(-1)], minlength=4).tolist())
    return min(counts)


def breakdown(pred, labels, mask):
    truth = targets(labels)
    guess = pred["answers"]
    correct = guess == truth
    n = len(guess)
    hit = correct[:, :, mask]
    intended = pred["routes"]//2 == np.arange(6)
    represented = (intended[:, 0, :, None] & intended[:, 1, None, :])[:, mask]
    total = hit.size
    swapped = pred["swapped"][:, :, mask]
    detail = dict(total=total, right=int(hit.sum()), tables=hit.shape[0]*hit.shape[2],
                  exact=int(hit.all(1).sum()), worst=across_groups(correct, labels, mask),
                  eligible=int(represented.sum()), eligible_right=int((hit & represented[:, None]).sum()),
                  eligible_exact=int((hit.all(1) & represented).sum()),
                  swap_right=int((swapped == 2-truth[:, :, mask]).sum()),
                  swap_original=int((swapped == truth[:, :, mask]).sum()))
    for which, axis in (("A", 2), ("B", 3)):
        other = np.take(guess, OTHER, axis=axis)[:, :, mask]
        change = np.take(truth, OTHER, axis=axis)[:, :, mask] != truth[:, :, mask]
        switched = other != guess[:, :, mask]
        if int(change.sum()) != total//2:
            raise ValueError("complement is not balanced")
        detail[which] = dict(original=int((other == truth[:, :, mask]).sum()),
                             changed=int((change & switched).sum()),
                             stable=int((~change & ~switched).sum()))
    return detail


def summarize(pred, labels, seed):
    n = len(labels)
    routes = pred["routes"]
    result = dict(addresses=(pred["addresses"] == np.argsort(c.KEY[seed-200])).sum((0, 2)).tolist(),
                  ordered=(routes == 2*np.arange(6)).sum((0, 2)).tolist(),
                  unordered=(routes//2 == np.arange(6)).sum((0, 2)).tolist(),
                  changed_routes=(routes//2 != routes[:, :, OTHER]//2).sum((0, 2)).tolist())
    passed = min(result["addresses"]) >= .99*4*n and min(result["ordered"]) >= .99*6*n
    for group, mask in GROUPS.items():
        record = breakdown(pred, labels, mask)
        result[group] = record
        total = record["total"]
        passed &= (record["right"] >= .99*total and record["worst"] >= .95*n*64
                   and record["exact"] >= .96*record["tables"] and record["swap_right"] >= .99*total)
        for side in ("A", "B"):
            row = record[side]
            passed &= (.48 <= row["original"]/total <= .52 and row["changed"] >= .49*total
                       and row["stable"] >= .49*total)
    return dict(**result, passes=bool(passed))


def save_source(folder, name, source):
    for side, fields in zip("AB", source):
        images, tiles, labels = c.render(fields)
        np.savez(folder/f"{name}_{side}.npz", **fields, images=images, tiles=tiles, labels=labels)


def save_bank(folder, name, bank):
    np.savez(folder/f"{name}_bank.npz", **{k: bank[k] for k in ("values", "markers", "cues")})
    if not bank["markers"].all() or not np.array_equal(bank["values"].numpy() > 0, bank["labels"]):
        raise ValueError("lost a lower input")


def min_multiplicity(source):
    counts = []
    for fields in source:
        for field in ("positions", "cue_positions"):
            for column in fields[field].transpose(1, 0, 2):
                _, freq = np.unique(column, axis=0, return_counts=True)
                counts.extend(freq.tolist())
    return min(counts), len(counts)


@torch.no_grad()
def setup(args, spec):
    known = known_upper()
    np.savez(args.out/"oracle.npz", **p.weights(known))
    rows = []

    def record(metric, group, value, count):
        rows.append(dict(metric=metric, group=group, value=float(value), count=int(count)))

    for odd, (split, n) in enumerate((("even", 26), ("odd", 24))):
        source = make_source(11600, n, odd)
        save_source(args.out, split, source)
        record("pose multiplicity", split, *min_multiplicity(source))
        for seed in SEEDS:
            for backbone in c.ARMS:
                prefix = f"{split} {seed} {backbone}"
                name = prefix.replace(" ", "_")
                net = frozen(args, spec, seed, backbone)
                bank = prepare(net, source, seed, backbone)
                save_bank(args.out, name, bank)
                pred = predict(bank, selector(args, seed, backbone, 512), known)
                np.savez(args.out/f"{name}.npz", **pred)
                labels = bank["labels"]
                scores = summarize(pred, labels, seed)
                for index, side in enumerate("AB"):
                    group = f"{prefix} {side}"
                    values = bank["values"][:, index].numpy()
                    record("marker groups", group, bank["markers"][:, index].mean((0, 1)).min(), n*16)
                    hits = pred["addresses"][:, index] == np.argsort(c.KEY[seed-200])
                    record("cue addresses", group, hits.mean(0).min(), n)
                    routes = pred["routes"][:, index] == 2*np.arange(6)
                    record("ordered routes", group, routes.mean(0).min(), n)
                    right = (values > 0) == labels[:, index]
                    record("comparisons", group, np.min(c.ordered_groups(np.repeat(right, 2, -1)))/(4*n), 4*n)
                    record("minimum absolute signal", group, abs(values).min(), values.size)
                for key, mask in GROUPS.items():
                    detail = scores[key]
                    group = f"{prefix} {key}"
                    count = detail["total"]
                    record("worst upper group", group, detail["worst"]/(n*64), n*64)
                    record("swapped answers", group, detail["swap_right"]/count, count)
                    record("equal-only accuracy", group, (targets(labels)[:, :, mask] == 1).mean(), count)
                    responses = []
                    for side in "AB":
                        record(side+" exchanged accuracy", group, detail[side]["original"]/count, count)
                        responses.extend([detail[side]["changed"], detail[side]["stable"]])
                    record("weakest complement response", group, min(responses)/(count//2), count//2)
                logits = upper_logits(known, bank["values"])
                estimated = mixture(logits.new_zeros((n, 2, 12)), logits).exp()
                delta = estimated-logits.softmax(-1).mean((2, 3))
                record("maximum probability discrepancy", prefix, delta.abs().max(), n*256)
                np.savez(args.out/f"{name}_uniform.npz", probabilities=estimated.numpy())
                print(prefix, "qualified" if scores["passes"] else "failed")
    p.save_json(args.out/"evidence.json", dict(spec_sha256=c.digest(args.spec), observations=rows))


def same(model, path):
    params = p.weights(model)
    with np.load(path) as source:
        if set(source) != set(params) or any(not np.array_equal(source[k], v) for k, v in params.items()):
            raise ValueError(f"changed frozen model from {path}")


def model_size(model):
    return sum(v.numel() for v in model.parameters())


def fresh(seed):
    torch.manual_seed(seed)
    return p.Cell(3).double()


def fit(args, dest, seed, backbone, arm, bank, calls):
    start = time.process_time()
    learn = arm in ("Relearn", "Continue")
    router = selector(args, seed, backbone, 0 if arm == "Relearn" else 512).requires_grad_(learn)
    upper = fresh(seed)
    params = [v for model in (upper, router) for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.Adam(params, lr=.005)
    rows = []
    history = []
    snapshot = {}
    for step in range(len(calls)+1):
        # Store the full sequence for independent reconstruction of the pre-update scores.
        history.append({which+"."+k: v for which, model in (("upper", upper), ("router", router))
                        for k, v in p.weights(model).items()})
        if step in STEPS:
            snapshot[step] = history[-1]
        if step == len(calls):
            break
        i, j = calls[step]
        if SAME[i, j]:
            raise ValueError("withheld pairing during fitting")
        cues = bank["cues"][step, [0, 1], [i, j]]
        bits = bank["labels"][step]
        y = torch.tensor((1 + bits[0, :, i, None] - bits[1, None, :, j]).reshape(-1), dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        scores = route_logits(router, cues, arm == "Shuffle")
        logits = upper_logits(upper, bank["values"][step:step+1])
        loss = nn.functional.nll_loss(mixture(scores, logits).reshape(256, 3), y)
        with torch.no_grad():
            a, b = scores.argmax(-1)
            hard = logits[0, :, a//2, b//2].argmax(-1)
            rows.append((step, i, j, int(a), int(b), int((hard == y).sum()), loss.item()))
        loss.backward()
        optimizer.step()
    cpu = time.process_time()-start
    if not learn:
        same(router, archive_path(args, seed, backbone, 512))
    np.savez(dest/f"{arm}_history.npz", **{k: np.stack([row[k] for row in history]) for k in history[0]})
    np.save(dest/f"{arm}_pre.npy", rows)
    lengths = {tag: model_size(obj) for tag, obj in (("upper", upper), ("router", router))}
    trainable = sum(x.numel() for x in params)
    state = sum(t.numel() for state in optimizer.state.values() for t in state.values())
    return snapshot, dict(cpu_seconds=cpu, sizes=lengths, trainable=trainable, adam_scalars=state,
                          pre_right=int(sum(row[5] for row in rows)), labels=len(rows)*256)


def restore(model, snapshot, prefix):
    model.load_state_dict({k: torch.from_numpy(snapshot[prefix+"."+k]) for k in model.state_dict()})


def evaluate(args, dest, seed, backbone, arm, bank, snapshots):
    upper = fresh(seed)
    router = selector(args, seed, backbone, 0)
    records = {}
    for step, snapshot in snapshots.items():
        restore(upper, snapshot, "upper")
        restore(router, snapshot, "router")
        pred = predict(bank, router, upper, arm == "Shuffle")
        np.savez(dest/f"{arm}_{step}.npz", **pred)
        records[step] = summarize(pred, bank["labels"], seed)
    return records


def verdict(scores):
    by_arm = {k: v["steps"][48]["withheld"] for k, v in scores.items()}
    gains = {k: by_arm["Reuse"]["right"]-v["right"] for k, v in by_arm.items() if k != "Reuse"}
    final = {k: row["steps"][240]["passes"] for k, row in scores.items()}
    total = by_arm["Reuse"]["total"]
    early = by_arm["Reuse"]["right"] >= .95*total and min(gains[k] for k in ("Shuffle", "Relearn")) >= .1*total
    return dict(final=final, advantage=bool(early), gains=gains)


def run(args, spec):
    cpu, wall = time.process_time(), time.monotonic()
    results, decisions = {}, {}
    for seed in SEEDS:
        folder = args.out/str(seed)
        folder.mkdir()
        calls = schedule(seed)
        np.save(folder/"schedule.npy", calls)
        train = make_source(seed, 240, 0, True)
        save_source(folder, "train", train)
        held = make_source(seed, 24, 1)
        save_source(folder, "held", held)
        for backbone in c.ARMS:
            name = f"{seed}_{backbone}"
            dest = folder/backbone
            dest.mkdir()
            net = frozen(args, spec, seed, backbone)
            bank = prepare(net, train, seed, backbone)
            save_bank(dest, "train", bank)
            snapshots = {}
            scores = {}
            for arm in ARMS:
                snapshots[arm], scores[arm] = fit(args, dest, seed, backbone, arm, bank, calls)
                print("trained", name, arm, scores[arm])
            test = prepare(net, held, seed, backbone)
            save_bank(dest, "held", test)
            for arm in ARMS:
                scores[arm]["steps"] = evaluate(args, dest, seed, backbone, arm, test, snapshots[arm])
            same(net, args.base/f"{seed-300}_{backbone}_final.npz")
            results[name] = dict(lower_size=model_size(net), arms=scores)
            decisions[name] = verdict(scores)
            print("decision", name, decisions[name])
    p.save_json(args.out/"summary.json", dict(results=results, decisions=decisions,
                cpu_seconds=time.process_time()-cpu, wall_seconds=time.monotonic()-wall))


def validate(args, spec):
    for field, source in (("selectors", args.selectors), ("weights", args.base),
                          ("modules", Path(__file__).parent)):
        for filename, expected in spec[field].items():
            if c.digest(source/filename) != expected:
                raise ValueError(f"unmatched source {filename}")
    if c.digest(args.spec.with_suffix(".md")) != spec["plan_sha256"]:
        raise ValueError("unexpected plan")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("setup", "run"))
    for key in ("base", "spec", "selectors", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    signal.alarm(1050)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    spec = json.loads(args.spec.read_text())
    validate(args, spec)
    info = dict(command=[sys.executable, *sys.argv], python=sys.version, torch=torch.__version__,
                numpy=np.__version__, device=str(DEVICE), threads=torch.get_num_threads(),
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
        setup(args, spec)
    else:
        run(args, spec)
