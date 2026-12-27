"""F00024. Evaluate mixtures of two frozen checkpoints of a single F00022 model."""

import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import torch
from torch.nn import functional as F

import tiny_experts as te


COMBINATIONS = ("final", "E", "F", "R", "EF", "ER", "FR", "EFR")
ARMS = {"Dense": (200, 0), "Groups100": (2000, 100), "Groups10": (2000, 10),
        "Singles": (2000, 1)}
SUBSET = 64  # 64 non-overlapping blocks of 128 scored bytes
DOMAINS = ("A", "B")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked_file(path, checksums, used):
    raw = path.read_bytes()
    used[path.name] = hashlib.sha256(raw).hexdigest()
    if checksums:
        require(used[path.name] == checksums.get(path.name), f"Bad source digest for {path.name}")
    return raw


def load_sources(source):
    manifest = source / "SHA256SUMS"
    hashes, used = {}, {}
    if manifest.exists():
        for line in manifest.read_text().splitlines():
            value, filename = line.split(maxsplit=1)
            hashes[filename.removeprefix("./")] = value
    report = json.loads(checked_file(source / "summary.json", hashes, used))
    require((report["suite"], report["seed"]) == ("small", 2701), "Expected the F00022 screen")
    arms = {a["name"]: a for a in report["arms"] if a["name"] != "Fresh"}
    require(arms.keys() == ARMS.keys(), "Missing or extra continuing models")

    def tensor_file(filename):
        raw = checked_file(source / filename, hashes, used)
        return torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")

    pairs, routes = {}, {}
    for name, (bank, group) in ARMS.items():
        arm = arms[name]
        require((arm["bank"], arm["group"], arm["status"]) == (bank, group, "complete"), name)
        pair = []
        for stage, step in (("A", 1536), ("B", 3584)):
            snapshot = tensor_file(f"{name}-{stage}.pt")
            require((snapshot["step"], snapshot["stage"]) == (step, stage), "Wrong endpoint")
            # No optimizer or cached activation is ever passed to the hybrid model.
            pair.append(snapshot["model"])
            del snapshot
        pairs[name] = tuple(pair)
        if group:
            indices = tensor_file(name + "-routes.pt")
            require(indices.shape == (SUBSET, te.T, te.ACTIVE // group), "Wrong route dimensions")
            require(0 <= indices.min() and indices.max() < bank // group, "Route outside bank")
            require((indices.sort().values.diff() > 0).all(), "Duplicate winning index")
            routes[name] = indices
    return report, arms, pairs, routes, used


def probes(source_data):
    text = te.SHAKESPEARE.read_bytes()
    require(te.digest(text) == te.FILES["A"], "Unexpected Shakespeare source")
    cut = int(0.9 * len(text))
    raw = {"A": text[cut:cut + te.EVAL + 1], "B": te.story_bytes("data00")[:te.EVAL + 1]}
    result = {}
    for key, data in raw.items():
        require(len(data) == te.EVAL + 1 and te.digest(data) == source_data[key]["probe"],
                "Different probe from F00022")
        ids = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
        result[key] = ids.unfold(0, te.T + 1, te.T)
    return result


def part(key):
    if key in ("pos", "embed.weight"):
        return "E"
    if key in ("mid.ff.up.weight", "mid.ff.down.weight"):
        return "F"
    if key.startswith(("first.", "last.", "norm.", "mid.qkv.", "mid.out.", "mid.ln.", "mid.ln2.")):
        return "R"
    raise ValueError(f"Unassigned tensor {key}")


def mix(old, final, restore):
    require(restore in COMBINATIONS and old.keys() == final.keys(), "Bad combination")
    return {k: old[k] if part(k) in restore else final[k] for k in old}


def sizes(old, bank):
    totals = {p: sum(x.numel() for k, x in old.items() if part(k) == p) for p in "EFR"}
    require(totals == {"E": 49152, "F": 256 * bank, "R": 461824}, "Changed partition")
    return totals


@torch.inference_mode()
def measure(model, data, forced=None):
    """One count and one loss per full block. Each target receives equal weight."""
    require(data.shape[1] == te.T + 1 and not model.training, "Expected full blocks in eval mode")
    if forced is not None:
        require(forced.shape[:2] == (len(data), te.T), "Misaligned route")
    loss, hits = [], []
    for i in range(0, len(data), te.BATCH):
        batch = data[i:i+te.BATCH]
        route = None if forced is None else forced[i:i+te.BATCH]
        logits, _ = model(batch[:, :-1], route)
        y = batch[:, 1:]
        nats = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        loss.extend((nats.double().mean(1) / math.log(2)).tolist())
        hits.extend((logits.argmax(-1) == y).sum(1).tolist())
    require(all(map(math.isfinite, loss)), "Nonfinite loss")
    return {"bpb": loss, "hits": hits}


def score(data, limit=None):
    x, y = data["bpb"][:limit], data["hits"][:limit]
    return {"bpb": math.fsum(x) / len(x), "acc": sum(y) / (te.T * len(y))}


def check_endpoint(measured, ref):
    for domain in DOMAINS:
        for key, tolerance in (("bpb", 0.005), ("acc", 0.002)):
            delta = measured[domain][key] - ref[domain][key]
            require(abs(delta) <= tolerance, f"F00022 mismatch {domain} {key} difference {delta}")


def rescored(row, final, old):
    lost = final["A"]["bpb"] - old["A"]["bpb"]
    require(lost > 0, "No Shakespeare loss to recover")
    gain = final["A"]["bpb"] - row["A"]["bpb"]
    cost = row["B"]["bpb"] - final["B"]["bpb"]
    return dict(gain=gain, fraction=gain / lost, cost=cost)


def aggregate(blocks, refs):
    summary = {}
    for name, (bank, group) in ARMS.items():
        rows, intervention = {}, {}
        for key in COMBINATIONS:
            dest = blocks[name][key]
            rows[key] = {d: score(dest[d]) for d in DOMAINS}
            if group and key in ("final", "F"):
                baseline = score(dest["A"], SUBSET)["bpb"]
                forced = score(dest["forced"])["bpb"]
                intervention[key] = dict(natural=baseline, forced=forced, gain=baseline-forced)
        for key, metrics in rows.items():
            metrics.update(rescored(metrics, rows["final"], rows["EFR"]))
        for key, stage in (("final", "B"), ("EFR", "A")):
            check_endpoint(rows[key], refs[name][stage])
        if group:
            f22 = refs[name]["forced"]
            require(abs(intervention["final"]["forced"] - f22["old_routes_bpb"]) <= 0.005 and
                    abs(intervention["final"]["natural"] - f22["now_bpb"]) <= 0.005,
                    "Saved-route comparison differs from F00022")
        summary[name] = dict(rows=rows, old_routes=intervention)
    return summary


def screen(summary):
    result = {"R_ahead": [], "half_recovery": [], "follow_up": []}
    for name, model in summary.items():
        rows = model["rows"]
        if rows["R"]["gain"] - rows["F"]["gain"] >= 0.10:
            result["R_ahead"].append(name)
        for key, row in rows.items():
            if len(key) == 1 and row["fraction"] >= 0.50:
                result["half_recovery"].append([name, key])
            if key not in ("final", "EFR") and row["fraction"] >= 0.80 and row["cost"] <= 0.10:
                result["follow_up"].append([name, key])
    return result


def compute(source):
    base, arms, pairs, routes, hashes = load_sources(source)
    probe = probes(base["data"])
    blocks, refs, metadata = {}, {}, {}
    models = {}
    for name, (bank, group) in ARMS.items():
        net = te.Model(bank, group, seed=base["seed"]).eval().requires_grad_(False)
        models[name] = net
        old, final = pairs[name]
        metadata[name] = sizes(old, bank)
        require(sum(metadata[name].values()) == arms[name]["params"], "Unexpected parameter count")
        refs[name] = {p: [r for r in arms[name]["records"] if r["phase"] == p][-1]
                      for p in DOMAINS}
        refs[name]["forced"] = arms[name]["forced"]
        blocks[name] = {}
        for key, stage in (("EFR", "A"), ("final", "B")):
            net.load_state_dict(mix(old, final, key))
            if stage == "B":
                require(te.model_hash(net) == arms[name]["final"], "Unexpected final weights")
            blocks[name][key] = {d: measure(net, probe[d]) for d in DOMAINS}
            scores = {d: score(blocks[name][key][d]) for d in DOMAINS}
            check_endpoint(scores, refs[name][stage])
            print(f"Verified {name} {stage}  {scores['A']['bpb']:.5f}  {scores['B']['bpb']:.5f}",
                  flush=True)
    for name, net in models.items():
        for key in COMBINATIONS:
            if key == "EFR":
                continue
            net.load_state_dict(mix(*pairs[name], key))
            if key != "final":
                blocks[name][key] = {d: measure(net, probe[d]) for d in DOMAINS}
            dest = blocks[name][key]
            if name in routes and key in ("final", "F"):
                dest["forced"] = measure(net, probe["A"][:SUBSET], routes[name])
            print(f"{name} {key}  {score(dest['A'])['bpb']:.5f}  {score(dest['B'])['bpb']:.5f}",
                  flush=True)
    values = aggregate(blocks, refs)
    report = dict(experiment="F00024", parent="F00022", seed=base["seed"], torch=str(torch.__version__),
                  source_files=hashes, probes={k: base["data"][k]["probe"] for k in DOMAINS},
                  targets=te.EVAL, subset_targets=te.T * SUBSET, parameters=metadata,
                  intact_references=refs, models=values, screen=screen(values))
    return report, blocks


def write(path, data, indent=None):
    path.write_text(json.dumps(data, indent=indent, allow_nan=False) + "\n", encoding="utf-8")


def verify(source, out):
    """Re-score all model combinations from the raw checkpoints and compare every block."""
    archive = json.loads((out / "summary.json").read_text())
    raw = json.loads((out / "blocks.json").read_text())
    require(aggregate(raw, archive["intact_references"]) == archive["models"], "Aggregate mismatch")
    require(screen(archive["models"]) == archive["screen"], "Screen mismatch")
    report, blocks = compute(source)
    require(archive == report and raw == blocks, "CPU reproduction changed a result")
    print("All 64 corpus evaluations and six forced-route subsets match block for block.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("run", "verify", "page"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    if args.action == "run":
        require(not (args.out / "summary.json").exists(), "Use a fresh output directory")
        report, blocks = compute(args.source)
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out / "blocks.json", blocks)
        write(args.out / "summary.json", report, indent=2)
        print(report["screen"])
    elif args.action == "verify":
        verify(args.source, args.out)
    else:
        raw = (args.out / "summary.json").read_text(encoding="utf-8")
        template = Path(__file__).with_name("module_cross.html.in").read_text(encoding="utf-8")
        (args.out / "comparison.html").write_text(template.replace("__REPORT__", raw), encoding="utf-8")


if __name__ == "__main__":
    main()
