"""Task 00209. Rebuild payloads and recount both forecasts for every storage format."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

import consolidation_check as C
from court_check import record
import gate_check as G


FORMATS = ("Full", "Half", "Old4", "Diff4", "Old8", "Diff8")
PARAMS = 4_113_348
STEP = 20_000


def encoding(old, current, fmt):
    """Return the expected byte stream and the corresponding FP32 forecast weights."""
    if fmt not in FORMATS or old.shape != current.shape or old.ndim != 1:
        raise ValueError("Unexpected format or checkpoint dimensions")
    if fmt in ("Full", "Half"):
        storage = old.astype("<f2" if fmt == "Half" else "<f4")
        return storage.tobytes(), storage.astype("<f4")
    residual = fmt.startswith("Diff")
    x = old - current if residual else old
    blocks = np.pad(x, (0, -x.size % 64)).reshape(-1, 64)
    limit = 7 if fmt.endswith("4") else 127
    scale = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(limit)
    scale[scale == 0] = 1
    rounded = np.rint(blocks / scale)
    code = (rounded + limit).astype(np.uint8).ravel()
    if limit == 7:
        code = code[::2] + 16 * code[1::2]
    decoded = (rounded * scale).ravel()[:old.size]
    if residual:
        decoded = current + decoded
    return scale.astype("<f4").tobytes() + code.tobytes(), decoded


def flat(state, reference):
    if list(state) != list(reference):
        raise ValueError("Parameter order differs from the switch checkpoint")
    for name, tensor in state.items():
        if tensor.dtype != torch.float32 or tensor.shape != reference[name].shape:
            raise ValueError(f"Incorrect parameter type or dimensions at {name}")
    values = np.concatenate([v.detach().numpy().ravel() for v in state.values()]).astype("<f4", copy=False)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite model weights")
    return values


def manifest(root):
    return {root / path: digest for digest, path in
            (line.split(maxsplit=1) for line in (root / "SHA256RESULT").read_text().splitlines())}


def checked(path, hashes):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != hashes[path]:
        raise ValueError(f"Damaged archive file {path}")
    return digest


def payloads(out, previous, hashes):
    """Read the sources independently. Check the model actually exposed by the forecast adapter."""
    import compressed

    sizes, sources = {}, {}
    for first, seed in product(C.ORDERS, (1, 2)):
        root = previous / f"{first}_Ordinary_s{seed}"
        checked(root / "info.json", hashes)
        info = json.loads((root / "info.json").read_text())
        if (info["first"], info["arm"], info["seed"]) != (first, "Ordinary", seed):
            raise ValueError(f"Unexpected training run at {root}")
        states = []
        for step in (0, STEP):
            path = root / f"ckpt_{step:08d}.pt"
            checked(path, hashes)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            np.testing.assert_equal(saved["cfg"], info["config"]["model"], err_msg=str(path))
            states.append(saved["state"])
        old, current = (flat(state, states[0]) for state in states)
        if len(old) != PARAMS or len(old) != sum(info["params"].values()):
            raise ValueError(f"Unexpected parameter count at {root}")
        sizes["Full"] = old.nbytes
        for fmt in FORMATS[1:]:
            path = out / "packed" / f"{first}_{fmt}_s{seed}.bin"
            encoded, decoded = encoding(old, current, fmt)
            actual = path.read_bytes()
            if actual != encoded or sizes.setdefault(fmt, len(encoded)) != len(actual):
                raise ValueError(f"Incorrect packed weights at {path}")
            sources[first, fmt, seed] = dict(fmt=fmt, packed=hashlib.sha256(actual).hexdigest(), size=len(actual))
            adapter = compressed.adapter(out, previous, first, fmt, seed)
            try:
                model = adapter.model
                if model.training or set(model.state_dict()) != set(dict(model.named_parameters())):
                    raise ValueError(f"Expected only learned model parameters in eval mode at {path}")
                np.testing.assert_equal(model.cfg, info["config"]["model"], err_msg=str(path))
                np.testing.assert_array_equal(flat(model.state_dict(), states[0]), decoded, err_msg=str(path))
            finally:
                adapter.close()
    return [sizes[fmt] for fmt in FORMATS], sources


def same(actual, expected, key):
    np.testing.assert_equal(np.shape(actual), np.shape(expected), err_msg=key)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, err_msg=key)


def archived(path, meta, fixed, hashes):
    checked(path.with_suffix(".json"), hashes)
    raw, marker = record(path, meta, fixed)
    if marker["sha256"] != hashes[path.with_suffix(".npz")]:
        raise ValueError(f"Changed archived reading at {path}")
    return raw, marker


def checked_summary(root, hashes):
    path = root / "worlds.npz"
    checked(path, hashes)
    with np.load(path) as f:
        data = dict(f)
    np.testing.assert_array_equal(data["ticks"], C.HORIZONS)
    np.testing.assert_array_equal(data["steps"], C.STEPS)
    np.testing.assert_equal(data["switch"], 120000)
    return data


def measure(raw, marker, available):
    row = C.measure(raw, available)
    for kind in set(raw["kinds"]):
        np.testing.assert_array_equal(marker["held"][kind], row[kind], err_msg=kind)
    return row


def readings(out, previous, mixed, gates, hashes, sizes, sources):
    """Use the original masks of eligible objects, not the candidate detections, as denominators."""
    data = dict(ticks=C.HORIZONS, sizes=sizes)
    before, prior = checked_summary(previous, hashes), checked_summary(gates, hashes)
    k = C.STEPS.index(STEP)
    starts = dict(e=np.repeat(np.arange(C.W.COPIES), len(C.W.STARTS)), s=np.tile(C.W.STARTS, C.W.COPIES))
    count = 0
    for d, kinds in C.KINDS.items():
        fixed = dict(starts, kinds=kinds, ticks=C.HORIZONS)
        for i, (exam, exam_seed) in enumerate(C.EXAMS.items()):
            folder = Path("exams") / d / exam
            common = dict(domain=d, exam=exam, seed=exam_seed, starts=256, ticks=list(C.HORIZONS), batch=64)
            ref, meta = record(mixed / folder / "Mixed_s1_140000",
                               dict(common, run="Mixed_s1", step=140000, training_seed=1, life="Mixed_s1",
                                    global_step=140000, exposure=70000), fixed)
            available = np.isfinite(ref["dist"])
            if available.shape != (len(kinds), 256, 5) or not available[np.array(kinds) != "ball"].all():
                raise ValueError(f"Invalid eligibility in {folder}")
            common["frames"] = meta["frames"]
            for first, seed in product(C.ORDERS, (1, 2)):
                j = seed - 1
                label = f"{first}_Ordinary_s{seed}"
                choice = dict(domain=d, exam=exam, exam_seed=exam_seed, frames=common["frames"],
                              first=first, seed=seed, step=STEP, starts=256, context=24, recent=8, tie="ordinary")
                path = gates / "choices" / d / exam / f"{label}_{STEP}"
                original, _ = archived(path, dict(choice, arm="Ordinary"), starts, hashes)
                full_use = G.choices(original)
                references = {}
                for arm, view, step in (("Before", "Frozen", 0), ("Ordinary", "Ordinary", STEP)):
                    life = f"{first}_{arm}_s{seed}"
                    expected = dict(common, first=first, training_seed=seed, run=label, life=life, arm=arm,
                                    step=step, global_step=120000+step, exposure=120000 if first.lower() == d else step)
                    path = previous / folder / f"{life}_{step}"
                    raw, marker = archived(path, expected, fixed, hashes)
                    row = measure(raw, marker, available)
                    references[view] = raw, row
                    for field, values in row.items():
                        key = f"{first}_{d}_{arm}_{field}"
                        same(before[key][i, j, 0 if step == 0 else k], values, key)
                        key = f"{first}_{d}_{view}_{field}"
                        same(prior[key][i, j, k], values, key)
                current = references["Ordinary"][0]
                for fmt in FORMATS:
                    if fmt == "Full":
                        candidate, row = references["Frozen"]
                        use = full_use
                    else:
                        name = f"{first}_{fmt}_s{seed}"
                        extra = dict(sources[first, fmt, seed], arm="Compressed")
                        path = out / "choices" / d / exam / name
                        saved, _ = record(path, dict(choice, **extra), starts)
                        use = G.choices(saved)
                        np.testing.assert_array_equal(saved["combined_sq"], original["combined_sq"], err_msg=str(path))
                        forecast = dict(common, first=first, training_seed=seed, run=label, life=name, step=STEP,
                                        global_step=120000+STEP, exposure=120000 if first.lower() == d else STEP,
                                        **extra)
                        candidate, marker = record(out / folder / name, forecast, fixed)
                        row = measure(candidate, marker, available)
                    gated = G.selected(candidate, current, use, available)
                    if fmt == "Full":
                        for field, values in gated.items():
                            key = f"{first}_{d}_Gate_{field}"
                            same(prior[key][i, j, k], values, key)
                    prefix = f"{first}_{fmt}_{d}_"
                    for mode, readings in (("Raw", row), ("Gate", gated)):
                        for field, values in readings.items():
                            key = prefix + (field if field == "fast" else mode + "_" + field)
                            if key not in data:
                                data[key] = np.empty((4, 2, *np.shape(values)), dtype=int if field == "n" else float)
                            data[key][i, j] = values
                    count += 1
    np.testing.assert_equal(count, 192)
    return data


def decisions(data):
    """Check each recording and each training seed separately, using integer hit counts."""
    result = {}
    for first in C.ORDERS:
        result[first] = {}
        for fmt in FORMATS:
            row, passed = {}, True
            for domain, kinds in C.KINDS.items():
                prefix = f"{first}_{fmt}_{domain}_Gate_"
                ref = f"{first}_Full_{domain}_Gate_"
                n = data[ref + "n"][:, :, 1]
                if n.shape != (4, 2) or (n <= 0).any():
                    raise ValueError("Missing eligible targets")
                np.testing.assert_array_equal(data[prefix + "n"][:, :, 1], n)
                counts = np.stack([data[p + kinds[0]][:, :, 1] * n for p in (ref, prefix)])
                np.testing.assert_allclose(counts, np.rint(counts), rtol=0, atol=1e-10)
                full, candidate = np.rint(counts).astype(int)
                shortfall = np.maximum(0, full - candidate) * 100
                if (shortfall > 3 * n).any():
                    passed = False
                row[domain + "_pp"] = float((shortfall / n).max())
            result[first][fmt] = {**row, "worst_pp": max(row.values()), "pass": passed}
    qualifying = [f for f in FORMATS[1:] if all(result[first][f]["pass"] for first in C.ORDERS)]
    sizes = dict(zip(FORMATS, data["sizes"], strict=True))
    smallest = min((sizes[f] for f in qualifying), default=None)
    result["smallest"] = [f for f in qualifying if sizes[f] == smallest]
    return result


def verify(data, out):
    with np.load(out / "worlds.npz") as saved:
        np.testing.assert_equal(sorted(saved.files), sorted(data))
        for key, expected in data.items():
            same(saved[key], expected, key)
    report = json.loads((out / "decisions.json").read_text())
    expected = decisions(data)
    np.testing.assert_equal(sorted(report), sorted(expected))
    np.testing.assert_equal(report["smallest"], expected["smallest"])
    for first in C.ORDERS:
        np.testing.assert_equal(sorted(report[first]), sorted(FORMATS))
        for fmt, row in expected[first].items():
            got = report[first][fmt]
            if got["pass"] is not row["pass"] or set(got) != set(row):
                raise ValueError(f"Incorrect decision for {first} {fmt}")
            for field in ("court_pp", "discs_pp", "worst_pp"):
                same(got[field], row[field], f"{first} {fmt} {field}")


def recount(out, previous, mixed, gates):
    hashes = manifest(previous) | manifest(gates)
    sizes, sources = payloads(out, previous, hashes)
    data = readings(out, previous, mixed, gates, hashes, sizes, sources)
    verify(data, out)
    print("Verified 20 payloads and decoded models against eight checkpoints. "
          "Recounted 49,152 choices in 192 records, 160 new and 64 original forecasts, "
          "12 decisions and the smallest qualifying formats.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "mixed", "gates"):
        parser.add_argument("--" + name, type=Path, required=True)
    recount(**vars(parser.parse_args()))
