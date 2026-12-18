"""Task 00208. Check the actual assemblies, raw readings and two restoration tests."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

import consolidation_check as C
from court_check import record
import parts


MODULES = ("eye", "predictor", "hand")
MASKS = tuple(map("".join, product("FU", repeat=3)))
STEPS = (2000, 20000)


def manifest(root):
    return {Path(path): digest for digest, path in
            (line.split(maxsplit=1) for line in (root / "SHA256RESULT").read_text().splitlines())}


def checked(path, root, hashes):
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if hashes[path.relative_to(root)] != digest:
        raise ValueError(f"Damaged source {path}")
    return digest


def assembly(actual, frozen, updated, mask):
    """Test the complete state against the two source files by parameter name."""
    if mask not in MASKS or actual.keys() != frozen.keys() or actual.keys() != updated.keys():
        raise ValueError("Incorrect mask or state keys")
    for name, tensor in actual.items():
        part = MODULES.index(name.split(".")[0])
        expected = frozen[name] if mask[part] == "F" else updated[name]
        torch.testing.assert_close(tensor, expected, rtol=0, atol=0, msg=f"{mask} {name}")


def components(previous, hashes):
    """Load raw checkpoint files independently of the composition code, then exercise its adapter."""
    if sorted(parts.MASKS) != list(MASKS) or set(parts.PARTIAL) != set(MASKS) - {"FFF", "UUU"}:
        raise ValueError("Unexpected component combinations")
    weights, sizes = {}, {}
    for first, seed in product(C.ORDERS, (1, 2)):
        run = previous / f"{first}_Ordinary_s{seed}"
        checked(run / "info.json", previous, hashes)
        info = json.loads((run / "info.json").read_text())
        state, digest = {}, {}
        for step in (0, *STEPS):
            path = run / f"ckpt_{step:08d}.pt"
            digest[step] = checked(path, previous, hashes)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            np.testing.assert_equal(saved["cfg"], info["config"]["model"], err_msg=str(path))
            state[step] = saved["state"]
            counts = {m: sum(t.numel() for key, t in state[step].items() if key.startswith(m + "."))
                      for m in MODULES}
            if not sizes:
                sizes = counts
            if counts != sizes or counts != info["params"] or not all(counts.values()):
                raise ValueError(f"Unexpected module sizes at {path}")
        for step in STEPS:
            weights[first, seed, step] = [digest[0], digest[step]]
            for mask in MASKS:
                adapter = parts.adapter(previous, first, mask, seed, step)
                try:
                    model = adapter.model
                    actual = model.state_dict()
                    if model.training or actual.keys() != dict(model.named_parameters()).keys():
                        raise ValueError(f"Expected an evaluation model with only parameters at {run}")
                    assembly(actual, state[0], state[step], mask)
                finally:
                    adapter.close()
    return weights, sizes


def readings(out, previous, mixed, hashes, weights):
    data = dict(steps=STEPS, ticks=C.HORIZONS)
    checked(previous / "worlds.npz", previous, hashes)
    with np.load(previous / "worlds.npz") as f:
        prior = dict(f)
    np.testing.assert_array_equal(prior["steps"], C.STEPS)
    np.testing.assert_array_equal(prior["ticks"], C.HORIZONS)
    count = 0
    for d, kinds in C.KINDS.items():
        fixed = dict(e=np.repeat(np.arange(C.W.COPIES), len(C.W.STARTS)),
                     s=np.tile(C.W.STARTS, C.W.COPIES), ticks=C.HORIZONS, kinds=kinds)
        for i, (exam, exam_seed) in enumerate(C.EXAMS.items()):
            folder = Path("exams") / d / exam
            common = dict(domain=d, exam=exam, seed=exam_seed, starts=256, batch=64, ticks=list(C.HORIZONS))
            ref, meta = record(mixed / folder / "Mixed_s1_140000",
                               dict(common, run="Mixed_s1", training_seed=1, step=140000), fixed)
            available = np.isfinite(ref["dist"])
            if available.shape != (len(kinds), 256, 5) or not available[np.array(kinds) != "ball"].all():
                raise ValueError(f"Unexpected reference availability at {folder}")
            common["frames"] = meta["frames"]
            for first, mask, seed in product(C.ORDERS, MASKS, (1, 2)):
                for k, step in enumerate((0,) if mask == "FFF" else STEPS):
                    meta = dict(common, first=first, training_seed=seed, step=step)
                    if mask in ("FFF", "UUU"):
                        arm = "Before" if mask == "FFF" else "Ordinary"
                        label = f"{first}_{arm}_s{seed}"
                        path = previous / folder / f"{label}_{step}"
                        checked(path.with_suffix(".json"), previous, hashes)
                        meta.update(arm=arm, life=label, run=f"{first}_Ordinary_s{seed}",
                                    global_step=120000+step, exposure=120000 if first.lower() == d else step)
                    else:
                        path = out / folder / f"{first}_{mask}_s{seed}_{step}"
                        meta.update(mask=mask, weights=weights[first, seed, step])
                    raw, marker = record(path, meta, fixed)
                    if "arm" in meta and marker["sha256"] != hashes[path.with_suffix(".npz").relative_to(previous)]:
                        raise ValueError(f"Changed reference at {path}")
                    values = C.measure(raw, available)
                    for kind in set(kinds):
                        np.testing.assert_array_equal(marker["held"][kind], values[kind], err_msg=str(path))
                    for field, row in values.items():
                        if mask in ("FFF", "UUU"):
                            old = prior[f"{first}_{d}_{arm}_{field}"]
                            index = 0 if mask == "FFF" else C.STEPS.index(step)
                            np.testing.assert_allclose(old[i, seed-1, index], row, rtol=0, atol=1e-12, err_msg=str(path))
                        key = f"{first}_{mask}_{d}_{field}"
                        if key not in data:
                            data[key] = np.empty((4, 2, 2, 5), dtype=int if field == "n" else float)
                        data[key][i, seed-1, slice(None) if mask == "FFF" else k] = row
                    count += 1
    assert count == 480
    return data


def skill(hits, floor, reference, n):
    """Lead on both seeds in three common recordings. Closeness must hold in all eight cells."""
    ahead = ((hits - floor) * 100 >= 3 * n).all(1).sum() >= 3
    close = ((hits - reference) * 100 >= -3 * n).all()
    return bool(ahead), bool(close)


def decisions(data, sizes):
    result = {}
    for first in C.ORDERS:
        old = first.lower()
        new = "court" if old == "discs" else "discs"
        counts, hits = {}, {}
        for domain in (old, new):
            for mask in MASKS:
                prefix = f"{first}_{mask}_{domain}_"
                n = data[prefix + "n"][:, :, 1, 1]
                np.testing.assert_array_equal(counts.setdefault(domain, n), n)
                if np.any(n < 1):
                    raise ValueError("Missing eligible targets")
                held = data[prefix + C.KINDS[domain][0]][:, :, 1, 1] * n
                np.testing.assert_allclose(held, np.rint(held), rtol=0, atol=1e-10)
                hits[domain, mask] = np.rint(held).astype(int)
        result[first] = {}
        for mask in MASKS:
            old_gain, old_close = skill(hits[old, mask], hits[old, "UUU"], hits[old, "FFF"], counts[old])
            new_gain, new_close = skill(hits[new, mask], hits[new, "FFF"], hits[new, "UUU"], counts[new])
            cost = sum(sizes[part] for part, flag in zip(MODULES, mask, strict=True) if flag == "F")
            restore = old_gain and old_close
            result[first][mask] = dict(old_gain=old_gain, old_close=old_close, new_gain=new_gain, new_close=new_close,
                                       restore=restore, both=restore and new_gain and new_close, extra=cost)
    return result


def recount(out, previous, mixed):
    hashes = manifest(previous)
    weights, sizes = components(previous, hashes)
    data = readings(out, previous, mixed, hashes, weights)
    with np.load(out / "worlds.npz") as saved:
        assert set(saved.files) == set(data)
        for key, expected in data.items():
            actual = saved[key]
            np.testing.assert_equal(actual.shape, np.shape(expected), err_msg=key)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12, err_msg=key)
    np.testing.assert_equal(json.loads((out / "decisions.json").read_text()), decisions(data, sizes))
    print("Verified 64 model assemblies against 12 source checkpoints, recounted 384 new and "
          "96 reference records, matched all 16 decisions and parameter costs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--mixed", type=Path, required=True)
    recount(**vars(parser.parse_args()))
