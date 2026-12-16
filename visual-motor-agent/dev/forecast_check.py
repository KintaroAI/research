"""Independent CPU check of training records, forecast.npz and decisions.json from vm-00161 onward.

An arm can refer to another experiment, e.g. Eight=/path/to/exp_00161.
The named source of each earlier exit supplies its trained weights and settings.
"""
import argparse
import hashlib
import importlib
import io
import json
from pathlib import Path

import numpy as np
import torch

import latent_wm as L
import long_clip_check as C
import wm_measures as W


STEPS = tuple(range(5000, 60001, 5000))
TICKS = (8, 16, 32, 64, 100)
# Each training arm specifies its module, block length and extra model settings.
TRAIN = {
    "Four": ("latent_wm", 4, {}), "Eight": ("latent_wm", 8, {}), "Sixteen": ("latent_wm", 16, {}),
    "Two": ("refine_wm", 8, dict(refine_steps=2)), "Quad": ("refine_wm", 8, dict(refine_steps=4)),
    "Change": ("decoder_wm", 8, dict(target="change")), "Repeat": ("decoder_wm", 8, dict(target="repeat")),
    "Adapt": ("pretrain_wm", 8, dict(pretrain_ticks=10000, after="adapt")),
    "Freeze": ("pretrain_wm", 8, dict(pretrain_ticks=10000, after="freeze")),
    "Ramp": ("progressive_wm", 8, dict(curriculum="ramp", span=60000)),
    "Always": ("progressive_wm", 8, dict(curriculum="always", span=60000)),
    "Single": ("latent_wm", 8, {}),
    "Coarse": ("grid_wm", 8, dict(grid_size=2)), "Fine": ("grid_wm", 8, dict(grid_size=8)),
    "Carry": ("memory_wm", 8, dict(memory="carry")), "Recent": ("memory_wm", 8, dict(memory="recent")),
    "Mask": ("regular_wm", 8, dict(perturb="mask")), "Jitter": ("regular_wm", 8, dict(perturb="jitter")),
}
EXITS = {"TwoFirst": ("Two", 1), "QuadFirst": ("Quad", 1), "QuadSecond": ("Quad", 2)}
LONG_RUNS = {"Carry": C.STEPS[:12], "Recent": C.STEPS[:12], "Ramp": C.STEPS[:12], "Always": C.STEPS[:12], "Single": C.STEPS}


def roots_for(out, arms):
    roots = {}
    for spec in arms:
        arm, _, path = spec.partition("=")
        if arm in roots or (arm not in TRAIN and arm not in EXITS):
            raise ValueError(f"Unknown or repeated arm {arm}")
        roots[arm] = Path(path) if path else out
    return roots


def settings(arm):
    source, exit_at = EXITS.get(arm, (arm, None))
    module, block, extra = TRAIN[source]
    cfg = dict(L.DEFAULT, clip=4, joint=1, block=block, window=24 + block, wide=1, tokens=16, **extra)
    if source == "Single":
        cfg.pop("two_blocks")  # vm-00159 predates this setting
    return source, module, exit_at or cfg.get("refine_steps", 1), cfg


def initial(run, seed, module, cfg, reference):
    """Rebuild initialization from the seed on CPU. Only load modules for the selected arms."""
    first = torch.load(run / "ckpt_00000000.pt", map_location="cpu", weights_only=True)
    np.testing.assert_equal(first["cfg"], cfg)
    model = importlib.import_module(module).Model
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        expected = model(cfg)
    torch.testing.assert_close(first["state"], expected.state_dict(), rtol=0, atol=0, msg=str(run))
    if reference is not None:
        # Block length changes the temporal embeddings and the random draws after them.
        for key, value in reference.items():
            same = cfg["block"] == 8 if key.startswith("predictor.") else module != "grid_wm"
            if same:
                tensor = first["state"][key]
                if module == "memory_wm" and key == "predictor.when":
                    tensor = tensor[1:]
                torch.testing.assert_close(tensor, value, rtol=0, atol=0, msg=f"{run} {key}")
    if module == "memory_wm":
        draws = np.random.default_rng([seed, 182]).integers(8, size=(120000 - 71, 8))
        gaps = np.array([0, 0, 0, 0, 8, 16, 24, 32], np.uint8)[draws]
        np.testing.assert_equal((run / "mask.sha256").read_text().strip(), hashlib.sha256(gaps).hexdigest())
    if module == "pretrain_wm":
        phases(run, first["state"], cfg["after"])
    return {k: L.n_params(getattr(expected, k)) for k in ("eye", "hand", "predictor")}


def phases(run, first, after):
    """The predictor is fixed through 10k. Check every later Freeze checkpoint against the switch."""
    boundary = None
    for step in STEPS:
        if after == "adapt" and 10000 < step < 60000:
            continue
        state = torch.load(run / f"ckpt_{step:08d}.pt", map_location="cpu", weights_only=True)["state"]
        if step <= 10000:
            for key in first:
                if key.startswith("predictor."):
                    torch.testing.assert_close(state[key], first[key], rtol=0, atol=0, msg=f"{run} {step} {key}")
            boundary = state
        else:
            for branch in ("eye.", "hand.", "predictor."):
                changed = any(not torch.equal(state[k], v) for k, v in boundary.items() if k.startswith(branch))
                np.testing.assert_equal(changed, after == "adapt" or branch == "predictor.",
                                        err_msg=f"{run} {step} {branch}")


def training(roots, archive):
    env = json.loads((Path(__file__).parent / "configs/W1_discs.json").read_text())["env"]
    env["renew"] = 500
    for seed in (1, 2):
        inputs = reference = None
        if archive is not None:
            old = archive / f"exp_00159/Four_s{seed}"
            inputs = C.inputs(old, 240000)
            reference = torch.load(old / "ckpt_00000000.pt", map_location="cpu", weights_only=True)["state"]
        seen = set()
        for arm, root in roots.items():
            source, module, _, cfg = settings(arm)
            run = root / f"{source}_s{seed}"
            if source == "Single":
                run = run.resolve()
                if archive is not None and not run.samefile(old):
                    raise ValueError(f"Single must refer to {old}")
            if run in seen:
                continue
            seen.add(run)
            saves = LONG_RUNS.get(source, STEPS)
            info = json.loads((run / "info.json").read_text())
            np.testing.assert_equal(info["seed"], seed)
            config = dict(env=env, online=dict(steps=saves[-1], batch=8, watch=1), model=cfg)
            np.testing.assert_equal(info["config"], config, err_msg=str(run))
            np.testing.assert_equal(run.with_suffix(".status").read_text().strip(), "0", err_msg=str(run))
            saved = {p.name for p in run.glob("ckpt_*.pt") if p.stat().st_size}
            if saved != {f"ckpt_{t:08d}.pt" for t in (0, *saves)} | {"ckpt_final.pt"}:
                raise ValueError(f"Invalid checkpoint sequence in {run}")
            stream = C.inputs(run, saves[-1])
            if inputs is not None:
                shared = min(len(inputs), len(stream))
                np.testing.assert_array_equal(stream[:shared], inputs[:shared], err_msg=str(run))
            if inputs is None or len(stream) > len(inputs):
                inputs = stream
            params = initial(run, seed, module, cfg, reference)
            np.testing.assert_equal(info["params"], params, err_msg=str(run))
            C.same_weights(run / f"ckpt_{saves[-1]:08d}.pt", run / "ckpt_final.pt")
        print(f"Seed {seed} checked {len(seen)} training runs, inputs, initial weights and checkpoint sequences")
    return env


def means(values, mask):
    """Per-horizon means, leaving an empty group undefined."""
    return [v[m].mean() if m.any() else np.nan for v, m in zip(np.moveaxis(values, -1, 0), np.moveaxis(mask, -1, 0))]


def measure(a, meta, copy_rmse):
    kinds = a["kinds"]
    food = kinds == "food"
    for key in ("dist", "found", "cdist", "cfound", "zero_dist", "zero_found", "area", "along", "aside"):
        np.testing.assert_equal(a[key].shape, a["straight"].shape, err_msg=key)
    for key in ("dist", "cdist", "zero_dist", "area", "sq", "zero_sq"):
        if not np.isfinite(a[key]).all() or np.any(a[key] < 0):
            raise ValueError(f"Invalid {key} in a disc record")
    np.testing.assert_array_equal(a["found"], a["cfound"])
    shift = a["shift"].astype(float)
    np.testing.assert_allclose(np.linalg.norm(shift, axis=-1), a["dist"], rtol=0, atol=1e-12)
    scores = W.hold_summary(a["dist"], a["found"], kinds)
    for kind, vals in scores.items():
        np.testing.assert_array_equal(vals["held"], meta["held"][kind])
    row = dict(food=scores["food"]["held"], poison=scores["poison"]["held"], lost=scores["food"]["lost"],
               area=C.areas(a["area"][food], a["cfound"][food]))
    for key, prefix in (("centre", "c"), ("still", "zero_"), ("line", "line_")):
        row[key] = W.hold_summary(a[prefix + "dist"], a.get(prefix + "found"), kinds)["food"]["held"]
    hits = (a["found"] & (a["dist"] <= W.HOLD))[food]
    straight = a["straight"][food]
    small = a["rad"][food] < 9.5
    row.update(straight=means(hits, straight), turn=means(hits, ~straight),
               small=hits[small].mean(0), large=hits[~small].mean(0))

    # Rotate the recorded shift back into the original direction of travel.
    angle = np.arctan2(a["first"][..., 1], a["first"][..., 0])
    offset = (shift[..., 0] + 1j * shift[..., 1]) * np.exp(-1j * angle[..., None])
    valid = a["straight"] & a["found"]
    for key, v in (("along", offset.real), ("aside", abs(offset.imag))):
        np.testing.assert_allclose(a[key], np.where(valid, v, np.nan), rtol=0, atol=1e-12)
        row[key] = means(v[food], valid[food])

    np.testing.assert_allclose(a["rmse"] ** 2 * 64**2, a["sq"], rtol=1e-12)
    for key, field in (("rmse", "sq"), ("still_rmse", "zero_sq")):
        np.testing.assert_equal(a[field].shape, (len(a["e"]), len(TICKS)))
        row[key] = [W.rmse(err, 64**2 * len(err)) for err in a[field].T]
    np.testing.assert_allclose(meta["next"]["copy_rmse"], copy_rmse, rtol=0, atol=1e-12)
    row["skill"] = 1 - (meta["next"]["rmse"] / copy_rmse) ** 2
    np.testing.assert_allclose(meta["next"]["skill"], row["skill"], rtol=0, atol=1e-12)
    for key in ("unique", "spread"):
        row[key] = a[key].item()
        np.testing.assert_equal(row[key], meta["activity"][key])
    return row


def read(path, expected, fixed, copy_rmse):
    meta = json.loads(path.with_suffix(".json").read_text())
    payload = path.with_suffix(".npz").read_bytes()
    expected = dict(expected, sha256=hashlib.sha256(payload).hexdigest())
    np.testing.assert_equal({k: meta[k] for k in expected}, expected, err_msg=str(path))
    with np.load(io.BytesIO(payload)) as file:
        a = dict(file)
    for key, value in fixed.items():
        np.testing.assert_array_equal(a[key], value, err_msg=f"{path} {key}")
    return measure(a, meta, copy_rmse)


def recount(roots, env, archive, steps, summary):
    np.testing.assert_array_equal(summary["ticks"], TICKS)
    np.testing.assert_array_equal(summary["steps"], steps)
    shape = (4, 2, len(steps))
    counts = {arm: {key: np.empty((*shape, 2), dtype=int) for key in ("food", "centre")} for arm in roots}
    for i, (name, seed) in enumerate(C.EXAMS.items()):
        exam = W.Exam({k: v for k, v in env.items() if k != "renew"}, seed=seed)
        mark = hashlib.sha256(exam.frames).hexdigest()[:16]
        if archive is not None:
            ref = archive / f"exp_00154/exams/{name}/BW_s1_60000.json"
            np.testing.assert_equal(mark, json.loads(ref.read_text())["frames"])
        e, s = exam.regular()
        copy_rmse = W.rmse(W.sq(exam.frames[e, s], exam.frames[e, s + 1]), len(e) * 64**2)
        first, on, _, kinds = W.on_course(exam, e, s, 100)
        line = W.seen_things(exam, e, s, 100, 2)[0]
        truth = exam.state["pos"][e[:, None], s[:, None] + np.array(TICKS)].transpose(2, 0, 1, 3)
        idx = np.array(TICKS) - 1
        fixed = dict(e=e, s=s, ticks=TICKS, kinds=kinds, first=first, straight=on[..., idx],
                     line_dist=line[..., idx], truth=truth, rad=exam.rad[e].T)
        for arm, root in roots.items():
            source, module, passes, cfg = settings(arm)
            for j in range(2):
                label = f"{arm}_s{j+1}"
                metadata = dict(life=label, run=f"{source}_s{j+1}", module=module, passes=passes, model=cfg,
                                training_seed=j+1, exam=name, seed=seed, frames=mark, starts=256, ticks=list(TICKS))
                for k, step in enumerate(steps):
                    path = root / "exams" / name / f"{label}_{step}"
                    row = read(path, dict(metadata, step=step), fixed, copy_rmse)
                    for field, value in row.items():
                        saved = summary[f"{arm}_{field}"]
                        np.testing.assert_equal(saved.shape, shape + np.shape(value), err_msg=f"{path} {field}")
                        np.testing.assert_allclose(saved[i, j, k], value, rtol=0, atol=1e-12, err_msg=f"{path} {field}")
                    for key, table in counts[arm].items():
                        table[i, j, k] = np.rint(512 * np.array(row[key][:2]))
        print(f"{name} ({mark}) verified {len(roots) * 2 * len(steps)} records")
    return counts


def compare(counts, pairs, decisions):
    labels = set()
    for pair in pairs:
        left, right = pair.split(":")
        for field in ("food", "centre"):
            for j, tick in enumerate(TICKS[:2]):
                label = f"{left} minus {right} {field} +{tick}"
                labels.add(label)
                a, b = (counts[arm][field][:, :, -6:, j] for arm in (left, right))
                delta = (a - b).mean(2) / 512
                verdict = C.verdict(a, b)
                drops = list(C.omissions(a, b, paired=True))
                saved = decisions[label]
                np.testing.assert_allclose(saved["delta"], delta, rtol=0, atol=1e-12, err_msg=label)
                np.testing.assert_allclose(saved["mean"], delta.mean(0), rtol=0, atol=1e-12, err_msg=label)
                np.testing.assert_equal(saved["verdict"], verdict, err_msg=label)
                np.testing.assert_equal(saved["omissions"], drops, err_msg=label)
                gaps = " ".join(f"{v:+.3f}" for v in 100 * delta.mean(0))
                print(label, "points by seed", gaps, verdict, f"{drops.count(verdict)}/6")
    np.testing.assert_equal(sorted(decisions), sorted(labels))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--compare", nargs="+", required=True)
    p.add_argument("--steps", nargs="+", type=int, default=STEPS)
    p.add_argument("--archive", type=Path, help="directory containing exp_00154 and exp_00159")
    args = p.parse_args()
    if len(args.steps) < 6 or sorted(set(args.steps)) != list(args.steps):
        p.error("Expected at least six ordered, distinct checkpoints")
    roots = roots_for(args.out, args.arms)
    environment = training(roots, args.archive)
    with np.load(args.out / "forecast.npz") as f:
        summary = dict(f)
    counts = recount(roots, environment, args.archive, args.steps, summary)
    compare(counts, args.compare, json.loads((args.out / "decisions.json").read_text()))
