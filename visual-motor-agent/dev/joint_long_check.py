"""Task 00218. Audit both 60k prefixes, the replay continuation and fixed roles on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np

import cadence_check as C
from cadence_check import require
from energy_check import clock_rows
import fixed_mask_check as F
import learning_mask_check as K


RESUME, END, VISIT, PERIOD = 60000, 240000, 2000, 12000
PREFIX = RESUME - 31
RUNS = {f"Long{rule}_s{seed}": (rule, seed) for rule in ("C", "Known") for seed in (1, 2)}


def assignments(rule, seed, starts, choice, error):
    """Reconstruct the label from the end frame, including on draws from before the restart."""
    require(rule in ("C", "Known") and seed in (1, 2), "Invalid rule or seed")
    require(starts.dtype == np.int64, "Invalid replay origin type")
    np.testing.assert_array_equal(starts, C.replay(seed, END), err_msg="Replay sequence")
    require(choice.dtype == np.int8 and choice.shape == starts.shape, "Invalid assignments")
    require(error.dtype == np.int64 and error.shape == starts.shape + (2,)
            and error.min() >= 0 and error.max() <= 8 * 64**2 * 255**2, "Invalid pixel errors")
    worlds = np.repeat(np.tile([seed-1, 2-seed], END//(2*VISIT)), VISIT)
    labels = worlds[starts + 31]
    if rule == "C":
        expected = error.argmin(2)
        expected[:500] = 2
    else:
        expected = labels
    np.testing.assert_array_equal(choice, expected, err_msg="Training assignment")
    return labels, worlds[starts] == labels


def updates(choice):
    return [int(np.any(choice == side, axis=1).sum()) for side in (0, 1)]


def period(choice, world, pure, ties):
    """Report counts, retaining the roles at 60k even if the two paths exchange jobs."""
    decision = K.decision("Long", choice, world, pure)
    summary = dict(pure=decision["last_pure"], specialized=decision["specialized"],
                   monopoly=decision["monopoly"], updates=updates(choice))
    for name, columns in (("newest", slice(0, 1)), ("replay", slice(1, None))):
        c, clean = choice[:, columns], pure[:, columns]
        wrong = c != world[:, columns]
        summary[name] = dict(n=c.size, a=int((c == 0).sum()), mixed=int((~clean).sum()),
                             mixed_wrong=int((~clean & wrong).sum()), pure_wrong=int((clean & wrong).sum()),
                             ties=int(ties[:, columns].sum()))
    return summary


def extension(choice, world, pure, ties):
    """Every new tick has a batch, including the first 31 mixed windows at 60,001."""
    totals = period(choice, world, pure, ties)
    visits, intervals = [], []
    for i in range(0, len(choice), VISIT):
        rows = slice(i, i+VISIT)
        batch, clean = choice[rows], pure[rows, 0]
        a = batch == 0
        visits.append(dict(step=RESUME+i+VISIT, world=int(world[i, 0]), n=batch.size,
                           pure_n=int(clean.sum()), pure_a=int(a[clean, 0].sum()),
                           newest_a=int(a[:, 0].sum()), replay_a=int(a[:, 1:].sum()),
                           updates=updates(batch)))
    for i in range(0, len(choice), PERIOD):
        rows = slice(i, i+PERIOD)
        block = period(choice[rows], world[rows], pure[rows], ties[rows])
        intervals.append(dict(step=RESUME+i+PERIOD, **block))
    final = intervals[-1]
    return dict(visits=visits, intervals=intervals, specialized=final["specialized"],
                monopoly=final["monopoly"], last_pure=final["pure"],
                last_n=choice[-PERIOD:].size, last_a=int((choice[-PERIOD:] == 0).sum()),
                pure=totals["pure"], newest=totals["newest"], replay=totals["replay"],
                new_updates=totals["updates"])


def restored(path, prefix, params, mask):
    """Check the copied log, the recomputed 60k signatures and the original packed states."""
    before = (prefix / "boundaries.jsonl").read_bytes()
    log = (path / "boundaries.jsonl").read_bytes()
    require(log.startswith(before), (path, "Changed boundary prefix"))
    rows = [json.loads(line) for line in log.splitlines()]
    require([r["step"] for r in rows] == list(range(0, END+1, VISIT)), "Unexpected visit boundaries")
    times = np.array([r["elapsed"] for r in rows])
    require(np.isfinite(times).all() and (np.diff(times) > 0).all(), "Invalid cumulative time")
    old = json.loads(before.splitlines()[-1])
    state = C.read(path / "restored.json")
    require(old["step"] == RESUME and all(state[k] == old[k] for k in ("step", "halves", "forecasts", "updates")),
            (path, "State after restoration"))
    label, indices = mask
    ckpt = C.load(prefix / "training.pt")
    require(ckpt["routed"] and ckpt["mask_sha256"] == label and ckpt["updates"] == old["updates"],
            (prefix, "Wrong training state"))
    dense = C.vector(ckpt["state"], params, prefix).numpy()
    for idx, half, opt in zip(indices, old["halves"], ckpt["optimizers"], strict=True):
        require(F.digest(dense[idx]) == half["weight"], (prefix, "Wrong starting weights"))
        F.check_optimizer(opt, len(idx), half)
    return [half["step"] for half in old["halves"]]


def check(out, previous, tapes, joint, known, run, params, mask):
    rule, seed = RUNS[run]
    prefix = (joint if rule == "C" else known) / f"Cold{rule}_s{seed}"
    path, ref = out / run, previous / f"Routed_s{seed}"
    with np.load(path / "events.npz") as data, np.load(prefix / "events.npz") as old:
        starts, choice, error = (data[k] for k in ("starts", "choice", "error"))
        for name, arr in (("starts", starts), ("choice", choice), ("error", error)):
            np.testing.assert_array_equal(arr[:PREFIX], old[name], strict=True,
                                          err_msg=f"Changed 60k {name} in {run}")
    world, pure = assignments(rule, seed, starts, choice, error)
    label, indices = mask
    env = C.environments()
    for folder, start, steps in ((prefix, "Cold", RESUME), (path, "Long", END)):
        config = dict(env=env["discs"], court=env["court"], model=C.MODEL,
                      online=dict(steps=steps, batch=8, watch=1))
        expected = dict(start=start, rule=rule, seed=seed, first=C.DOMAINS[seed-1], block=VISIT,
                        mask_sha256=label, views=list(C.DOMAINS), kind="latent", config=config,
                        draws_sha256=F.digest(starts[:steps-31]),
                        stream_sha256=K.verify_stream(tapes, ref, start, seed, steps))
        if start == "Long":
            expected.update(prefix=prefix.name, resume_tick=RESUME)
        info = C.read(folder / "info.json")
        np.testing.assert_equal({k: info.get(k) for k in expected}, expected, err_msg=str(folder))
    prior = restored(path, prefix, params, mask)
    counts = K.check_states(path, ref, "Long", clock_rows(choice), indices, params, label)
    rows = slice(PREFIX, None)
    report = extension(choice[rows], world[rows], pure[rows], error[rows, :, 0] == error[rows, :, 1])
    np.testing.assert_array_equal(np.subtract(counts, prior), report["new_updates"])
    return dict(updates=counts, prior_updates=prior, **report)


def audit(out, previous, tapes, joint, known, run=None):
    params = dict(C.L.Model(C.MODEL).named_parameters())
    mask = F.partition(out, params)
    require((out / "mask.bin").read_bytes() == (previous / "mask.bin").read_bytes(), "Changed mask")
    rows = {}
    for name in ([run] if run else RUNS):
        r = rows[name] = check(out, previous, tapes, joint, known, name, params, mask)
        print(name, "new updates", r["new_updates"], "final pure", r["last_pure"],
              "specialized", r["specialized"], "monopoly", r["monopoly"], flush=True)
    if run is None:
        passed = all(rows[f"LongC_s{seed}"]["specialized"] for seed in (1, 2))
        (out / "events.json").write_text(json.dumps(dict(runs=rows, persistence=passed),
                                                   allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "previous", "tapes", "joint", "known"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--run", choices=RUNS)
    audit(**vars(parser.parse_args()))
