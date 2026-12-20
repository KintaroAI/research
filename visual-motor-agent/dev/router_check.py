"""Task 00230. Verify the frozen gate, training windows, outputs and matched comparisons on CPU."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np

import twenty_check as A
from twenty_check import read, require, verify


def reference(root, files):
    manifest = {Path(path): h for h, path in (line.split(maxsplit=1)
                for line in (root / "SHA256RESULT").read_text().splitlines())}
    for path in files:
        with (root / path).open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == manifest[Path(path)], path)


def early(root, previous, arm, seed):
    row = A.check_run(root, previous, arm, seed)
    if arm in ("Twenty", "Random"):
        with np.load(root / f"{arm}_s{seed}" / "training.npz") as f:
            row["training"]["last60k"] = row["training"]["all"]
            row["training"]["last25k"] = A.usage(f["ids"][-23450:], f["gains"][-23450:])
    return row


def decisions(table):
    """Recompute each criterion from its paired per-save rows after the independent pixel recount."""
    end = table["end"]
    late = list(range(end-25000, end+1, 5000))
    early_ticks = list(range(35000, 60001, 5000))
    long = end == 480000
    arms = ["Twenty", "Solo", "Random"] + (["Latest"] if long else [])
    flags = {}

    def series(arm, group="unseen", ticks=late):
        row = table["runs"][f"{arm}_s{seed}"]
        return np.array([(row["mean"] if arm == "Dense" else row["by_save"][str(t)])[group]["accuracy"][1]
                         for t in ticks])

    def delta(a, b):
        values = a-b
        return dict(gain=values.mean(), by_save=values,
                    leave_one_out=[(values.sum()-v)/5 for v in values])

    def check(key, value):
        flags[key] = flags.get(key, True) and bool(value)

    for seed in (1, 2):
        ref = table["comparison"][str(seed)]
        for arm, name in (("Twenty", "unseen"), ("Random", "random_unseen")):
            rows = {b: delta(series(arm), series(b)) for b in arms+["Dense"] if b != arm}
            verify(rows, ref[name], (str(seed)+name))
            for b, row in rows.items():
                check(f"{arm}_vs_{b}", row["gain"] >= .02)
            row = table["runs"][f"{arm}_s{seed}"]["shuffle"]["mean"]["unseen"]
            check(f"{arm}_routing", row["delta"][1] >= .02)
        for arm in arms:
            at_switch = series(arm, "first", [20000])[0]
            gained = at_switch-series("Dense", "first")[0]
            change = series(arm, "first").mean()-at_switch
            first = dict(acquisition=gained, change=change)
            if long:
                growth = {g: delta(series(arm, g), series(arm, g, early_ticks)) for g in A.GROUPS}
                verify(growth, ref["growth"][arm], f"Growth {seed} {arm}")
                check(f"{arm}_improved", growth["unseen"]["gain"] >= .02)
                first["early_change"] = series(arm, "first", early_ticks).mean()-at_switch
            verify(first, ref["first"][arm], f"First assignment {seed} {arm}")
            check(f"{arm}_acquired", gained >= .02)
            check(f"{arm}_retained", gained >= .02 and min(change, first.get("early_change", 0)) >= -.02)
    flags["primary"] = flags["Twenty_improved" if long else "Twenty_vs_Random"]
    require(flags == table["checks"], ("Decision thresholds", flags, table["checks"]))


def check(out, previous, twenty, mixed):
    table = read(out / "summary.json")
    require(table["end"] == 60000 and table["saves"] == list(A.SAVES), "Reading schedule")
    reference(twenty, ["summary.json", "switch.npz", "shades.npz", "Twenty_s1/training.npz",
                       "Twenty_s2/training.npz"])
    original = read(twenty / "summary.json")["runs"]
    with ProcessPoolExecutor(max_workers=8) as pool:
        tasks = {f"{arm}_s{seed}": pool.submit(early, out if arm == "Random" else twenty, previous, arm, seed)
                 for seed in (1, 2) for arm in ("Random", "Twenty", "Solo", "Dense")}
        for name, job in tasks.items():
            row = job.result()
            verify(row, table["runs"][name], name)
            if name in original:
                if "training" in row:
                    for key in ("last60k", "last25k"):
                        row["training"].pop(key)
                verify(row, original[name], name)
            print(name, "matched independent recount", flush=True)
    for seed in (1, 2):
        with (np.load(twenty / f"Twenty_s{seed}/training.npz") as learned,
              np.load(out / f"Random_s{seed}/training.npz") as fixed):
            np.testing.assert_array_equal(learned["starts"], fixed["starts"])
            for key in ("ids", "gains"):
                np.testing.assert_array_equal(learned[key][0], fixed[key][0])
        first = None
        for t in A.SAVES:
            with np.load(out / f"Random_s{seed}/routes_{t}.npz") as routes:
                observed = tuple(routes[key][..., 0, :] for key in ("ids", "gains"))
                if first is not None:
                    for a, b in zip(first, observed, strict=True):
                        np.testing.assert_array_equal(a, b)
                first = observed
    decisions(table)
    for key, frames in A.slow_switch.streams(mixed).items():
        for arm, root in (("Random", out), ("Twenty", twenty)):
            verify(A.check_stream(root / f"{key}.npz", frames), table["clips"][arm][key], arm+key)
    print("Verified 60 archives (552,960 scored frames), frozen gates, routes, scores and comparisons.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "previous", "twenty", "mixed"):
        p.add_argument("--"+name, type=Path, required=True)
    check(**vars(p.parse_args()))
