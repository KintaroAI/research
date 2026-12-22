"""Task 00357. Compare inherited state on common and conflicting F cells."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import cede_eval as C
from folio_eval import archive
import nearby_eval as N
from priming_audit import require
import repack_eval as R
from trace_train import original


ARMS = ("Full", "Values", "Base")
SAVES = (0, 44, 64, 100, 150, 250, 500, 1000, 3000, 6000)


def inventory(out, arms, ticks, frozen):
    ids, shared, unique, records = None, {}, {}, {}
    for arm in arms:
        current, vectors, readings = R.inventory(out/arm, ticks, frozen)
        if ids is None:
            ids = current
        np.testing.assert_array_equal(current, ids, strict=True)
        unique.update(vectors)
        for (report, t), (names, key) in readings.items():
            require(len(names) == (4 if t < 44 else 5), "Unexpected recruitment time")
            if t in shared:
                for w in R.ROWS:
                    np.testing.assert_array_equal(key[w], shared[t][w], strict=True)
            shared[t] = key
            records[arm, report, t] = names, key
    return ids, unique, records


def table(slots, key, truth, copy):
    rows = N.table(slots, key, truth, copy)
    common = truth["D"] == truth["F"]
    losses = np.stack([s["F"][0] for s in slots])
    answers = np.stack([s["F"][1] for s in slots])
    choices = {"Key": key["F"], "Auto": losses.argmin(0)}
    for i, name in enumerate(C.veto.methods(len(slots))):
        choices[name] = np.full(len(common), i)
    if len(slots) == 5:
        # At opening the fourth option is the reference. Only after recruitment
        # can we isolate F retrieval by holding the D route fixed.
        choices["ForcedF"] = choices["Fourth"]
        forced = dict(key, F=choices["ForcedF"])
        rows["ForcedF"] = N.table(slots, forced, truth, copy)["Key"]
    for method, ids in choices.items():
        new = answers[ids, np.arange(len(ids))] == truth["F"]
        rows[method]["pct"]["F_common"] = 100*float(new[common].mean())
    return rows


def evaluate(out, vision, discs, letter, ticks, arms, workers):
    # Each arm records its own E routes. Keep the vm-00318 argument for
    # compatibility with the other six-world evaluation commands.
    require(workers > 0 and len(set(ticks)) == len(ticks) and len(set(arms)) == len(arms),
            "Invalid workers, readings or arms")
    state, _ = original(discs, 960000)
    frozen = state["weights"].numpy()
    ids, unique, records = inventory(out, arms, ticks, frozen)
    pending = {k: v for k, v in unique.items() if not (out/"forecasts"/f"{k}.npz").is_file()}
    if pending:
        N.forecasts(out, vision, frozen, ids, pending)
    truth = C.letters.targets()
    truth["F"] = N.GLYPHS[N.I.exam()["future"][:, :, 6]].reshape(896, 16)
    C.cross_discs.cases()
    copy = C.court.measure(C.court.visible()[:, -1])

    def read(name):
        with np.load(out/"forecasts"/f"{name}.npz") as f:
            return N.unpack(f)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        cache = dict(zip(unique, pool.map(read, unique), strict=True))
    for (arm, report, tick), (names, key) in records.items():
        rows = table([cache[name] for name in names], key, truth, copy)
        archive(out/arm/f"{report}score_{tick}.json", rows, False)
        print(arm, report or "visible", tick, rows["Key"]["pct"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs", "letter"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ticks", type=int, nargs="+", choices=SAVES, default=SAVES)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    evaluate(**vars(p.parse_args()))
