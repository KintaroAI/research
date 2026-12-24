"""Task 00420. Recount the new run and both archived controls from open forecast pixels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from folio_eval import archive
from priming_audit import require
from ratecontrol import SAVES, manifest
import tencontest_open as O
from writebudget import ARM, ARMS, CONTROL, verified


def recount(out, control):
    files = manifest(control, CONTROL)
    controls = set(ARMS)-{ARM}
    ticks = {str(t) for t in SAVES}

    def prior(name):
        data = json.loads(verified(control, files, name).read_text())
        require(set(data) == controls and all(set(rows) == ticks for rows in data.values()),
                f"Unexpected control inventory in {name}")
        return data

    previous = prior("probes.json")
    previous_ages = prior("ages.json")
    target, last = O.questions()
    copied = O.score(O.decode(last, target))

    def score(arm, tick):
        def source(name):
            if arm == ARM:
                return out/arm/name
            return verified(control, files, f"{arm}/{name}")

        losses, images = O.read(source(f"forecasts/{tick}_Full.npz"))
        decoded = O.decode(images, target)
        row = dict(tick=tick, Full=O.score(decoded), Copy=copied)
        # The open questions enumerate 128 boards at each successive shift age.
        counts = decoded["A"].reshape(7, 128).sum(1).tolist()
        require(sum(counts) == row["Full"]["counts"]["A"]["hits"] and
                all(0 <= x <= 2048 for x in counts), f"Invalid ages for {arm} at {tick}")
        require(row == json.loads(source(f"test_{tick}.json").read_text()),
                f"Open recount mismatch for {arm} at {tick}")
        if arm in controls:
            require(previous[arm][str(tick)] == row, f"Changed control scores for {arm} at {tick}")
            require(previous_ages[arm][str(tick)] == counts,
                    f"Changed control ages for {arm} at {tick}")
        # O.read has checked shapes and dtypes. Include every float32 bit in the comparison.
        initial = None
        if tick == 0:
            initial = {w: (images[w].tobytes(), losses[w].tobytes()) for w in O.SIZES}
        return row, counts, initial

    probes, ages = {}, {}
    start = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        for arm in ARMS:
            folder = (out if arm == ARM else control)/arm
            require({p.name for p in (folder/"forecasts").glob("*.npz")} ==
                    {f"{t}_Full.npz" for t in SAVES}, f"Unexpected {arm} forecast files")
            require({p.name for p in folder.glob("test_*.json")} ==
                    {f"test_{t}.json" for t in SAVES}, f"Unexpected {arm} test files")
            jobs = {t: pool.submit(score, arm, t) for t in SAVES}
            probes[arm], ages[arm] = {}, {}
            for t in SAVES:
                row, counts, initial = jobs[t].result()
                if t == 0:
                    if start is None:
                        start = initial
                    require(initial == start, f"Different initial pixels or MSE for {arm}")
                probes[arm][str(t)] = row
                ages[arm][str(t)] = counts
            print("Independently recounted", arm, len(jobs), "open forecasts", flush=True)
    print("All initial pixels and MSE bits matched. Reproduced both control archives.", flush=True)
    archive(out/"ages.json", ages, False)
    archive(out/"probes.json", probes, False)
    return probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    recount(args.out, args.control)
