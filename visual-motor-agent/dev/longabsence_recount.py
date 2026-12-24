"""Task 00421. Independently recount the four open series from saved forecast pixels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from folio_eval import archive
from longabsence import ARMS, SAVES
from priming_audit import require
import tencontest_open as O


def recount(out):
    """Rebuild the open targets and copy baseline without using the inference scorer."""
    for arm in ARMS:
        folder = out/arm
        require({p.name for p in (folder/"forecasts").glob("*.npz")} ==
                {f"{t}_Full.npz" for t in SAVES}, f"Unexpected {arm} forecast files")
        require({p.name for p in folder.glob("test_*.json")} ==
                {f"test_{t}.json" for t in SAVES}, f"Unexpected {arm} test files")
    target, last = O.questions()
    copied = O.score(O.decode(last, target))

    def score(folder, tick):
        losses, images = O.read(folder/"forecasts"/f"{tick}_Full.npz")
        decoded = O.decode(images, target)
        row = dict(tick=tick, Full=O.score(decoded), Copy=copied)
        # Every shift age contains 128 boards of 16 cells, in the same order.
        counts = decoded["A"].reshape(7, 128).sum(1).tolist()
        require(sum(counts) == row["Full"]["counts"]["A"]["hits"] and
                all(0 <= n <= 2048 for n in counts), f"Invalid ages for {folder.name} at {tick}")
        require(json.loads((folder/f"test_{tick}.json").read_text()) == row,
                f"Open recount mismatch for {folder.name} at {tick}")
        # Check the shared start even when a pixel or float32 difference leaves hits unchanged.
        initial = None
        if tick == 0:
            initial = {w: (images[w].tobytes(), losses[w].tobytes()) for w in O.SIZES}
        return row, counts, initial

    probes, ages = {}, {}
    start = None
    with ThreadPoolExecutor(max_workers=8) as pool:
        for arm in ARMS:
            jobs = {t: pool.submit(score, out/arm, t) for t in SAVES}
            probes[arm], ages[arm] = {}, {}
            for t, job in jobs.items():
                row, counts, initial = job.result()
                if t == 0:
                    if start is None:
                        start = initial, row
                    require((initial, row) == start, f"Different initial forecasts for {arm}")
                probes[arm][str(t)] = row
                ages[arm][str(t)] = counts
            print("Independently recounted", arm, len(jobs), "open forecasts", flush=True)
    print("All initial pixels, observed MSE bits and scores matched", flush=True)
    archive(out/"ages.json", ages, False)
    archive(out/"probes.json", probes, False)
    return probes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    recount(parser.parse_args().out)
