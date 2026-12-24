"""Task 00419. Reproduce the pilot on its original GPU and report cross-device changes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from priming_audit import require
from ratecontrol_check import verified
import ratecontrol_eval as R
import tencontest_eval as E
import tencontest_open as O
import tencontest_verify as V


def verify(out, pilot, predict, truth, copied):
    """Use this run's Random weights on the pilot device. No float tolerance here."""
    files = R.manifest(pilot, R.PILOT)
    folder = out/"Random"

    def check(tick, data):
        loss = {w: data[w+"_loss"] for w in O.SIZES}
        images = {w: data[w+"_pixels"] for w in O.SIZES}
        for w, n in O.SIZES.items():
            require(loss[w].shape == (n,) and loss[w].dtype == np.float32
                    and images[w].shape == (n, 64, 64) and images[w].dtype == np.uint8,
                    f"Unexpected forecast at {tick} in {w}")
        row = dict(tick=tick, Full=E.measure(images, truth), Copy=copied)
        details = R.compare_pilot(pilot, files, tick, row, loss, images)
        require(all(record["changed_losses"] == 0 for record in details.values()),
                f"Expected identical pilot MSE at {tick}")
        return details

    jobs = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for tick in R.PREFIX:
            previous = verified(pilot, files, f"Random/state_{tick}.json")
            state = json.loads((folder/f"state_{tick}.json").read_text())
            require(state == json.loads(previous.read_text()), f"Different pilot state at {tick}")
            data = predict(R.vector(folder, tick))
            jobs[str(tick)] = pool.submit(check, tick, data)
        checks = {t: job.result() for t, job in jobs.items()}
    E.archive(out/"verified_prefix.json", checks, False)
    print("Matched pilot pixels, observed MSE bits and open scores at", len(checks),
          "Random checkpoints", flush=True)


@torch.inference_mode()
def regenerate(out, pilot, vision):
    torch.use_deterministic_algorithms(True)
    model = V.folio_check.initial(vision).cuda()
    inputs = V.encode(model)
    truth = E.targets("right")[1]["correct"]
    copied = E.measure({w: (E.court.visible() if w == "Breakout" else E.base.visible(w))[:, -1]
                        for w in E.ROWS}, truth)

    def predict(weights):
        torch.nn.utils.vector_to_parameters(torch.from_numpy(weights).cuda(),
                                            model.predictor.parameters())
        return V.regenerate(model, inputs)

    verify(out, pilot, predict, truth, copied)


def report(pilot, files, tick, row, loss, images):
    """Compare the 4090 results with the authenticated 3090 results. Deltas are new minus old."""
    path = verified(pilot, files, f"Random/test_{tick}.json")
    old = json.loads(path.read_text())
    require(old["tick"] == tick == row["tick"] and old["Copy"] == row["Copy"],
            f"Changed pilot question or checkpoint at {tick}")
    predictions = verified(pilot, files, f"Random/forecasts/{tick}_Full.npz")
    prior, pixels = O.read(predictions)
    details = {}
    for w in O.SIZES:
        scores = {}
        for k, world in {"A": "A", **O.OBJECTS}.items():
            if world != w:
                continue
            a, b = row["Full"]["counts"][k], old["Full"]["counts"][k]
            require(a["n"] == b["n"] and set(a) == set(b), f"Changed {k} counts at {tick}")
            scores[k] = {key: a[key]-b[key] for key in a if key != "n"}
            scores[k]["points"] = 100*scores[k]["hits"]/a["n"]
        levels = np.abs(images[w].astype(np.int16)-pixels[w])
        changed = np.count_nonzero(loss[w].view(np.uint32) != prior[w].view(np.uint32))
        details[w] = dict(changed_pixels=int(np.count_nonzero(levels)), max_level=int(levels.max()),
                          changed_losses=int(changed),
                          max_abs=float(np.abs(loss[w].astype(np.float64)-prior[w]).max()),
                          scores=scores)
    return details


def recount(out, pilot):
    R.recount(out, pilot, compare=report)
    checks = json.loads((out/"open_prefix.json").read_text())
    for w in O.SIZES:
        rows = [checks[str(t)][w] for t in R.PREFIX]
        print(w, "changed pixels", sum(r["changed_pixels"] for r in rows),
              "max level change", max(r["max_level"] for r in rows),
              "observed loss differences", sum(r["changed_losses"] for r in rows),
              "max absolute", max(r["max_abs"] for r in rows), flush=True)
        for k in rows[0]["scores"]:
            delta = [r["scores"][k]["points"] for r in rows]
            print(k, "accuracy change in percentage points", min(delta), "to", max(delta),
                  flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--vision", type=Path)
    mode.add_argument("--recount", action="store_true")
    args = parser.parse_args()
    if args.recount:
        recount(args.out, args.pilot)
    else:
        regenerate(args.out, args.pilot, args.vision)
