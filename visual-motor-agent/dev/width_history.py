"""Task 00236 follow-up. Measure existing checkpoints at fixed width, without updates."""
import argparse
import json
from pathlib import Path
from statistics import fmean

import composite_eval as E
from printed_train import SAVES, load
import width_eval as W


def history(vision, shared, previous, corpus):
    models = {t: load(vision, t, "cpu") for t in SAVES}
    _, scores = W.moving(models, shared)
    train = W.P.corpus("train", corpus)
    frames = W.P.render(train[:4096], 16)
    for tick, model in models.items():
        row = scores[tick]
        row["text"] = W.edges(frames, W.P.reconstruct(model, frames, 0))
        row["mean"] = fmean(row[d]["edge_rmse"] for d in W.DOMAINS)
        print("Three-world vision", tick, row["mean"],
              [(d, row[d]["edge_rmse"], row[d]["contrast_pct"]) for d in W.DOMAINS])
    old = {}
    squares = W.target(W.squares.exam(1001, 3))
    for tick in (10000, 20000, 30000, 40000, 50000, 60000):
        model = E.load(previous, "Dense_s1", tick, "cpu")
        if model.cfg["code"] != 64:
            raise ValueError("Expected fixed width")
        old[tick] = W.edges(squares, W.P.reconstruct(model, squares, 0))
        print("Square vision", tick, old[tick]["edge_rmse"], old[tick]["contrast_pct"])
    return dict(shared=scores, squares=old)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("vision", "shared", "previous", "corpus", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    result = history(args.vision, args.shared, args.previous, args.corpus)
    ref = json.loads((args.out / "width.json").read_text())
    for domain in W.DOMAINS:
        if result["shared"][40000][domain] != ref["widths"]["64"]["edges"][domain]:
            raise ValueError("Different 40k results")
    if result["squares"][60000] != ref["transfer"]["scores"]["Dense_s1"]:
        raise ValueError("Different 60k results")
    (args.out / "history.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
