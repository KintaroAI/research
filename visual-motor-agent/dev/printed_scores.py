"""Task 00234. Apply the two character tests to frozen three-world checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from printed_check import check
from printed_train import load, CELL, SAVES
from world.printed_world import corpus, DEFAULT_CORPUS


def passes(scores):
    return (not scores["codec_paper_false_marks"] and
            all(100*row["total"]["correct"] >= 95*row["total"]["total"]
                for row in (scores["balanced"], scores["prose"])))


def evaluate(out, path):
    train = corpus("train", path)
    images, results = [], {}
    for tick in SAVES:
        codec = load(out, tick, "cpu")
        scores, image = check(codec, CELL, train)
        digest = hashlib.sha256((out / f"vision_{tick}.pt").read_bytes()).hexdigest()
        results[tick] = dict(codec=digest, text_pass=passes(scores), **scores)
        print(tick, scores["balanced"]["total"], scores["prose"]["total"], passes(scores))
        images.append(image)
    objects = json.loads((out / "objects.json").read_text())["scores"]
    final = SAVES[-1]
    accepted = results[final]["text_pass"] and objects[f"Learned_{final}"]["objects_pass"]
    report = dict(accepted=accepted, tick=final, cell=CELL, checkpoints=results)
    (out / "letters.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    Image.fromarray(np.vstack(images)).resize((384, 768), Image.Resampling.NEAREST).save(out / "learned.png")
    print("Pass for frozen prediction", accepted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    args = parser.parse_args()
    evaluate(args.out, args.corpus)
