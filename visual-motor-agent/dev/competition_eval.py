"""Task 00333. Preserve the three-world probes and score E on matched D boards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

import assignment_eval as base
import competition_inputs as I
import cross_data
from folio_eval import archive, decode
from folio_train import initial
from priming_audit import require
from shift_scores import GLYPHS
from stream_live import save
from trace_train import original
from transition_eval import candidates


@torch.inference_mode()
def forecasts(folder, vision, ticks, weights):
    def restore(*args):
        return candidates(weights, *args)

    # Run the unchanged evaluation first, preserving even the archive field order.
    base.evaluate(folder, vision, ticks, 3, restore)
    codec, net = initial(vision, "cuda")
    history = I.exam()["history"]
    require(history.shape == (7, 128, 24, 16), "Invalid E histories")
    chunks = []
    for pages in np.split(history.reshape(896, 24, 16), 14):
        x = torch.from_numpy(cross_data.render(pages)).cuda()
        z = codec.codes(x)
        # Score a prediction of frames 17–24 from the first 16 frames only.
        masked = x.clone()
        masked[:, 16:] = 0
        prefix = codec.codes(masked)[:, :4].contiguous()
        masked[:, :16] = 0
        masked[:, 16:] = x[:, 16:]
        target = codec.codes(masked)[:, 4:]
        require(torch.equal(torch.cat((prefix, target), 1), z), "E evidence crossed the split")
        chunks.append((prefix, target, x[:, 16:], z))
    for tick in ticks:
        views = restore(folder, tick, 3, len(weights))
        # The D layout selects +7 and stores the first board at ages 0 and 3.
        # Only E histories enter these predictions.
        outputs = [base.candidate(codec, net, w, {"D": chunks}) for w in views]
        arrays = {"E"+k[1:]: np.stack([v[k] for v in outputs]) for k in outputs[0]}
        arrays["E_choice"] = base.choose(arrays["E_loss"])
        save(folder/f"extra_{tick}.npz", arrays)
        print(folder.name, tick, "E forecasts saved", flush=True)


def targets():
    d, e = cross_data.exam("D"), I.exam()
    np.testing.assert_array_equal(d["history"][:, :, -1], e["history"][:, :, -1], strict=True)
    truth = {w: GLYPHS[case["future"][:, :, 6]].reshape(896, 16)
             for w, case in (("D", d), ("E", e))}
    require((truth["D"] != truth["E"]).all(), "Every matched letter must disagree")
    return truth


def answers(path, world):
    with np.load(path) as f:
        loss = f[world+"_loss"]
        require(loss.shape == (3, 896, 2), "Wrong evidence shape")
        choice = base.choose(loss)
        np.testing.assert_array_equal(f[world+"_choice"], choice, strict=True)
        pixels = f[world+"_pixels"]
        sample = f[world+"_sample"]
    require(pixels.shape == (3, 896, 64, 64) and sample.shape == (3, 2, 8, 64, 64),
            "Wrong letter forecasts")
    np.testing.assert_array_equal(sample[:, :, 6], pixels[:, [0, 384]], strict=True)
    cells = np.broadcast_to(np.arange(16), (3, 896, 16))
    return decode(pixels, cells)[0], choice


def compare(guesses, truth, choices):
    """D and E can use different slots even on the same last visible board."""
    hits = {}
    for w in ("D", "E"):
        k = choices[w]
        require(k.shape == (len(truth[w]),) and k.dtype == np.uint8 and (k < 3).all(),
                "Invalid reader choices")
        selected = guesses[w][k, np.arange(len(k))]
        hits[w] = selected == truth[w]
        if w == "D":
            replacement = int((selected == truth["E"]).sum())
    return dict(E=int(hits["E"].sum()), D=int(hits["D"].sum()),
                both=int((hits["D"] & hits["E"]).sum()), replacement=replacement,
                choice=np.bincount(choices["E"], minlength=3).tolist())


def score(folder, ticks, workers):
    with np.load(folder/"selection.npz") as f:
        routes = {w: f[w+"_route"] for w in (*base.WORLDS, "E")}
    keys = {t: {w: routes[w][I.SAVES.index(t)] for w in base.WORLDS} for t in ticks}
    base.score(folder, ticks, 3, workers, keys)
    truth = targets()

    def one(t):
        guesses, auto = {}, {}
        for w, name in (("D", "test"), ("E", "extra")):
            guesses[w], auto[w] = answers(folder/f"{name}_{t}.npz", w)
        methods = {"Key": {"D": keys[t]["D"], "E": routes["E"][I.SAVES.index(t)]},
                   "Auto": auto}
        for i, name in enumerate(base.FORCED):
            methods[name] = {w: np.full_like(k, i) for w, k in auto.items()}
        result = {name: compare(guesses, truth, k) for name, k in methods.items()}
        old = json.loads((folder/f"test_{t}.json").read_text())
        for name, row in result.items():
            require(row["D"] == old[name]["D"]["correct"], "Changed D score")
        archive(folder/f"extra_{t}.json", result, False)
        return t, result["Key"]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for t, row in pool.map(one, ticks):
            print(folder.name, t, "Key", row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "vision", "discs"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--only", choices=("eval", "score"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--ticks", type=int, choices=I.SAVES, nargs="+", default=I.SAVES)
    args = p.parse_args()
    if args.workers < 1 or len(set(args.ticks)) != len(args.ticks):
        p.error("Require positive workers and distinct checkpoints")
    folder = args.out/"Steady"
    if args.only == "eval":
        state, _ = original(args.discs, 960000)
        forecasts(folder, args.vision, args.ticks, state["weights"].numpy())
    else:
        score(folder, args.ticks, args.workers)
