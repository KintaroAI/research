"""Tasks 00441–00442. Reconstruct the temperature draws and audit the action feedback."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cursortrace_verify as tracecheck
from cursorblock_verify import (CODES, END, R, V, command_loss, lights, optimizer, paired,
                                prior, read_json, require, trajectory)
from cursorboost_verify import PRACTICE

TRACE = "e80b6e0e2ca3658af68e43ed9d8f8e9f166ca09d450c7f6ee073036506194f07"
SEED = 44101
ARMS = ("Low", "Medium", "Adaptive")


def temperatures(arm, repeated, clear):
    """Compute the next decision's temperature from each completed transition."""
    n = len(repeated)
    if arm == "Repeat":
        previous = np.asarray(repeated[:-1], bool) & ~np.asarray(clear[:-1], bool)
        return np.r_[0., previous * .05]
    if arm != "Adaptive":
        return np.full(n, {"Low": .03, "Medium": .05}[arm])
    levels = np.ones(n, np.int32)
    for i in range(1, n):
        if not clear[i-1]:
            levels[i] = min(5, levels[i-1]+2) if repeated[i-1] else max(1, levels[i-1]-1)
    return levels/100


def sample(scores, temperature, uniform):
    """Count cumulative boundaries at or below each draw in U, D, L, R, C order."""
    logits = (scores-scores.max(axis=1, keepdims=True))/temperature[:, None]
    weights = np.exp(logits)
    probabilities = weights/weights.sum(axis=1, keepdims=True)
    cutoffs = np.cumsum(probabilities[:, :4], axis=1)
    return np.count_nonzero(cutoffs <= uniform[:, None], axis=1)


def winner(scores):
    maxima = scores == scores.max(axis=1, keepdims=True)
    return CODES[np.where(maxima.sum(axis=1) == 1, maxima.argmax(axis=1), 5)]


def stream(data, arm, signals):
    n = len(signals)
    raw = prior.array(data["squares"], (n, 4, 5, 8, 8), np.float32, "command patches")
    require(raw.min() >= 0 and raw.max() <= 1, "Invalid command brightness")
    hit = tracecheck.schedule("Trace", data)
    temperature = temperatures(arm, data["repeated"], data["credit"][:, 1])
    uniform = np.random.default_rng(SEED).random(n)
    levels = raw.mean((1, 3, 4), dtype=np.float64)
    adjusted = levels-.18*data["familiarity"]
    # Keep the original adjusted scores on greedy turns, including tie handling.
    # Overwrite only sampled rows with one-hot scores for the regenerated moves.
    # This rechecks every assumed familiarity value, repeated board and target boundary.
    active = temperature > 0
    scores = adjusted.copy()
    index = sample(adjusted[active], temperature[active], uniform[active])
    scores[active] = np.eye(5)[index]
    expected = trajectory(scores, "Ordinary")
    expected.update(proposed=winner(levels), greedy=winner(adjusted),
                    temperature=temperature, uniform=uniform)
    require(set(data) == {*expected, "squares", "errors", "rates", "credit"}, "Wrong fields")
    for k, value in expected.items():
        R.exact(data[k], value, arm+" "+k)
    errors = prior.array(data["errors"], (n, 3), np.float32, "live losses")
    require(errors.min() >= 0 and errors[:, 1:].max() <= 1, "Invalid prediction losses")
    for i in range(0, n, 2048):
        s = slice(i, i+2048)
        command = command_loss(raw[s], expected["actions"][s], signals[s])
        require((errors[s, 1]+1.e-8 >= errors[s, 2]/2+command).all(),
                "Pixel MSE cannot cover sampled command and outcome")
    return hit


def verify(folder, control, data, initial, reference, signals):
    arm = folder.name
    hit = stream(data, arm, signals)
    saved = tracecheck.snapshots(folder, initial, arm="Trace")
    for t in tracecheck.TRACES:
        vector = tracecheck.trace(folder, t)
        if data["credit"][t-1, 1]:
            require(not vector.any(), "Trace leaked across a target boundary")
    first = paired(reference, data, ({1: control},), ({1: saved[1]},))
    if arm == "Repeat" and first is not None:
        require(data["temperature"][first-1] == .05 and
                data["greedy"][first-1] == reference["actions"][first-1],
                "First divergence from Trace was not a sampled action")
    print(arm, "verified", END, "draws,", int(hit.sum()), "hits,",
          len(saved), "optimizer states. First move different from Trace at", first, flush=True)


def run(out, practice, trace, gpu, vision, repeat=False):
    files = R.manifest(practice, PRACTICE)
    prior_files = R.manifest(trace, TRACE)

    def source(name):
        return R.verified(trace, prior_files, "arms/Trace/"+name)

    previous = read_json(source("info.json"))
    parent = "practice/optimizer/100000.npz"
    require(previous["number"] == 425 and previous["arm"] == "Trace" and
            previous["parent"] == files[parent], "Wrong Trace baseline")
    R.verified(practice, files, parent)
    initial = V.optimizer(practice/"practice", END)
    R.exact(initial["weights"], np.load(source("weights/0.npy"), allow_pickle=False),
            "practice predictor and Trace start")
    signals = lights(END)
    if gpu:
        torch.use_deterministic_algorithms(True)
        require("4090" in torch.cuda.get_device_name(), "Use the original training card")
        codec, net = V.initial(vision, "cuda")
        net.requires_grad_(True)
        frozen = {k: v.cpu().clone() for k, v in codec.state_dict().items()}
        table = tracecheck.Table()
    else:
        control = optimizer(source("optimizer/1.npz"), 1)
        with np.load(source("stream.npz"), allow_pickle=False) as old:
            reference = dict(old)
    number, arms = (427, ("Repeat",)) if repeat else (426, ARMS)
    for arm in arms:
        folder = out/"arms"/arm
        expected = dict(previous, number=number, arm=arm, sample_seed=SEED)
        require(read_json(folder/"info.json") == expected, "Wrong settings for "+arm)
        with np.load(folder/"stream.npz", allow_pickle=False) as live:
            data = dict(live)
        if gpu:
            hit = tracecheck.schedule("Trace", data)
            early = np.flatnonzero(hit[:tracecheck.FIRST])
            first = int(early[0])+1 if early.size else None
            tracecheck.replay(folder, codec, net, initial, data, signals, table,
                              arm="Trace", first_hit=first)
            V.check_base(codec, frozen)
        else:
            verify(folder, control, data, initial, reference, signals)
        del data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--repeat", action="store_true", help="Audit the vm-00427 Repeat run")
    for flag in ("out", "practice", "trace", "vision"):
        parser.add_argument("--"+flag, type=Path, required=flag != "vision")
    args = parser.parse_args()
    if args.gpu and args.vision is None:
        parser.error("--gpu requires --vision")
    run(**vars(args))
