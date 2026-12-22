"""Task 00330. Audit the observed writer gate, matched budgets and learning."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import envelope_check as E
import folio_check as F
from folio_check import require
from folio_eval import archive
import ongoing_check as O
import packed_check as P
import selective_check as C
import spread_check as S
import vectors_check as V
import writer_check as W


def pauses(chosen):
    """Look for a change within the 31 edges ending at each current proposal."""
    require(chosen.ndim == 1 and chosen.size > 0 and chosen.dtype == np.uint8
            and (chosen < 3).all(), "Invalid proposed writers")
    edges = np.r_[0, np.cumsum(chosen[1:] != chosen[:-1])]
    first = np.maximum(0, np.arange(len(chosen))-31)
    return edges != edges[first]


def masks(chosen, ticks=O.SNAPSHOTS):
    # Reuse task 329's matched sampler with an independently derived skip mask.
    # No scene labels enter either assignment.
    writes = C.masks(chosen, pauses(chosen), ticks)
    return dict(All=chosen, Steady=writes["Pure"], Matched=writes["Matched"])


def common(folders, writes, states, losses):
    # The prior prefix checker uses Pure for its experimental arm.
    def rename(data):
        return dict(All=data["All"], Pure=data["Steady"], Matched=data["Matched"])
    first = C.common(*(rename(d) for d in (folders, writes, states, losses)))
    return {pair.replace("Pure", "Steady"): t for pair, t in first.items()}


def decision(arms, first, rate):
    s = arms["Steady"]
    require(s["counts"] == arms["Matched"]["counts"] and s["updates"] == arms["Matched"]["updates"],
            "Unmatched update budgets")
    gaps = {name: {k: s[k]-arms[name][k] for k in ("mean_d", "mean_joint")}
            for name in ("All", "Matched")}
    advance = s["advance"] and all(g["mean_d"] >= 2 for g in gaps.values())
    return dict(arms=arms, first_difference=first, rate=rate, gaps=gaps, advance=advance)


def audit(out, vision, discs, parent, prior, rates, control):
    rate, lr = P.rate_choice(json.loads((rates/"summary.json").read_text()))
    require(rate == "Ten" and lr == .0003, "Wrong learning rate")
    base, source = V.original(discs, 960000)
    model = F.initial(vision)
    ids = V.expected("Vectors", model.predictor)
    initial = O.original(base, ids)
    movie, selectors = O.inputs(parent, prior)
    selector = selectors["Provisional"]
    writes = masks(selector["chosen"])
    folders = dict(All=control/"Provisional", Steady=out/"Steady", Matched=out/"Matched")
    losses = dict(All=O.trace(folders["All"], selector, model.cfg, source, rate, lr))
    states = {}
    for name, folder in folders.items():
        if name != "All":
            losses[name] = C.trace(folder, folders["All"], writes[name])
        states[name] = C.checkpoints(folder, writes[name], ids, initial)
    first = common(folders, writes, states, losses)
    print("Verified observed proposals, skips, clocks and common prefixes", first, flush=True)
    codec, net = V.initial(vision, "cuda")
    for name, written in writes.items():
        O.replay(codec, net, base, ids, initial, movie, written, losses[name], states[name], lr)
        print(name, "replayed through tick 1000, checking both checkpoints", flush=True)
    # Ground truth is only introduced after checking every training decision.
    mixed = C.crossed(E.archived(prior/"stream.npz", C.STREAM)["labels"])
    probes, truth = V.probe_inputs(model), W.targets()
    cpu, decoded, arms = {}, {}, {}
    for name, folder in folders.items():
        rows = {}
        for i, t in enumerate(O.SAVES):
            path = folder/f"test_{t}.npz"
            data = json.loads(path.with_suffix(".json").read_text())
            P.probe(path, model, probes, base, ids, states[name][t][0], cpu)
            key = {w: selector[w+"_route"][i] for w in S.WORLDS}
            rows[str(t)] = W.reading(path, data, key, decoded, truth)
        if name == "All":
            prior_arm = json.loads((control/"summary.json").read_text())["arms"]["Provisional"]
            require(O.summarize(rows, writes[name]) == prior_arm, "Altered All control")
        arms[name] = C.summarize(rows, writes[name], mixed)
        print(name, "pure", arms[name]["pure"], "mixed", arms[name]["mixed"],
              "failed", arms[name]["failed"], flush=True)
    result = decision(arms, first, rate)
    print("Steady minus each control", result["gaps"], "advance", result["advance"], flush=True)
    archive(out/"summary.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision", "discs", "parent", "prior", "rates", "control"):
        p.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    audit(**vars(p.parse_args()))
