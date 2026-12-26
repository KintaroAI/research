"""Task 491. Verify moving targets, frozen projections, value scores and planned routes on CPU."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import mazecursor_verify as maze
from navlatent import Dynamics
import navlatent_verify as dynamics
import navplan_verify as planner
from navvalue import Value
import navvalue_verify as value
from paired_verify import read
from pairedbase import initial, VISION
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified


STEPS, BATCH = 4000, 192
SEED, HEAD_SEED = 48801, 48901
EMA = .005


def checkpoint(model, path):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    require(all(torch.isfinite(x).all() for x in model.parameters()), "Invalid "+path.name)
    return model.eval().requires_grad_(False)


def vector(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach().numpy()


def ema_trace(online, target, initial_vector, final_vector, final_target, steps=STEPS):
    """Each target must track the online weights *after* the corresponding step."""
    for name, rows, last in (("online", online, final_vector), ("target", target, final_target)):
        array(rows, (steps+1, len(initial_vector)), np.float32, name)
        exact(rows[0], initial_vector, "initial "+name)
        exact(rows[-1], last, "terminal "+name)
        require(np.any(rows[-1] != rows[0]), "Unchanged "+name)
    peak = 0.
    for i in range(0, steps, 64):
        j = min(i+64, steps)
        past = target[i:j].astype(np.float64)
        expected = (1-EMA)*past+EMA*online[i+1:j+1].astype(np.float64)
        error = np.abs(target[i+1:j+1]-expected)
        require((error <= np.abs(expected)*1.3e-7+1e-10).all(), "Incorrect EMA step")
        peak = max(peak, float(error.max()))
    return peak


def encodings(codec, states):
    unlit = maze.render(states, np.full(len(states), -1), np.zeros((len(states), 8, 8), np.uint8))
    clips = torch.from_numpy(np.repeat(unlit[:, None], 4, axis=1))
    return torch.cat([codec.codes(x)[:, 0] for x in clips.split(32)]).numpy()


def moments(before, after):
    """Use within-feature variation across states, excluding any fixed offset."""
    old = before.astype(np.float64)
    new = after.astype(np.float64)
    return dict(spread=float(np.sqrt(new.var(axis=0).mean())),
                prior_spread=float(np.sqrt(old.var(axis=0).mean())),
                drift=float(np.sqrt(np.mean((new-old)**2))))


def first_loss(codec, data, scale):
    """At initialization the residual output is zero at every depth."""
    require(0 < scale < 4, "Unexpected scale")
    rng = np.random.default_rng(SEED)
    start = rng.integers(len(data["states"]), size=(STEPS, BATCH), dtype=np.int64)[0]
    directions = rng.integers(4, size=(4, BATCH), dtype=np.int64)
    ids = [start]
    for command in directions:
        ids.append(data["next"][ids[-1], command])
    z = encodings(codec, data["states"][np.concatenate(ids)])
    blocks = z.reshape(len(ids), BATCH, -1)
    return float(((blocks[1:]-blocks[0])**2).mean()/scale)


def training(out, codec, train, scale):
    start = vector(codec.eye.out)
    expected = first_loss(codec, train, scale)
    destination = vector(checkpoint(torch.nn.Conv2d(256, 64, 1), out/"target.pt"))
    checkpoint(codec.eye.out, out/"projection.pt")
    final = vector(codec.eye.out)
    with np.load(out/"training.npz", allow_pickle=False) as z:
        for k in ("terms", "value_terms"):
            series = array(z[k], (STEPS,), np.float32, k)
            require(np.isfinite(series).all() and (series >= 0).all(), "Nonfinite "+k)
            if k == "terms":
                np.testing.assert_allclose(series[0], expected, rtol=.003, atol=1e-6)
        high = ema_trace(z["online"], z["ema"], start, final, destination)
    print("CPU initial four-step loss", expected, "checked", STEPS, "EMA updates, max error", high, flush=True)


def scripts(out, model, codec, data, report, dreams):
    starts = data["starts"]
    ids = np.flatnonzero((data["states"] == starts[data["maze"]]).all(1))
    exact(data["states"][ids], starts, "script initial states")
    codes = torch.from_numpy(data["codes"][ids])
    files = manifest(dreams, dynamics.DREAMS)
    for name in dynamics.MODES:
        old = verified(dreams, files, "eval/Teacher/12000/"+name+".npz")
        with np.load(old, allow_pickle=False) as z:
            commands = z["actions"]
            teacher = read(z["results"])
        with np.load(out/(name+".npz"), allow_pickle=False) as z:
            exact(z["actions"], commands, "common "+name+" directions")
            pixels = array(z["pixels"], (len(starts), 32, 64, 64), np.uint8, name)
        dynamics.trace(model, codec, codes, commands, pixels, name)
        counts = dynamics.script_counts(starts, commands, read(pixels), teacher)
        dynamics.compare(counts, report["scripts"][name], name)


def planning(folder, data, model, head, codec):
    with np.load(folder/"state.npz", allow_pickle=False) as z:
        for name in ("states", "starts", "truth", "next", "maze", "codes"):
            exact(z[name], data[name], "planning "+name)
    result = json.loads((folder/"summary.json").read_text())
    codes = torch.from_numpy(data["codes"])
    marks = []
    for name, depth in (("one", 1), ("four", 4)):
        with np.load(folder/(name+".npz"), allow_pickle=False) as z:
            rows = dict(z)
        array(rows["plan"], (len(codes), depth), np.int8, "plan")
        score, flags = planner.recount(data, rows)
        value.compare(result[name], score, name)
        marks.append(flags)
        planner.sample(model, head, codec, codes, rows)
    require(planner.paired(*marks) == result["paired"], "Different paired decisions")
    return result


@torch.inference_mode()
def verify(out, vision, reference, dreams):
    cfg = json.loads((out/"config.json").read_text())
    expected = dict(vision=VISION, reference=REFERENCE, dreams=dynamics.DREAMS,
                    steps=STEPS, batch=BATCH, count=1024, seed=SEED, value_seed=HEAD_SEED,
                    ema=EMA, encoder_lr=1e-5)
    value.compare(cfg, expected, "config")
    report = json.loads((out/"summary.json").read_text())
    layouts, starts = value.split(reference, dreams)
    with np.load(out/"train.npz", allow_pickle=False) as z:
        train = dict(z)
    dynamics.check_states(train, layouts)
    with np.load(out/"open.npz", allow_pickle=False) as z:
        data = dict(z)
    ids, states = dynamics.check_states(data, starts)
    codes = array(data["codes"], (len(states), 64, 4, 4), np.float32, "online codes")
    with np.load(out/"initial.npz", allow_pickle=False) as z:
        old = array(z["codes"], codes.shape, np.float32, "original codes")
    require(np.isfinite(codes).all() and np.isfinite(old).all(), "Invalid codes")
    value.compare(report, moments(old, codes))
    value.check_codes(vision, states, old)
    codec, _ = initial(vision, "cpu")
    training(out, codec, train, cfg["scale"])
    z = torch.from_numpy(codes)
    ceiling = dynamics.check_codec(codec, states, z)
    require(report["ceiling"] == ceiling, "Different fourth-frame reconstruction count")
    print("Verified split, codes, spread, drift and", ceiling, "exact static reconstructions", flush=True)
    model = checkpoint(Dynamics(), out/"model.pt")
    head = checkpoint(Value(), out/"value.pt")
    pixels = array(data.pop("pixels"), (len(states), 4, 64, 64), np.uint8, "single movements")
    dynamics.sample_steps(model, codec, z, pixels)
    dynamics.compare(dynamics.one_step(states, read(pixels)), report["one"], "single movements")
    del pixels
    scripts(out, model, codec, data, report, dreams)
    with np.load(out/"value.npz", allow_pickle=False) as saved:
        costs = saved["values"]
    value.replay(head, codes, costs)
    result = value.evaluate(starts, ids, states, train["truth"], codes, costs)
    value.compare(report["value"], result, "held value")
    planning(out/"plan", data, model, head, codec)
    print("Verified action forecasts, route costs, sampled searches, all plans and scores", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "reference", "dreams"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
