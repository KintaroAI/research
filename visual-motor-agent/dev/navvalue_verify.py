"""Task 489. Check open state values, genuine decisions and changes versus grid distance."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cursor_check import array, require
import mazecursor_verify as maze
import navlatent_verify as dynamics
import navprobe_verify as geometry
from pairedvision_verify import reference as open_cases
from pairedbase import initial, VISION
from randommoves import REFERENCE
from ratecontrol_check import exact, manifest, verified


def paired(index, legal, distance, grid, values):
    """Compare fractions by cross multiplication. A changed preference need not change credit."""
    optimal = legal & (distance[index] == distance[:, None]-1)
    selected = optimal.any(1) & (legal & ~optimal).any(1)
    numerators, denominators = [], []
    for cost in (grid, values):
        local = np.where(legal, cost[index], np.inf)
        best = legal & (local == local.min(1, keepdims=True))
        numerators.append((best & optimal).sum(1))
        denominators.append(best.sum(1))
    changes = (numerators[1]*denominators[0] - numerators[0]*denominators[1])[selected]
    return dict(better=int((changes > 0).sum()), worse=int((changes < 0).sum()),
                same=int((changes == 0).sum()))


def evaluate(starts, ids, states, train_distance, codes, values):
    """MAE includes goals. Rank correlations exclude them and average equally over mazes."""
    distances = maze.distances(starts)
    truth = distances[ids, states[:, 0]].astype(np.int64)
    c, g = states[:, :2].T
    grid = abs(c//6-g//6)+abs(c%6-g%6)
    result = geometry.measurements(starts, ids, states, truth, codes)
    index, legal = geometry.neighbors(states, ids)
    rates = geometry.choices(index, legal, dict(value=values, manhattan=grid, oracle=truth))
    for group, row in rates.items():
        result["groups"][group]["value"] = row["value"]
    by_layout = []
    for i in range(len(starts)):
        nonterminal = (ids == i) & (c != g)
        by_layout.append(geometry.spearman(values[nonterminal], truth[nonterminal]))
    result["spearman"]["value"] = float(np.mean(by_layout))
    result["paired"] = paired(index, legal, truth, grid, values)
    result["mae"] = {name: float(np.abs(prediction-truth).mean())
                     for name, prediction in dict(value=values, manhattan=grid, mean=train_distance.mean()).items()}
    overall = result["groups"]["choice"]
    detour = result["groups"]["detour"]
    result["useful"] = (overall["value"] > max(overall["manhattan"], overall["l2"]) and
                        detour["value"] > detour["uniform"])
    return result


def compare(observed, expected, name="summary"):
    if isinstance(expected, dict):
        for field, value in expected.items():
            compare(observed[field], value, name+"/"+field)
    elif isinstance(expected, float):
        np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12, err_msg=name)
    else:
        require(observed == expected, "Unexpected "+name)


def expected_moves(logits):
    """Compute the expectation using a double precision probability distribution."""
    require(logits.ndim == 2 and logits.shape[1] == 36 and torch.isfinite(logits).all(),
            "Expected 36 finite distance logits")
    probabilities = torch.softmax(logits.to(torch.float64), dim=1)
    return (probabilities*torch.arange(36)).sum(1).numpy()


def check_codes(vision, states, codes):
    codec, _ = initial(vision, "cpu")
    ids = np.linspace(0, len(states)-1, 192, dtype=int)
    images = maze.render(states[ids], np.full(len(ids), -1), np.zeros((len(ids), 8, 8), np.uint8))
    x = torch.from_numpy(np.repeat(images[:, None], 4, axis=1))
    tensors = torch.cat([codec.codes(batch)[:, 0] for batch in x.split(32)])
    difference = abs(tensors.numpy()-codes[ids])
    require(difference.mean() < .0001 and difference.max() < .001, "Wrong static encoding")
    print(len(ids), "CPU encodings, maximum difference", float(difference.max()), flush=True)


def replay(net, codes, values):
    array(values, (len(codes),), np.float32, "values")
    require(np.isfinite(values).all() and ((values >= 0) & (values <= 35)).all(), "Invalid predicted distance")
    logits = torch.cat([net(batch) for batch in torch.from_numpy(codes).split(128)])
    difference = abs(expected_moves(logits)-values)
    print(len(values), "CPU expectations, mean and maximum difference", float(difference.mean()),
          float(difference.max()), flush=True)
    require(difference.mean() < .001 and difference.max() < .01, "Different expected distances")


def split(reference, dreams):
    path = verified(reference, manifest(reference, REFERENCE), "mazes.npz")
    with np.load(path, allow_pickle=False) as z:
        train = z["starts"][:1024]
    starts, _, _ = open_cases()
    path = verified(dreams, manifest(dreams, dynamics.DREAMS), "eval/probes.npz")
    with np.load(path, allow_pickle=False) as z:
        exact(z["starts"], starts, "vm469 starts")
    dynamics.disjoint(train, starts)
    return train, starts


@torch.inference_mode()
def verify(out, vision, reference, dreams):
    from navvalue import Value

    cfg = json.loads((out/"config.json").read_text())
    compare(cfg, dict(seed=48901, steps=4000, batch=192, count=1024, vision=VISION,
                      reference=REFERENCE, dreams=dynamics.DREAMS), "config")
    with np.load(out/"training.npz", allow_pickle=False) as z:
        terms = array(z["terms"], (4000,), np.float32, "training losses")
    require(np.isfinite(terms).all() and (terms >= 0).all(), "Invalid training losses")
    train, starts = split(reference, dreams)
    with np.load(out/"train.npz", allow_pickle=False) as z:
        dynamics.check_states(z, train)
        train_distance = z["truth"]
    require(((train_distance >= 0) & (train_distance <= 35)).all(), "Invalid training distances")
    with np.load(out/"open.npz", allow_pickle=False) as z:
        ids, states = dynamics.check_states(z, starts)
        codes = array(z["codes"], (len(states), 64, 4, 4), np.float32, "codes")
        values = z["values"]
    require(np.isfinite(codes).all(), "Nonfinite open codes")
    print("Disjoint training and open:", len(train_distance), len(states), "states", flush=True)
    check_codes(vision, states, codes)
    model = Value()
    model.load_state_dict(torch.load(out/"model.pt", map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    require(sum(p.numel() for p in model.parameters()) == cfg["params"], "Value parameter count")
    replay(model, codes, values)
    expected = evaluate(starts, ids, states, train_distance, codes, values)
    compare(json.loads((out/"summary.json").read_text()), expected)
    print("Verified all labels, ranks, baselines, prediction errors, choice rates and paired changes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "vision", "reference", "dreams"):
        parser.add_argument("--"+key, type=Path, required=True)
    verify(**vars(parser.parse_args()))
