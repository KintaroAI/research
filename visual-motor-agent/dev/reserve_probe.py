"""Task 00282. Read out cue order from the frozen vm-00266 Budget state on CPU."""
import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from folio_eval import archive
from loop_data import COUNTS, GAPS, ROWS
from loop_model import Loop
from loop_scores import targets
from world.printed_world import ALPHABET, glyphs


STAGES = ("cue", "final")
RIDGE = 1.
BATCH = 256
M, N = (ALPHABET.index(c) for c in "mn")


def states(model, z, length):
    """State after marker and two cues, then after all valid clips."""
    if (length < 3).any() or (length > z.shape[1]).any():
        raise ValueError("Missing cue clips")
    begin = z.shape[1]-length
    cue = z[torch.arange(len(z))[:, None], begin[:, None]+torch.arange(3)]
    early = model.remember(cue, torch.full_like(length, 3), off=False)[0]
    final = model.remember(z, length, off=False)[0]
    return early, final


def labels(pixels):
    """Exact m/n templates in the new training windows' +7 target frames."""
    tiles = pixels[:, 6].reshape(-1, 4, 16, 4, 16).transpose(2, 3).reshape(-1, 16, 256)
    m, n = torch.from_numpy(glyphs(16)[[M, N]]).flatten(1)
    positive = (tiles == m).all(-1)
    if not (positive ^ (tiles == n).all(-1)).all():
        raise ValueError("Expected only m and n in the new target")
    return positive


def normalized(h):
    return 1.5*F.layer_norm(h, (32,))


def design(h):
    x = normalized(h).reshape(-1, 32).double()
    return torch.cat((x, torch.ones_like(x[:, :1])), dim=1)


def fit(model, train):
    """Two fixed ridge regressions, pooled over positions and training delays.

    Minimize summed squared error for m=+1 and n=-1, plus the squared weight
    norm. The last coefficient is an unpenalized intercept.
    """
    gram = RIDGE*torch.eye(33, dtype=torch.float64).repeat(2, 1, 1)
    gram[:, -1, -1] = 0
    rhs = torch.zeros(2, 33, dtype=torch.float64)
    for start in range(0, len(train["z"]), BATCH):
        sl = slice(start, start+BATCH)
        y = 2.*labels(train["pixels"][sl]).flatten().double()-1.
        for i, h in enumerate(states(model, train["z"][sl], train["length"][sl])):
            x = design(h)
            gram[i] += x.T @ x
            rhs[i] += x.T @ y
    return torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)


def separation(h):
    """Mean per-cell L2 across matched reversed orders, before and after normalization."""
    def distance(x):
        return (x[::2].double()-x[1::2]).norm(dim=-1)

    raw, norm = distance(h), distance(normalized(h))
    equal = int((raw == 0).sum())
    return dict(mean_l2=raw.mean().item(), normalized_l2=norm.mean().item(),
                identical=equal, fraction_identical=equal/raw.numel())


def score(coef, novel, familiar, truth):
    if not ((truth == M) | (truth == N)).all() or (truth[::2] == truth[1::2]).any():
        raise ValueError("Invalid matched N targets")
    pred = (design(novel) @ coef).reshape_as(truth) >= 0
    correct = pred == (truth == M)
    hit = correct[::2] & correct[1::2]
    return dict(hits=int(hit.sum()), n=hit.numel(), pct=100*int(hit.sum())/hit.numel(),
                N=separation(novel), R=separation(familiar))


@torch.inference_mode()
def probe(out, source, cache):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    saved = load(source/"Run"/"Budget.pt")
    if saved["name"] != "Budget" or saved["rows"] != 42000:
        raise ValueError("Expected the calibrated Budget checkpoint")
    model = Loop("Budget", "cpu").eval()
    model.load_state_dict(saved["model"])
    train = load(cache/"train_N.pt")
    if len(train["z"]) != COUNTS["N"]:
        raise ValueError("Incomplete novel training stream")
    coef = fit(model, train)
    del train
    if not torch.isfinite(coef).all():
        raise ValueError("Invalid ridge coefficients")
    # Only now open the two evaluation streams. R supplies reference distances.
    held = {}
    for name in ("N", "R"):
        data = load(cache/f"test_{name}.pt")
        if not torch.equal(data["length"], torch.tensor(GAPS).repeat_interleave(ROWS)+3):
            raise ValueError("Unexpected open delay order")
        held[name] = states(model, data["z"], data["length"])
    truth = torch.from_numpy(targets()["N"])
    result = dict(ridge=RIDGE, training_cells=COUNTS["N"]*16)
    for i, stage in enumerate(STAGES):
        def measure(sl):
            return score(coef[i], held["N"][i][sl], held["R"][i][sl], truth[sl])
        row = measure(slice(None))
        row["gaps"] = {str(g): measure(slice(j*ROWS, (j+1)*ROWS)) for j, g in enumerate(GAPS)}
        result[stage] = row
        print(stage, "N paired", row["hits"], "/", row["n"], "by gap",
              [v["hits"] for v in row["gaps"].values()], "N", row["N"], "R", row["R"])
    archive(out/"probe.json", result, False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "source", "cache"):
        parser.add_argument("--"+k, type=Path, required=True)
    probe(**vars(parser.parse_args()))
