"""Task 00283. Probe the frozen Budget state with and without marker replacement."""
import argparse
from pathlib import Path

import torch

from folio_eval import archive
from loop_data import COUNTS, GAPS, ROWS
from loop_model import Loop
from loop_scores import targets
import reserve_probe as P
from reset_model import states


def fit(model, train, key, donor):
    """Use vm-00267's binary ridge objective on the treated N training states."""
    gram = P.RIDGE*torch.eye(33, dtype=torch.float64).repeat(2, 1, 1)
    gram[:, -1, -1] = 0
    rhs = torch.zeros(2, 33, dtype=torch.float64)
    for start in range(0, len(train["z"]), P.BATCH):
        sl = slice(start, start+P.BATCH)
        y = 2.*P.labels(train["pixels"][sl]).flatten().double()-1.
        pair = states(model, train["z"][sl], train["length"][sl], key, donor)
        for i, h in enumerate(pair):
            x = P.design(h)
            gram[i] += x.T @ x
            rhs[i] += x.T @ y
    return torch.linalg.solve(gram, rhs.unsqueeze(-1)).squeeze(-1)


def score(coef, novel, familiar, truth):
    """N and R compare opposite orders. Matched compares markers at fixed order."""
    row = P.score(coef, novel, familiar, truth)
    pred = (P.design(novel) @ coef).reshape_as(truth) >= 0
    hits = pred == (truth == P.M)
    same = int((pred[::2] == pred[1::2]).sum())
    reversed_pairs = int((~hits[::2] & ~hits[1::2]).sum())
    if same + reversed_pairs + row["hits"] != row["n"]:
        raise ValueError("Binary probe pair counts disagree")
    matched = torch.stack((novel, familiar), 1).flatten(0, 1)
    row.update(correct=row["hits"], same=same, reversed=reversed_pairs,
               individual_hits=int(hits.sum()), individual_n=hits.numel(),
               individual_pct=100*int(hits.sum())/hits.numel(),
               matched=P.separation(matched))
    return row


def report(coef, novel, familiar, truth):
    result = dict(ridge=P.RIDGE, training_cells=COUNTS["N"]*16)
    for i, stage in enumerate(P.STAGES):
        def measure(sl):
            return score(coef[i], novel[i][sl], familiar[i][sl], truth[sl])
        row = measure(slice(None))
        row["gaps"] = {str(g): measure(slice(j*ROWS, (j+1)*ROWS)) for j, g in enumerate(GAPS)}
        result[stage] = row
    return result


@torch.inference_mode()
def probe(out, source, cache):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    saved = load(source/"Run/Budget.pt")
    if saved["name"] != "Budget" or saved["rows"] != 42000:
        raise ValueError("Expected the calibrated Budget checkpoint")
    model = Loop("Budget", "cpu").eval()
    model.load_state_dict(saved["model"])
    key, donor = (load(out/"Run"/name) for name in ("key.pt", "donor.pt"))
    if donor.shape != (16, 32) or not torch.isfinite(donor).all():
        raise ValueError("Invalid familiar post-marker state")
    train = load(cache/"train_N.pt")
    if len(train["z"]) != COUNTS["N"]:
        raise ValueError("Incomplete N training stream")
    coef = dict(Base=P.fit(model, train), Reset=fit(model, train, key, donor))
    del train
    if any(not w.isfinite().all() for w in coef.values()):
        raise ValueError("Nonfinite ridge coefficients")

    # Only open held-out examples after fitting both versions. The same R states
    # supply reference distances for Base and Reset. No R label enters either fit.
    def inputs(kind):
        stream = load(cache/f"test_{kind}.pt")
        if not torch.equal(stream["length"], torch.tensor(GAPS).repeat_interleave(ROWS)+3):
            raise ValueError("Unexpected held-out order")
        return stream["z"], stream["length"]

    familiar = P.states(model, *inputs("R"))
    z, length = inputs("N")
    novel = dict(Base=P.states(model, z, length), Reset=states(model, z, length, key, donor))
    truth = torch.from_numpy(targets()["N"])
    result = {}
    for name in ("Base", "Reset"):
        result[name] = report(coef[name], novel[name], familiar, truth)
        for stage in P.STAGES:
            row = result[name][stage]
            print(name, stage, "correct/same/reversed",
                  row["correct"], row["same"], row["reversed"],
                  "individual %", row["individual_pct"], "by gap",
                  [v["hits"] for v in row["gaps"].values()],
                  "mean L2 within N, within R, across markers",
                  *(row[k]["mean_l2"] for k in ("N", "R", "matched")))
    archive(out/"probe.json", result, False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("out", "cache", "source"):
        parser.add_argument("--"+k, type=Path, required=True)
    probe(**vars(parser.parse_args()))
