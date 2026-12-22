"""Measure order separation and binary linear readout on the final starting states."""
import argparse
from pathlib import Path

import torch

from folio_eval import archive
from loop_model import Loop
from loop_scores import targets
import reserve_probe
from reset_model import states
from reset_probe import fit, report
from start_model import ARMS


@torch.inference_mode()
def probe(out, cache, source, previous):
    def load(path):
        return torch.load(path, weights_only=True, map_location="cpu", mmap=True)

    net = Loop("Budget", "cpu")
    net.load_state_dict(load(source/"Run/Budget.pt")["model"])
    key = load(out/"Run/key.pt")
    original = load(previous/"Run/donor.pt")
    starts = {"Familiar": original}
    for arm in ARMS:
        starts[arm] = load(out/"Run"/arm/"Reserve_24000.pt")["start"]
    train = load(cache/"train_N.pt")
    # Fit on training data for each distinct state before opening test data.
    coefs = {}
    for arm, start in starts.items():
        same = next((k for k in coefs if torch.equal(start, starts[k])), None)
        coefs[arm] = coefs[same] if same else fit(net, train, key, start)
        if not coefs[arm].isfinite().all():
            raise ArithmeticError("Invalid classifier weights")
    del train
    known = load(cache/"test_R.pt")
    r = reserve_probe.states(net, known["z"], known["length"])
    test = load(cache/"test_N.pt")
    truth = torch.from_numpy(targets()["N"])
    result = {}
    for arm, start in starts.items():
        n = states(net, test["z"], test["length"], key, start)
        row = report(coefs[arm], n, r, truth)
        row.update(norm=float(start.double().norm()),
                   distance_to_familiar=float((start.double()-original).norm()))
        result[arm] = row
        print(arm, "cue/final", row["cue"]["hits"], row["final"]["hits"],
              "final N separation", row["final"]["N"]["mean_l2"], flush=True)
    archive(out/"probe.json", result, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("out", "cache", "source", "previous"):
        p.add_argument("--"+arg, type=Path, required=True)
    probe(**vars(p.parse_args()))
