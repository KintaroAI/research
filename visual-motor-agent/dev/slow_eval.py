"""Task 00228. Reproduce vm-00212 from the new live saves and read the passive copy."""
import argparse
from pathlib import Path

import torch

import latest_eval as E
import slow_model as M


def load(folder, seed, tick, digest, device):
    record = torch.load(folder / f"{tick}.pt", map_location="cpu", weights_only=True)
    state = record.pop("state")
    expected = dict(arm="Slow", seed=seed, tick=tick, half=M.HALF, base_sha256=digest,
                    updates=tick//M.L.W.EPISODE*M.L.VALID)
    if tick not in M.L.STEPS or record != expected:
        raise ValueError("Wrong average or underlying predictor")
    bank = M.L.M.build(seed)
    bank.load_state_dict(state)
    return bank.to(device).eval()


def evaluate(out, previous, latest, seed, verify=False):
    M.same_live(out, latest, seed)

    def new_live(folder, seed, tick, digest, device):
        # Read the newly trained weights, checking their predictions against the archive.
        return E.load(out / folder.name, seed, tick, digest, device)

    E.evaluate(latest, previous, seed, verify=True, loader=new_live)
    E.evaluate(out, previous, seed, verify=verify, arm="Slow", loader=load)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "previous", "latest"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=M.L.W.TRAIN_SEEDS)
    parser.add_argument("--verify", action="store_true")
    torch.use_deterministic_algorithms(True)
    evaluate(**vars(parser.parse_args()))
