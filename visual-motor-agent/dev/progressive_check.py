"""Reconstruct the scheduled windows independently from the stored replay starts."""
import argparse
from pathlib import Path

import numpy as np
import torch


def windows(arm, ticks, span=60000):
    if arm == "Always":
        return np.full(ticks, 40)
    # Cumulative count from summing each tick's intended rate in exact integer units.
    rates = np.clip(np.arange(1, ticks + 1) - span, 0, span)
    return 32 + 8 * np.diff(rates.cumsum() // span, prepend=0)


def verify(run, seed, arm, tick):
    bundle = torch.load(run / f"state_{tick:08d}.pt", weights_only=True, map_location="cpu")
    model = torch.load(run / f"ckpt_{tick:08d}.pt", weights_only=True, map_location="cpu")
    assert bundle["identity"]["seed"] == seed and bundle["tick"] == tick
    assert bundle["identity"]["model"] == model["cfg"]
    torch.testing.assert_close(bundle["weights"], model["state"], rtol=0, atol=0)
    assert bundle["frames"].shape == (tick, 64, 64) and bundle["world"]["t"] == tick - 1
    assert bundle["gpu_rng"] is not None
    w = windows(arm, tick)
    rng = np.random.default_rng([seed, 0x147])
    newest = np.arange(1, tick + 1) - w
    expected = np.full((tick, 8), -1, dtype=np.int64)
    trained = newest >= 0
    starts = newest[trained, None]
    expected[trained, :1] = starts
    expected[trained, 1:] = rng.integers(starts + 1, size=(len(starts), 7))
    np.testing.assert_array_equal(expected, bundle["draws"].numpy())
    assert rng.bit_generator.state == bundle["rng"]
    assert len(bundle["optimizers"]) == 2
    for opt in bundle["optimizers"]:
        assert opt["state"] and all(v["step"].item() == trained.sum() for v in opt["state"].values())
    print(run.name, tick, "verified replay and both optimizer step counts",
          (w[trained] == 40).sum(), "updates with feedback")
    return bundle["frames"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    out = p.parse_args().out
    for seed in (1, 2):
        for tick in (60000, 120000):
            a, b = [verify(out / f"{arm}_s{seed}", seed, arm, tick) for arm in ("Ramp", "Always")]
            torch.testing.assert_close(a, b, rtol=0, atol=0)
