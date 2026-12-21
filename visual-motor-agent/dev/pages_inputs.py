"""Task 00235. Cache only the first 90,000 pixels-only frames per world and training seed."""
import argparse
import hashlib
from pathlib import Path

import numpy as np


HASHES = {
    "court_s1": "88a6084c60c0aa788ff74827b75f4c74e7ccd27e5310f762450fe315e25cb098",
    "court_s2": "0ef3a0ed813d1b67d27d4997715fe8da31118b60549a0bc2d5ab47207af41930",
    "discs_s1": "11f41b038d3b4b4622e20f4381864c175ed824e35132c53454ed914277b9407e",
    "discs_s2": "9b7dacc5868cab650d6750cdf63659211698c3edfa90e06fc348077d13cec2f5",
}


def check(cache, seed):
    for domain in ("court", "discs"):
        name = f"{domain}_s{seed}"
        a = np.load(cache / f"{name}.npy", mmap_mode="r")
        if (a.shape != (90000, 64, 64) or a.dtype != np.uint8
                or hashlib.sha256(a).hexdigest() != HASHES[name]):
            raise ValueError(f"Unexpected training frames in {name}")


def prepare(tapes, cache):
    cache.mkdir(exist_ok=True, parents=True)
    for seed in (1, 2):
        for domain in ("court", "discs"):
            name = f"{domain}_s{seed}"
            frames = np.load(tapes / "tapes" / name / "frames.npy", mmap_mode="r")
            prefix = frames[:90000].copy()
            if prefix.shape != (90000, 64, 64) or prefix.dtype != np.uint8:
                raise ValueError("Wrong archived input")
            tmp = cache / f"{name}.tmp.npy"
            np.save(tmp, prefix, allow_pickle=False)
            tmp.replace(cache / f"{name}.npy")
            print(name, hashlib.sha256(prefix).hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    prepare(**vars(parser.parse_args()))
