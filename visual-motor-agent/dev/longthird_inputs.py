"""Task 00417. Preserve vm-00401 in full, then generate 470 additional visits."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import cadence_tape
import cross_data as X
from tencontest_inputs import TICKS, VISIT, VISITS, letters, motion
from thirdworld_inputs import ORDER

MANIFEST = "537ad0da019aa9d342fc6f661798a5f7981541249e9867d50c6f8457a46689e7"
PREFIX = "a8939b0e7db07e2092cc02aa1f157114e450a85ae4ffe5b7eeb4839197862a27"
PREFIX_TICKS = 60000
SUFFIX_SEED = 417


def verify_previous(previous):
    raw = (previous/"SHA256RESULT").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("Expected vm-00401")
    return {name: digest for digest, name in
            (line.split("  ", 1) for line in raw.decode().splitlines())}


def build(out, previous):
    import cross_discs
    import fourth_eval

    files = verify_previous(previous)
    for name in ("stream/frames.npy", "stream/inputs.json"):
        with (previous/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != files[name]:
                raise ValueError(name)
    old = json.loads((previous/"stream/inputs.json").read_text())
    prefix = np.load(previous/"stream/frames.npy", mmap_mode="r", allow_pickle=False)
    if (old["order"] != list(ORDER) or old["sha256"] != PREFIX
            or prefix.shape != (PREFIX_TICKS, 64, 64) or prefix.dtype != np.uint8
            or hashlib.sha256(prefix).hexdigest() != PREFIX):
        raise ValueError("Different vm-00401 movies")

    out.mkdir(parents=True, exist_ok=True)
    if (out/"frames.npy").exists() or (out/"inputs.json").exists():
        raise FileExistsError("Choose a fresh tape folder")
    frames = np.lib.format.open_memmap(out/"frames.npy", mode="w+", dtype=np.uint8,
                                       shape=(TICKS, 64, 64))
    frames[:PREFIX_TICKS] = prefix
    tail = frames[PREFIX_TICKS:].reshape(-1, VISIT, 64, 64)
    env = cadence_tape.environments()
    suffix = dict(visits=len(tail), first_tick=PREFIX_TICKS+1)
    print("Generating Discs", flush=True)
    suffix["Discs"] = motion(tail[::3], env["discs"], cross_discs.cases()[0],
                             cross_discs.OPEN, SUFFIX_SEED)
    print("Generating Breakout", flush=True)
    suffix["Breakout"] = motion(tail[2::3], env["court"], fourth_eval.visible(),
                                fourth_eval.FRAMES, SUFFIX_SEED)
    print("Generating A", flush=True)
    prior = [i for w, i in X.schedule("Discs", False)[:1944] if w == "A"]
    suffix["A"] = letters(tail[1::3], 20040, prior + list(range(20000, 20040)))
    frames.flush()
    meta = dict(ticks=TICKS, visits=VISITS, visit_ticks=VISIT, order=ORDER,
                previous_manifest=MANIFEST, prefix=old, suffix=suffix,
                sha256=hashlib.sha256(frames).hexdigest())
    (out/"inputs.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(meta["sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    build(**vars(parser.parse_args()))
