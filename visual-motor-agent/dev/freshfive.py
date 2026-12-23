"""Task 00395. A matched comparison on a previously unused recording."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from folio_eval import archive
import livecool
import livefive
from livefive import FULL, SAVES, STRIDE, load_weights
from livecool import Cooldown
from priming_audit import require

SEED = 395
FRAMES = "3b2d0c428f12e0892e2431cdba55709184f2791c3219bd26e5773b6382506c89"
STREAM = "e01258d0910be618188329431f80c963db9138997db8a8a5ed89224ee6e5f8b8"
ARMS = ("Quarter", "Cool")
MEDIA_RULE = "Both need over 25% improvement to switch. Cool skips seven updates after a loss above 0.10."


def movie(prior):
    import unbroken_inputs as source
    torch.set_num_threads(1)
    frames, record = source.movie(SEED)
    # Include both earlier sets of starting grids in the generator's exclusions.
    others = [np.random.default_rng([s, i, 0]).permutation(16).astype(np.uint8)
              for s in (321, 324) for i in range(16)]
    source.tempo_inputs.validate(np.concatenate([record["boards"], np.stack(others)]))
    require(hashlib.sha256(frames).hexdigest() == FRAMES, "Changed movie")
    prior.mkdir(parents=True, exist_ok=True)
    archive(prior/"frames.npy", frames, False)
    source.save(prior/"stream.npz", record)
    require(hashlib.sha256((prior/"stream.npz").read_bytes()).hexdigest() == STREAM, "Changed labels")


def Router(arm):
    require(arm in ARMS, "Unknown policy")
    return livefive.Router("Quarter")


def audit(out, vision, discs, prior, workers, replay):
    import livefive_check as check
    check.MOVIES[395] = (FRAMES, STREAM)
    def decisions(arm, costs, stride, length):
        selected, writers = check.decisions("Quarter", costs, stride, length)
        if arm == "Cool":
            with np.load(out/arm/"training.npz") as f:
                writers[livecool.mask(f["losses"])] = 5
        return selected, writers
    result = check.audit(out, vision, discs, prior, workers, replay, 380, seed=395,
                         arms=("Quarter", "Cool"), policy=decisions)
    j = result["common_windows"]
    with np.load(out/"Cool"/"training.npz") as f:
        require(j == np.flatnonzero(f["writes"] == 5)[0], "First alteration differs from first pause")
    before = len(range(24, j+32, 16))
    clips = [np.load(out/arm/"live.npy", mmap_mode="r")[:before] for arm in ARMS]
    np.testing.assert_array_equal(*clips, strict=True)
    archive(out/"prefix.json", dict(matched_updates=j, first_skip=j+32, matched_clips=before), False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("movie", "train", "eval", "check", "media"))
    for key in ("out", "vision", "discs", "prior"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    spec = sys.modules[__name__]
    if args.stage == "movie":
        movie(args.prior)
    elif args.stage == "train":
        if args.arm is None:
            parser.error("Training requires --arm")
        torch.use_deterministic_algorithms(True)
        fit = livecool.fit if args.arm == "Cool" else livefive.fit
        with torch.cuda.stream(torch.cuda.Stream()):
            fit(args.out, args.arm, args.vision, args.discs, args.prior, spec)
    elif args.stage == "eval":
        import five_eval
        five_eval.evaluate(args.out, args.vision, args.workers, ARMS, SAVES, load_weights)
    elif args.stage == "check":
        audit(args.out, args.vision, args.discs, args.prior, args.workers, args.replay)
    else:
        import livefive_media
        livefive_media.render(args.out, args.prior, spec=spec, number=380)


if __name__ == "__main__":
    main()
