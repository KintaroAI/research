"""Check the complete action vocabulary and board geometry before online learning."""
import argparse
from pathlib import Path

import numpy as np
import torch

import cursor_world as world
from folio_eval import archive
from priming_audit import require
import shared_vision


def locate(frames):
    """Least squared error to the board library, using the two disjoint shape masks."""
    y, x = np.mgrid[-3:4, -3:4]
    masks = (((x == 0) & (abs(y) <= 2)) | ((y == 0) & (abs(x) <= 2)),
             (x*x+y*y >= 6) & (x*x+y*y <= 12))
    tiles = np.stack([frames[:, 17+8*(i//6):24+8*(i//6), 9+8*(i%6):16+8*(i%6)]
                      for i in range(36)], axis=1)
    found = []
    for mask in masks:
        scores = tiles[:, :, mask].sum(2)
        unique = (scores == scores.max(1)[:, None]).sum(1) == 1
        found.append(np.where(unique, scores.argmax(1), -1))
    return np.stack(found, axis=1)


@torch.inference_mode()
def run(out, vision):
    codec = shared_vision.load("cuda", folder=vision)
    pairs = np.indices((36, 36)).reshape(2, -1).T
    boards = world.boards().reshape(-1, 64, 64)
    require(np.array_equal(locate(boards), pairs), "Board reader failed")
    scores = {}
    samples = []
    ok = True
    for cmd in world.COMMANDS + "?":
        before = boards.copy()
        if cmd != "?":
            before[:, :16, :16] = world.TILES[cmd]
        votes, reconstructed = [], []
        for start in range(0, len(boards), 64):
            # Command recognition depends on the first four frames, a complete clip.
            old = before[start:start+64, None].repeat(4, 1)
            after = boards[start:start+64, None].repeat(4, 1)
            target = np.concatenate((old, after), axis=1)
            require(np.all(world.decode(target) == cmd), "Exact command failed")
            z = codec.codes(torch.from_numpy(target).cuda())
            result = codec.paint(z).mul(255).round().clamp(0, 255).byte().cpu().numpy()
            votes.extend(world.decode(result))
            reconstructed.append(result[0, :4, :16, :16])
            if cmd == "?":
                if not start:
                    located = []
                located.append(locate(result[:, :4].astype(np.float32).mean(1)))
        hits = votes.count(cmd)
        scores[cmd] = dict(total=len(votes), correct=hits,
                           counts={c: votes.count(c) for c in world.COMMANDS + "?"})
        ok &= hits/len(votes) >= (.99 if cmd == "?" else .95)
        samples.append(np.stack(reconstructed))
    correct = np.concatenate(located) == pairs
    result = dict(passed=bool(ok), commands=scores, clip=codec.clip, sha256=shared_vision.SHA256,
                  board=dict(total=len(pairs), cursor=int(correct[:, 0].sum()),
                             target=int(correct[:, 1].sum()), both=int(correct.all(1).sum())))
    archive(out/"vision.json", result, False)
    archive(out/"tiles.npy", np.stack(samples), False)
    print(result)
    require(ok, "Vision failed a planned threshold")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("out", "vision"):
        parser.add_argument("--"+flag, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(parser.parse_args()))
