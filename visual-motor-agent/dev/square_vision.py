"""Task 00426. Frozen vision gate and unlit-square bias diagnostic."""
import argparse
from pathlib import Path

import numpy as np
import torch

from cursor_vision import locate
from folio_eval import archive
from priming_audit import require
import shared_vision
import square_world as S


@torch.inference_mode()
def run(out, vision):
    codec = shared_vision.load("cuda", folder=vision)
    pairs = np.indices((36, 36)).reshape(2, -1).T
    boards = S.boards().reshape(-1, 64, 64)
    require(np.array_equal(locate(boards), pairs), "Board reader failed")
    vocab = S.COMMANDS + S.EMPTY
    masks = S.lights(len(pairs)*5, 42603)
    commands, located, tiles = {}, [], []
    for i, cmd in enumerate(vocab):
        votes, squares = [], []
        for start in range(0, len(boards), 64):
            stop = min(start+64, len(boards))
            frames = boards[start:stop, None].repeat(8, 1)
            if cmd != S.EMPTY:
                x = S.X[i]
                off = i*len(pairs)
                frames[:, :4, S.Y:S.Y+8, x:x+8] = masks[off+start:off+stop]
            require(np.all(S.read(S.extract(frames)) == cmd), "Incorrect exact vote")
            result = codec.paint(codec.codes(torch.from_numpy(frames).cuda()))
            result = result.mul(255).round().clamp(0, 255).byte().cpu().numpy()
            px = S.extract(result)
            votes.extend(S.read(px))
            squares.append(px)
            if cmd == S.EMPTY:
                located.append(locate(result[:, :4].astype(np.float32).mean(1)))
        tiles.append(np.concatenate(squares))
        commands[cmd] = dict(total=len(votes), correct=votes.count(cmd),
                             counts={c: votes.count(c) for c in vocab})
    ok = all(commands[c]["correct"] >= 0.95*len(pairs) for c in S.COMMANDS)
    correct = np.concatenate(located) == pairs
    result = dict(passed=bool(ok), commands=commands, clip=codec.clip,
                  sha256=shared_vision.SHA256, seed=42603,
                  board=dict(total=len(pairs), cursor=int(correct[:, 0].sum()),
                             target=int(correct[:, 1].sum()), both=int(correct.all(1).sum())))
    archive(out/"tiles.npy", np.stack(tiles), False)
    archive(out/"vision.json", result, False)
    print(result)
    require(ok, "Check active-square reconstruction before training")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "vision"):
        parser.add_argument("--"+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(parser.parse_args()))
