"""Task 465. Reconstruct both four-frame alignments before training a predictor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import eight
from mazecursor_eval import decode
from paired import probes, branches


@torch.inference_mode()
def reconstruct(codec, film):
    groups = torch.from_numpy(film.reshape(-1, 4, 64, 64))
    output = []
    for batch in groups.split(128):
        x = codec.paint(codec.codes(batch.cuda()))
        output.append((x*255).round().clamp_(0, 255).byte().cpu().numpy())
    return np.concatenate(output).reshape(film.shape)


def compare(pixels, commands, states):
    move = eight.actions(pixels) == commands
    board = (decode(pixels) == states).all(-1)
    ok = move & board
    stats = dict(command=int(move.sum()), board=int(board.sum()), clip=int(ok.all(-1).sum()))
    if ok.ndim == 3:
        first = ok[:, :, :2].all(-1)
        stats.update(first=int(first.sum()), all_five=int(first.all(-1).sum()),
                     by_command=first.sum(0).tolist(),
                     command_frame=int(ok[:, :, 0].sum()), result_frame=int(ok[:, :, 1].sum()))
        moved = states[:, :, 0, 0] != states[:, :, 1, 0]
        miss = np.broadcast_to(np.arange(5) == 4, moved.shape)
        for key, group in [('moved', moved), ('blocked', ~moved & ~miss), ('miss', miss)]:
            stats[key] = [int(first[group].sum()), int(group.sum())]
        stats['repeat'] = int(ok[:, :, 2:4].all(-1).sum())
    return stats


def run(out, vision):
    data = probes()
    film, states, commands = branches(data)
    raw, tail = film[:, :, :8].copy(), film[:, :, 8].copy()
    hist = data["history"]
    np.testing.assert_array_equal(decode(raw), states)
    np.testing.assert_array_equal(eight.actions(raw), commands)
    codec, _ = eight.initial(vision, 'cuda')
    history_read = reconstruct(codec, hist)
    aligned = reconstruct(codec, raw)
    prior = np.repeat(hist[:, None, -3:], 5, axis=1)
    shifted = reconstruct(codec, np.concatenate((prior, film), axis=2))[:, :, 3:11].copy()
    summary = dict(history=compare(history_read, eight.actions(hist), decode(hist)))
    for name, pixels in [('aligned', aligned), ('shifted', shifted)]:
        summary[name] = compare(pixels, commands, states)
    summary['pass'] = all(summary[k]['first'] >= .99*len(hist)*5 for k in ('aligned', 'shifted'))
    summary['vision'] = eight.VISION
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/'vision.npz', raw=raw, tail=tail, aligned=aligned, shifted=shifted,
                        history=hist, history_read=history_read, starts=data["starts"])
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
    print("Reached predeclared 99% threshold", summary["pass"])


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'vision'):
        args.add_argument('--'+name, type=Path, required=True)
    torch.use_deterministic_algorithms(True)
    run(**vars(args.parse_args()))
