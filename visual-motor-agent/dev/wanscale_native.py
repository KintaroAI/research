"""Task 471. Compare templates directly on decoded native pixels as a check on rounding."""
import argparse
from pathlib import Path

import numpy as np

from boardvision_scores import templates
from folio_eval import archive
from priming_audit import require
from square_world import X


def read(frames, actions, scale):
    """Match replicated templates without reducing the resolution or rounding averages."""
    require(frames.shape == (*actions.shape, 64*scale, 64*scale) and scale in (1, 2, 3, 4)
            and frames.dtype == np.uint8, 'Unexpected native images')
    stamps = templates().reshape(5, 7, 7).repeat(scale, axis=1).repeat(scale, axis=2)
    output = []
    # Match the same 36 tile interiors, including every pixel in each enlarged stroke.
    for i in range(0, len(frames), 6):
        board = frames[i:i+6, :, 16*scale:, 8*scale:56*scale]
        tiles = board.reshape(len(board), -1, 6, 8*scale, 6, 8*scale).swapaxes(3, 4)
        interior = tiles[..., scale:, scale:]
        distance = []
        for stamp in stamps:
            delta = interior-stamp
            distance.append((delta*delta).sum((-2, -1), dtype=np.int32))
        costs = np.stack(distance, -1)
        best = costs.argmin(-1).astype(np.uint8)
        best[(costs == costs.min(-1, keepdims=True)).sum(-1) > 1] = 5
        output.append(best.reshape(len(board), -1, 36))
    lights = np.stack([frames[..., 4*scale:12*scale, x*scale:(x+8)*scale].sum((-2, -1))
                       for x in X], axis=-1)
    brightest = lights.max(-1)
    clear = (lights == brightest[..., None]).sum(-1) == 1
    command = clear & (lights.argmax(-1) == actions) & (brightest >= 7320*scale*scale)
    return np.concatenate(output), command


def run(out, parent, previous=None):
    with np.load(parent/'Warm.npz', allow_pickle=False) as data:
        actions, base = data['actions'][:, -8:], data['Wan'][:, -8:]
    report = {}
    with np.load(out/'scores.npz', allow_pickle=False) as z:
        truth = z['truth'][:, -8:]
        for width in ((64, 128, 192, 256) if previous is not None else (64, 128, 256)):
            directory = previous if previous is not None and width in (128, 256) else out
            key = str(width)
            frames = base if width == 64 else np.load(
                directory/f'native_{width}.npy', mmap_mode='r', allow_pickle=False)[:, -8:]
            labels, command = read(frames, actions, width//64)
            board = (labels == truth).all(-1)
            cursor = (np.isin(labels, [1, 3]) == np.isin(truth, [1, 3])).all(-1) & (labels != 5).all(-1)
            complete = (board & command).all(1)
            pooled = z[key+'_labels'][:, -8:]
            changes = dict(tiles=int((labels != pooled).sum()),
                           commands=int((command != z[key+'_command'][:, -8:]).sum()),
                           cursor=int((cursor != z[key+'_cursor'][:, -8:]).sum()),
                           board=int((board != z[key+'_board'][:, -8:]).sum()),
                           clips=int((complete != z[key+'_joint'][:, -8:].all(1)).sum()))
            if width == 64:
                require(not any(changes.values()), 'Native baseline mismatch')
            report[key] = dict(cursor=int(cursor.sum()), board=int(board.sum()), command=int(command.sum()),
                               clips=int(complete.sum()), disagreements=changes)
            print(key, report[key])
    archive(out/'native.json', report, False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'parent'):
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument("--previous", type=Path)
    run(**vars(p.parse_args()))
