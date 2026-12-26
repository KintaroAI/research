"""Describe the cursor signal remaining at known positions after vm450 reconstruction."""
import argparse
import json
from pathlib import Path

import numpy as np

from boardvision_scores import tiles, templates
from mazecursor_eval import decode
from priming_audit import require


def levels(images, cursor):
    """Use ground truth only to locate the nine pixels. This is not a position predictor."""
    patches = tiles(images.reshape(-1, 4, 64, 64)).reshape(-1, 36, 49)
    cross = templates()[1] == 168
    values = patches[np.arange(len(patches)), cursor.ravel()][:, cross]
    return values.mean(axis=-1).reshape(cursor.shape)


def measure(out):
    with np.load(out/'vision.npz', allow_pickle=False) as sample:
        original = sample['raw']
        cursor = decode(original)[..., 0]
        require((cursor >= 0).all() and (levels(original, cursor) == 168).all(), "Unknown cursor")
        report = {}
        for key in ('aligned', 'shifted'):
            pixels = sample[key]
            intensity = levels(pixels, cursor)
            missing = intensity[decode(pixels)[..., 0] == -1]
            stats = dict(median_by_frame=np.median(intensity, axis=(0, 1)).tolist(),
                         count=len(missing), median_missing=float(np.median(missing)) if len(missing) else None)
            report[key] = stats
    print(report)
    (out/'contrast.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    measure(**vars(parser.parse_args()))
