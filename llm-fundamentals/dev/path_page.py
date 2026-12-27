"""Offline view of the actual byte-level prior, with no corpus text embedded."""
import base64
import json
import numpy as np
from pathlib import Path

from two_paths import streams, filter_prior, window_choice, fresh_texts


def render(out):
    results = json.loads((out/'summary.json').read_text())['families']
    for key, (_, labels) in streams(fresh_texts()):
        for name, family in results.items():
            cost = np.load(out/f'{name}-{key}.npy')
            row = family['rows'][key]
            row['starts'] = np.flatnonzero(np.r_[True, np.diff(labels) != 0]).tolist()
            row['trace'] = base64.b64encode(np.rint(255*filter_prior(cost)).astype('u1')).decode()
            row['recent'] = base64.b64encode(np.packbits(window_choice(cost).astype('u1'))).decode()
    source = Path(__file__).with_name('path_page.html.in').read_text()
    (out/'comparison.html').write_text(source.replace('__DATA__', json.dumps(results,separators=(',',':'))))
