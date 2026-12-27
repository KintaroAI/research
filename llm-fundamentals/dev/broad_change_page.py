"""Build the F00069 viewer from recorded observations. No corpus required."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def pack(folder, saved):
    with np.load(folder/'scores.npz', allow_pickle=False) as recorded:
        for name, stage in saved['stages'].items():
            for key, metrics in stage['cases'].items():
                tag = name+'-'+key
                scores = recorded[tag+'-scores']
                details = recorded[tag+'-contexts']
                assert scores.shape == (metrics['rows'], 2)
                assert details.shape == (metrics['rows'], 27)
                by_size = np.sort(details)
                np.testing.assert_array_equal(scores[:, 0], by_size.sum(1))
                np.testing.assert_array_equal(scores[:, 1], by_size[:, :-4].sum(1))
                raw = np.ascontiguousarray(np.hstack([scores, details]), dtype='<f8')
                metrics['trace'] = b64encode(raw.tobytes()).decode('ascii')


def render(folder):
    saved = json.loads((folder/'summary.json').read_text())
    pack(folder, saved)
    raw = json.dumps(saved['stages'], allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('broad_change.html.in').read_text()
    assert '</' not in raw and template.count('/*DATA*/') == 1
    (folder/'comparison.html').write_text(template.replace('/*DATA*/', raw))
