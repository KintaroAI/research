"""Offline F00071 clocks. Embed exact scores and recompute streaks from seen scores."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def render(folder):
    saved = json.loads((folder/'summary.json').read_text())
    stages = saved['stages']
    with np.load(folder/'scores.npz', allow_pickle=False) as recorded:
        for tag, stage in stages.items():
            for key, c in stage['cases'].items():
                stem = tag+'-'+key+'-'
                scores = recorded[stem+'scores']
                streaks = recorded[stem+'streaks']
                assert scores.shape == streaks.shape == (c['rows'], 2)
                assert not streaks[:1024].any()
                for i, title in enumerate(('All','Broad')):
                    r = c[title]
                    np.testing.assert_array_equal(streaks[1024:,i]>0, scores[1024:,i]>r['limit'])
                    active = np.flatnonzero(streaks[:,i]==32)
                    assert r['first'] == (int(active[0])+1 if len(active) else None)
                c['trace'] = b64encode(np.ascontiguousarray(scores, dtype='<f8').tobytes()).decode('ascii')
    raw = json.dumps(stages, allow_nan=False, separators=(',', ':'))
    template = Path(__file__).with_name('persistent_change.html.in').read_text()
    assert '</' not in raw and template.count('/*DATA*/') == 1
    (folder/'comparison.html').write_text(template.replace('/*DATA*/', raw))
