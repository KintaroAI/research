"""Build the small offline F00054 comparison from row summaries and endpoint excerpts."""
import json
from pathlib import Path

import numpy as np


def page(out):
    report = json.loads((out/'summary.json').read_text())
    with np.load(out/'rows.npz', allow_pickle=False) as data:
        for key, order in report['orders'].items():
            for tag, case in order['probes'].items():
                prefix = key+'-'+tag
                rows = data[prefix+'-means']
                first_last = data[prefix+'-sample']
                text = [v.tobytes().decode() for v in data[tag+'-text']]
                arms = ('Tree', 'Single', 'Pair', 'TreeSingle', 'TreePair')
                means = [case['matched'][k] for k in arms]
                np.testing.assert_allclose(rows.mean(0), means, atol=1e-12, rtol=0)
                np.testing.assert_allclose(first_last[:, :, :5].mean(1), rows[[0,-1]],
                                           atol=1e-12, rtol=0)
                case.update(rows=rows.round(7).tolist(), samples=first_last.round(8).tolist(),
                            text=text)
    payload = json.dumps(report, separators=(',', ':'), allow_nan=False)
    assert '</' not in payload
    template = Path(__file__).with_name('tree_learning.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('/*DATA*/', payload))
