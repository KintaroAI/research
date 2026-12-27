"""Show complete first-alarm traces and the cost of keeping a snapshot."""
import json
from pathlib import Path

import numpy as np


def render(out):
    data = json.loads((out/'summary.json').read_text())
    for k, arm in data['arms'].items():
        raw = np.load(out/f'{k}.npy')
        for i, name in enumerate(('raw','excess')):
            lifted = np.lib.stride_tricks.sliding_window_view(raw[:,i],132)
            centered = lifted[:,128:].mean(axis=1)-lifted[:,:128].mean(axis=1)
            threshold = np.maximum(.1,3*lifted[:,:128].std(axis=1))
            lead = centered-threshold
            arm[name]['trace'] = np.round(lead,6).tolist()
    text = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(text.replace('__DATA__',json.dumps(data,separators=(',',':'))))
