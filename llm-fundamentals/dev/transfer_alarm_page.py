"""F00075 offline comparisons, using the exact observer outputs."""
from base64 import b64encode
import json
from pathlib import Path

import numpy as np


def render(folder):
    results = json.loads((folder/'summary.json').read_text())
    stages = results['stages']
    payload = dict(stages=stages, values={})
    with np.load(folder/'scores.npz', allow_pickle=False) as logs:
        for key in logs.files:
            a = logs[key]
            assert a.shape == (6144,2)
            bits = np.ascontiguousarray(a[:,0],dtype='<f8').tobytes()
            payload['values'][key] = b64encode(bits).decode('ascii')
        for name, stage in stages.items():
            for case, data in stage['cases'].items():
                left = logs[name+'-'+case[0]+'-prefix']
                right = logs[name+'-'+case+'-tail']
                trace = np.vstack((left,right))
                mask = trace[:,0] > data['limit']
                mask[:1024] = False
                np.testing.assert_array_equal(mask, trace[:,1]>0)
                hits = np.flatnonzero(trace[:,1]==32)
                assert (int(hits[0])+1 if len(hits) else None) == data['first']
    raw = json.dumps(payload,allow_nan=False,separators=(',',':'))
    template = Path(__file__).with_name('transfer_alarm.html.in').read_text()
    assert '</' not in raw and template.count('/*DATA*/')==1
    (folder/'comparison.html').write_text(template.replace('/*DATA*/', raw))
