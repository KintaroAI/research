"""Portable traffic viewer for the three model sizes. No corpus excerpts or weights."""
import base64
import json
from pathlib import Path

import numpy as np
from small_networks import dispatch
from tiny_experts import digest


def render(out):
    data=json.loads((out/'summary.json').read_text())
    route=dispatch()
    assert digest(route.tobytes())==data['table']
    data['map']=base64.b64encode(route.astype('<u2').tobytes()).decode()
    for n,row in data['arms'].items():
        with np.load(out/f'{n}.npz') as f:
            row['traffic']={k:f['counts-'+k].tolist() for k in 'SG'}
            row['calls']={k:f[k+'-steps'].tolist() for k in row['passes']}
    template=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))))
