"""Build an offline view of predictions and who actually learned each excerpt."""
import json
from pathlib import Path

import numpy as np


def render(out):
    summary=json.loads((out/'summary.json').read_text())
    for order,arms in summary['arms'].items():
        for mode,v in arms.items():
            with np.load(out/f'{order}-{mode}.npz') as z:
                assert v['end']%64==0 and v['end']==len(z['choice'])
                blocks=[]
                for t in range(0,v['end'],64):
                    sl=slice(t,t+64)
                    blocks.append(dict(preferred=int((z['best'][sl]==v['g']).sum()),
                        got=int((z['choice'][sl]==v['g']).sum()),cost=float(z['routed'][sl].mean())))
                assert sum(b['got'] for b in blocks)==v['updates'][v['g']]
                assert abs(np.mean([b['cost'] for b in blocks])-v['both'])<1e-10
                v['blocks']=blocks
    tmp=Path(__file__).with_name('third_text.html.in').read_text()
    page=tmp.replace('__ARMS__',json.dumps(summary['arms'],allow_nan=False))
    (out/'comparison.html').write_text(page)
