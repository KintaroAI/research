"""Inspect recorded loss windows and subsequent updates without a training environment."""
import json
from pathlib import Path

import numpy as np


def prepare(out, order, arm):
    names=['Live','Saved']
    cut=arm['split']['at']
    parent=arm['split']['parent']
    story=min(range(2),key=lambda i:arm['initial']['old-G'][names[i].lower()])
    with np.load(out/f'{order}.npz') as z:
        assert len(z['choice'])==arm['end'] and arm['end']%64==0
        rows=np.column_stack([z[n.lower()][:cut] for n in names])
        assert len(arm['split']['margins'])==cut
        blocks=[]
        prior=np.pad(z['clone_prior'],(cut,0))
        for j in range(0,arm['end'],64):
            sl=slice(j,j+64)
            counts=np.bincount(z['choice'][sl],minlength=3)
            blocks.append(dict(counts=counts.tolist(),share=float(prior[sl].mean()),
                               cost=float(z['routed'][sl].mean())))
        for tick,m in arm['at'].items():
            selected=blocks[:int(tick)//64]
            np.testing.assert_array_equal(np.sum([b['counts'] for b in selected],0),m['counts'])
            assert abs(np.mean([b['cost'] for b in selected])-m['online'])<1e-10
    return dict(arm=arm,blocks=blocks,rows=rows.tolist(),window=rows[-4:].mean(0).tolist(),
                parent=names[parent],story=names[story])


def render(args, label='F00081', rule='last excerpt'):
    summary=json.loads((args.out/'summary.json').read_text())
    arms={k:prepare(args.out,k,v) for k,v in summary['arms'].items()}
    page=Path(__file__).with_name('third_branch.html.in').read_text()
    text=page.replace('__DATA__',json.dumps(arms,allow_nan=False))
    text=text.replace('__LABEL__',label).replace('__RULE__',rule)
    (args.out/'comparison.html').write_text(text)
