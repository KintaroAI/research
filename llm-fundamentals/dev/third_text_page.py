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
    alternate='matched' in summary
    subtitle=(' We exchanged every <b>a</b> and <b>e</b> in these stories, '
              'including the tests. For example, “a little bear” becomes “e littla baer”.')
    section='<p id="matched"></p>' if alternate else ''
    for k,v in dict(EXP='F00074' if alternate else 'F00068',
          HEADING='The same stories with two vowels swapped' if alternate else 'A third text with two learners',
          EXTRA=subtitle if alternate else '',COMPARE=section,COMPARE_JS=compare_js() if alternate else '').items():
        tmp=tmp.replace('__'+k+'__',v)
    if alternate:
        for key,arms in summary['arms'].items():
            for mode,v in arms.items():
                v['compare']=summary['matched'][key][mode]
    page=tmp.replace('__ARMS__',json.dumps(summary['arms'],allow_nan=False))
    (out/'comparison.html').write_text(page)


def compare_js():
    return """ const earlier=a.compare[t]?.original
 el('matched').textContent=earlier
  ? 'With ordinary spelling at the same point in F00068, the largest cost on an earlier test was '+fmt(earlier.peak)+'. Here it is '+fmt(d.peak)+'.'
  : 'The ordinary spelling run stopped before reaching this point.'
"""
