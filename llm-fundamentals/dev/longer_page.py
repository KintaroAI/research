"""Portable timeline of each comparison before and around a change."""
import json
from pathlib import Path
import numpy as np


def render(out):
    report=json.loads((out/'summary.json').read_text())
    cases={}
    with np.load(out/'scores.npz') as archive:
        for name,stage in report['stages'].items():
            for tag,r in stage['cases'].items():
                key=tag.split('-')[1]
                before=r['current']['boundary']
                trace=np.concatenate((archive[name+'-'+key+'-prefix'][:before],archive[tag]))
                summaries={}
                for label,center in [('change',before+1),('alarm',r['current']['first'])]:
                    if not center:
                        continue
                    lo,hi=max(1,center-64),min(len(trace),center+31)
                    summaries[label]=dict(start=lo,end=hi,
                        values=np.round(trace[lo-1:hi],2).tolist())
                cases[tag]=dict(**r,scenes=summaries)
    page=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__',json.dumps(cases,separators=(',',':'))))
