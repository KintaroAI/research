"""F00060. Zoom to the change or the first false alarm."""
import json
from pathlib import Path
import numpy as np


def render(out, experiment='F00060'):
    report=json.loads((out/'summary.json').read_text())
    cases={}
    with np.load(out/'scores.npz') as f:
        for stage in report['stages'].values():
            for k,case in stage['cases'].items():
                trace=f[k]
                at=case['first'] or len(trace)
                b=case['boundary']
                pick=set(range(b-48,b+32))
                pick.update(range(max(0,at-48),min(at+32,len(trace))))
                case['trace']={str(i+1):[round(float(v),5) for v in trace[i]] for i in sorted(pick)}
                cases[k]=case
    data=dict(cases=cases,config=report['config'],passed=report['passed'])
    page=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__',json.dumps(data)).replace('__EXP__',experiment))
