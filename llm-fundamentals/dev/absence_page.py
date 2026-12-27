"""F00053. Individual skills at the same checkpoints and the first return visits."""
import json
from pathlib import Path
import numpy as np


def render(out):
    report=json.loads((out/'summary.json').read_text())
    for key,arms in report['arms'].items():
        for k,r in arms.items():
            with np.load(out/f'{key}-{k}.npz') as log:
                delay=len(log['total'])-len(log['choice'])
                assert delay in (3,7)
                pos=512-delay
                r['blocks']=[dict(saved=int(log['choice'][i:i+64].sum()),
                      best=int(log['best'][i:i+64].sum()),
                      loss=float(log['routed'][i:i+64].mean()))
                      for i in range(pos,min(6656,r['end'])-delay,64)]
                assert sum(b['saved'] for b in r['blocks'])==r['added']['saved_updates']
    template=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(report,separators=(',',':'))))
