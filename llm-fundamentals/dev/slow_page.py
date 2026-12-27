"""Plot the measured losses during a continuation without external resources."""
import json
from pathlib import Path
import numpy as np


def render(out):
    data=json.loads((out/'summary.json').read_text())
    for key, arms in data['arms'].items():
        for name, arm in arms.items():
            with np.load(out/f'{key}-{name}.npz') as a:
                arm['winner']=a['winner'].tolist()
                arm['trace']={k:np.round(a[k],6).tolist() for k in arm['both']}
    page=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(page.replace('__DATA__',json.dumps(data,separators=(',',':'))))
