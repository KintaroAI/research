"""F00043. Compare costs on the very same visits."""
import json
from pathlib import Path
import numpy as np


def render(out):
    data=json.loads((out/'summary.json').read_text())
    for key,arms in data['arms'].items():
        for kind,row in arms.items():
            with np.load(out/f'{key}-{kind}.npz') as record:
                row['cost']=record['routed'].reshape(-1,64).round(7).tolist()
    template=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))))
