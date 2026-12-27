"""F00051. Display each of the five forecasts on the same visits."""
import json
from pathlib import Path
import numpy as np


def render(out):
    result=json.loads((out/'summary.json').read_text())
    for key,arms in result['arms'].items():
        for name,row in arms.items():
            with np.load(out/f'{key}-{name}.npz') as data:
                row['visits']=data['routed'].reshape(-1,64).mean(1).tolist()
                if name in ('random','winner','frozen'):
                    row['writes']=data['best' if name=='frozen' else 'choice'].reshape(-1,64).sum(1).tolist()
    body=Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(body.replace('__DATA__',json.dumps(result,separators=(',',':'))))
