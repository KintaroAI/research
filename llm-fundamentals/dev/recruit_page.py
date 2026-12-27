"""F00045 viewer. Keep the full allocation record available offline."""
import json
from pathlib import Path
import numpy as np


def render(out):
    data = json.loads((out/'summary.json').read_text())
    for key, arms in data['arms'].items():
        delay = data['detections'][key]['delay']
        for name, result in arms.items():
            with np.load(out/f'{key}-{name}.npz') as raw:
                result['choice'] = [-1]*delay + raw['choice'].tolist()
                result['best'] = [-1]*delay + raw['best'].tolist()
                result['curve'] = raw['total'].round(7).tolist()
                result['sequence'] = ''.join(raw['source'].tolist())
                assert len(result['choice'])==len(result['curve'])==len(result['sequence'])
    template = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(template.replace('__DATA__',json.dumps(data,separators=(',',':'))))
