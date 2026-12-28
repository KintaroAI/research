"""Self-contained F115 frozen comparisons and per-observation training choices."""
import json
import sys
from pathlib import Path

import numpy as np


def render(root):
    results = json.loads((root/'summary.json').read_text())
    for key,case in results['cases'].items():
        case['tracks'] = {}
        for arm in ('Winner','Skip'):
            t = case['alarm']
            if t is None:
                track = '0'*32768
            else:
                raw = np.load(root/key/arm/'online.npy')
                a,b = raw.sum(axis=1,dtype=np.float64).T
                track = '0'*t + ''.join(np.where(b<a,'1' if arm=='Winner' else '2','0'))
            assert len(track)==32768
            total = case['arms'][arm]['online']['all']
            assert track.count('0')==total['updates_m'] and track.count('1')==total['updates_s']
            case['tracks'][arm] = track
    template = Path(__file__).with_suffix('.html.in').read_text()
    assert template.count('__SCORES__')==1
    text = json.dumps(results,allow_nan=False,separators=(',',':'))
    (root/'comparison.html').write_text(template.replace('__SCORES__',text))


if __name__=='__main__':
    render(Path(sys.argv[1]))
