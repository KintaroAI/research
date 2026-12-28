"""F119. Show the local progress signal and both learners' decisions offline."""
import json
from pathlib import Path
import sys
import numpy as np


def render(root):
    result = json.loads((root/'summary.json').read_text())
    for key,case in result['cases'].items():
        t = case['alarm']
        track = np.zeros(32768,np.uint8)
        if t and 'Winner' in case['arms']:
            a,b = np.load(root/key/'Winner/online.npy').sum(axis=1,dtype=float).T
            track[t:] = b<a
            assert track.sum() == case['arms']['Winner']['cost']['saved_updates']
        case['track'] = ''.join(str(n) for n in track)
        with np.load(root/key/'train.npz') as z:
            u = z['moving'][:len(z['trial'])*64].reshape(-1,64,128)
            gap = z['trial'][:,:,32:].astype(float)-u[:,32:,32:]
            case['progress'] = (gap.mean(axis=(1,2))/np.log(2)).tolist()
            assert all(a<=.03 for a in case['progress'][:-1])
            assert (case['progress'][-1]>.03) == bool(t)
    src = Path(__file__).with_suffix('.html.in').read_text()
    data = json.dumps(result,allow_nan=False,separators=(',',':'))
    (root/'comparison.html').write_text(src.replace('__SCORES__',data))


if __name__=='__main__':
    render(Path(sys.argv[1]))
