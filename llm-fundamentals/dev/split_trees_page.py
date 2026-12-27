"""Show a short slice of each measured pass through two interleaved documents."""
import json
from pathlib import Path

import numpy as np

import matched_text
from identical_endings import stream


def render(out):
    s=json.loads((out/'summary.json').read_text())
    check=json.loads((out/'audit.json').read_text())
    _,probe,_=matched_text.corpora()
    for key,case in s['cases'].items():
        assert max(check[key]['errors'].values())<1e-10
        width=int(key.split('-')[0])
        raw,labels=stream(probe,width,key[-1])
        assert matched_text.digest(raw)==case['raw']
        case['examples']=[]
        with np.load(out/(key+'.npz')) as z:
            for visit in range(1,9):
                mid=visit*width
                sl=slice(mid-24,mid+24)
                row=dict(offset=mid,excerpt=raw[mid-24:mid+32].decode(),
                         after='SG'[int(labels[mid])])
                for field in ('Pooled','Detected','Detected1','Detected2','DetectedPrior','DetectedEqual'):
                    row[field]=np.around(z[field][sl],7).tolist()
                case['examples'].append(row)
    source=Path(__file__).with_name('split_trees.html.in').read_text()
    (out/'comparison.html').write_text(source.replace('__RESULTS__',json.dumps(s,allow_nan=False)))
