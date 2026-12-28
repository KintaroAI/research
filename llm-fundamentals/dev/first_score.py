"""F128. The same gates and comparisons as F125 with two story-only starts."""
import json
from pathlib import Path
import sys

import numpy as np

from first_play import SEEDS, ARMS, save
from rolling_score import evaluate, decision, controls, OFFSETS


def main(root):
    plain,cases,choices,labels={}, {}, {}, {}
    with np.load(root/'data.npz') as z:
        flags=z['fresh_labels']
    for order in SEEDS:
        monitor=controls(root/order/'Control'/'Monitor')
        plain[order]=dict(Control=monitor)
        key=order+'/Fresh'
        choices[key]={}
        labels[key]=''.join(map(str,flags.astype(int)))
        arms={}
        for k in ARMS:
            folder=root/order/'Fresh'/k
            arms[k]=evaluate(folder,'Fresh',flags)
            with np.load(folder/'trace.npz') as z:
                choices[key][k]=''.join(map(str,z['updates']))
        off=OFFSETS['Fresh']
        cases[key]=dict(offset=off,arms=arms,gates=decision(arms,monitor,off))
        print(key,monitor,cases[key]['gates'])
    result=dict(plain=plain,cases=cases)
    save(root/'summary.json',result)
    page=Path(__file__).with_suffix('.html.in').read_text()
    payload=dict(result=result,choices=choices,labels=labels)
    (root/'comparison.html').write_text(page.replace('@DATA@',json.dumps(payload,allow_nan=False)))


if __name__=='__main__':
    main(Path(sys.argv[1]))
