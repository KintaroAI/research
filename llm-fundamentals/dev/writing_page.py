"""Self-contained view of the hard and easy source changes in F00033."""
from pathlib import Path
import json
import numpy as np
from two_paths import filter_prior


def render(out):
    report = json.loads((out/'summary.json').read_text())
    d = report['pairs']
    for pair, test in d.items():
        for key, row in test['rows'].items():
            with np.load(out/f'{pair}-{key}.npz') as data:
                labels = data['labels']
                prob = filter_prior(data['cost'])
                bigram = data['prior']
                changes = np.flatnonzero(data['splice'])
                examples = []
                for switch in (True, False):
                    choice = changes[(labels[changes]!=labels[changes-1])==switch]
                    for pos in choice[(choice>32)&(choice<len(labels)-96)][:24]:
                        i = slice(pos-32,pos+96)
                        examples.append(dict(switch=switch, at=int(pos),
                            truth=labels[i].tolist(),prior=np.round(prob[i],3).tolist(),
                            cheap=np.round(bigram[i],3).tolist()))
                row['examples'] = examples
    html = Path(__file__).with_suffix('.html.in').read_text()
    (out/'comparison.html').write_text(html.replace('__DATA__',json.dumps(d,separators=(',',':'))))
