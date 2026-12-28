"""F135. Keep success at a fixed deadline separate from successful learning."""
import json
from pathlib import Path
import sys

import numpy as np

from live_arrivals import ARMS, identity
from rolling_score import evaluate, decision, save
from rare_passages import losses, flag

START = 4068


def classify(g,trigger,first,cheap):
    performance = all(g[k] for k in ('acquire','retain','story','single','permanent'))
    timely = g['timely'] and trigger>=first
    return dict(g,timely=timely,performance=performance,cheaper=cheap,
                passed=performance and timely and cheap,saved=performance and timely and cheap)


def outcome(arms,control,first):
    a = arms['Twice']
    # Both comparison slots use the same candidate. No Rolling fit in F135.
    tests = decision(dict(arms,Rolling=a,Loss=a),dict(Rolling=control,Loss=control),START)['Rolling']
    return classify(tests,a['trigger'],first,a['cost']['targets']<arms['Permanent']['cost']['targets'])


def main(pairs,root):
    cases = {}
    for t in range(12):
        name,seed = identity(t)
        trial = root/name
        plain = np.load(pairs/(name+'-Plain.npy'))
        with np.load(trial/'data.npz') as z:
            labels = np.any(z['Fresh']!=plain,axis=1)[START:]
        first = int(np.flatnonzero(labels)[0])+START+1
        folder = trial/seed/'Fresh'
        base = np.load(pairs/(name+'-Plain')/'loss.npy')
        events = flag(losses(base))['Twice']
        control = int(np.argmax(events)+1) if events.any() else None
        arms = {k:evaluate(folder/k,'Fresh',labels) for k in ARMS}
        tr = arms['Twice']['trigger']
        stage = None if tr is None else ((tr-1)//64)*64
        gates = outcome(arms,control,first)
        cases[name] = dict(offset=START,seed=int(seed)+2700,first=first,
                           early=int(labels[:128].sum()),control=control,
                           snapshot=stage,arms=arms,gates=gates)
        print(name,tr,control,gates)
    summary = dict(cases=cases,success=sum(v['gates']['passed'] for v in cases.values()),
                   performance=sum(v['gates']['performance'] for v in cases.values()))
    save(root/'summary.json',summary)
    print('Strict',summary['success'],'Performance',summary['performance'])
    viewer = Path(__file__).with_suffix('.html.in').read_text()
    (root/'comparison.html').write_text(viewer.replace('@DATA@',json.dumps(summary,allow_nan=False)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
