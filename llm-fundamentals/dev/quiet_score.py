"""F133. Inspect the first signal on each uninterrupted trajectory."""
import json
from pathlib import Path
import sys

import numpy as np

from quiet_stories import TRIALS, OFFSET, CONDITIONS, save
from rare_passages import losses, flag
from twice_learn import Twice


def measure(raw, labels):
    values = losses(raw)
    events = flag(values)
    rule = Twice()
    primary = next((i for i,x in enumerate(values,1) if rule.observe(x)),None)

    def ids(a):
        return (np.flatnonzero(a)+1).tolist()

    def first(a):
        return next(iter(ids(a)),None)

    assert primary == first(events['Twice'])
    hits = ids(events['Both'])
    pair = [i for i in hits if primary and i<=primary][-2:]
    goals = ids(labels)
    summary = dict(twice=primary,rolling=first(events['Mean']),pair=pair,
                   true=sum(bool(labels[i-1]) for i in pair),hard=len(hits),
                   first=first(labels),early=int(labels[OFFSET:OFFSET+128].sum()),
                   eighth=goals[7] if goals else None)
    detail = dict(hard=hits,early=[t for t in goals if t<=OFFSET+1024],
                  parts={str(i):values[i-1].tolist() for i in hits})
    return summary, detail


def verdict(rows,name):
    quiet = [k for k,v in rows.items() if not v['first'] and v[name]]
    mixed = [v for v in rows.values() if v['first']]

    def by(v, deadline):
        return bool(v[name] and v['first']<=v[name]<=deadline)

    early = sum(by(v,OFFSET+128) for v in mixed)
    return dict(false=quiet,early=early,opportunities=sum(v['early']>=2 for v in mixed),
                eligible=sum(v['early']>=2 and by(v,OFFSET+128) for v in mixed),
                by_eighth=sum(by(v,v['eighth']) for v in mixed),
                by_block=sum(by(v,OFFSET+1024) for v in mixed),
                passed=not quiet and early==len(mixed))


def main(root):
    rows, details = {}, {}
    for t in range(TRIALS):
        reference = np.load(root/f'{t:02}-Plain.npy')
        for k in CONDITIONS:
            name = f'{t:02}-{k}'
            labels = np.any(reference!=np.load(root/(name+'.npy')),axis=1)
            raw = np.load(root/name/'loss.npy')
            rows[name], details[name] = measure(raw,labels)
            print(name,rows[name])
    tests = {k:verdict(rows,k) for k in ('twice','rolling')}
    print('Decisions',tests)
    result = dict(cases=rows,tests=tests)
    save(root/'summary.json',result)
    save(root/'events.json',details)
    page = Path(__file__).with_suffix('.html.in').read_text()
    payload = json.dumps(dict(result=result,events=details),allow_nan=False)
    (root/'comparison.html').write_text(page.replace('@DATA@',payload))


if __name__=='__main__':
    main(Path(sys.argv[1]))
