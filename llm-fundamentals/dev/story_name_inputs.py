"""F152. Reproduce the data checks without loading an unstable reader."""
import json
from pathlib import Path
import sys

import check_story_name as audit
import story_name as name


def check(out, prior):
    source = prior / 'Dense-1461.json'
    setup = name.read(prior / 'setup.json')
    fit = name.read(source)
    history = {p['step']: p['bpb'] for p in fit['validation']}
    assert fit['arm'] == 'Dense' and fit['seed'] == 1461
    assert history[10000] <= 1.5 and history[30000] - history[10000] >= .5
    assert fit['final']['bpb'] > 1.5
    rows, pilot, counts = name.select(setup['corpus'])
    ids = name.expand(rows + pilot, name.read(name.BASE / 'data01.json'))
    record = dict(rows=rows, pilot=pilot, selection=counts, inputs=name.fingerprint(ids.numpy()))
    rebuilt = audit.rebuild(json.loads(json.dumps(record)), setup['corpus']['shards'])
    assert (rebuilt == ids.numpy()).all()
    record.update(prior=name.digest(source), spec_sha256=name.digest(name.SPEC),
                  failure={k: history[k] for k in (10000, 20000, 30000)},
                  final=fit['final']['bpb'], models_scored=0)
    out.mkdir(exist_ok=True, parents=True)
    (out / 'eligibility.json').write_text(json.dumps(record, indent=2) + '\n')
    print('Blocked on Dense. No reader scored.', len(rows), len(pilot), counts)


if __name__ == '__main__':
    check(*map(Path, sys.argv[1:]))
