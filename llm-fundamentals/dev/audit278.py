"""F278. Verify extended bindings and invoke the original F275 field auditor."""
import sys
from pathlib import Path
import audit275
from audit257 import digest,load
from synopsis_gallery import SPLITS

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00266-subword-expanded.json'


def bindings(out,f257,f235,f242,f268,cache):
    record,setup = load(out/'verified.json'),load(out/'setup.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    assert setup['spec_sha256']==digest(SPEC)
    plan = load(SPEC)
    assert plan['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for rule,o in zip(plan['input']+plan['control']+plan['measurement'],setup['observations'],strict=True):
        assert (rule['metric'],rule['group'])==(o['metric'],o['group'])
        assert rule['limit']==o['value']==0 and rule['min_count']<=o['count']
    for key,want in setup['code'].items():
        assert digest(HERE/(key+'.py'))==want
    for name,want in record['raw'].items():
        assert digest(out/name)==want
    assert digest(f257/'verified.json')==setup['f257']
    assert digest(f235/'setup.json')==setup['f235']
    assert digest(f242/'setup.json')==setup['f242']
    assert digest(f268/'verified.json')==setup['f268']
    assert digest(cache/'manifest.json')==load(f257/'setup.json')['manifest']
    manifest = load(cache/'manifest.json')
    assert manifest['shards'].items() <= setup['excluded'].items()
    for split in ('train','report','validation'):
        assert digest(cache/(split+'.bin'))==manifest[split]['sha']
        assert digest(f257/(split+'.bin'))==load(f257/'verified.json')['splits'][split]['sha']
    assert sorted(setup['excluded'])==[f'data{i:02d}.json' for i in (*range(25),49)]
    assert sorted(setup['shards'])==[f'data{i}.json' for i in range(30,36)]
    blocked = {row['doc'] for d in (f235,f242) for k in ('pilot','rows') for row in load(d/'setup.json')[k]}
    old = load(f268/'verified.json')
    blocked.update(r['doc'] for group in old['pilot']+old['report'] for r in group)
    assert set(setup['prior'])==blocked
    counts = {k:len(record['records'][k]) for k in SPLITS}
    assert counts==record['counts'] and counts['hard']<=128
    ok = counts['random']==512 and counts['hard']>=64 and counts['random_pilot']==counts['hard_pilot']==4
    assert record['decision']==('success' if ok else 'negative')
    return record,setup


def audit(out,f257,f235,f242,f268,cache,f275):
    record,setup = bindings(out,f257,f235,f242,f268,cache)
    origin = load(f235/'setup.json')['selection']['shards']
    assert setup['shards'].items() <= origin.items()
    assert not setup['shards'].keys() & load(f242/'setup.json')['selection']['opened'].keys()
    assert setup['f275']==digest(f275/'verified.json')
    old = load(f275/'verified.json')
    assert old['counts']['hard']==56 and old['decision']=='negative'
    def docs(data):
        return {r['doc'] for k in SPLITS for episode in data['records'][k] for r in episode['rows']}
    assert len(docs(old)&docs(record))==record['support']['shared_F275']
    # Supply the six-shard allowlist to F275's independent field-level audit.
    prior = audit275.bindings
    try:
        audit275.bindings = bindings
        audit275.audit(out,f257,f235,f242,f268,cache)
    finally:
        audit275.bindings = prior
    print('F278 six-shard checks passed')


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
