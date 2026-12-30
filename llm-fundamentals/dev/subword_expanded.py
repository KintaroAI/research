"""F278. Apply the frozen F275 sampler over six source files."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load
from story_corpus import BASE
import synopsis_data as data
import synopsis_gallery as gallery
import subword_holdout as previous
import subword_synopsis as original
from subword_synopsis import store

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00266-subword-expanded.json'
SHARDS = tuple(f'data{i}.json' for i in range(30,36))


def inputs(f257,f235,f242,f268,cache,f275):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup = original.inputs(f257,f235,f242,f268,cache)
    obs = original.controls()
    assert dict(setup,observations=obs)==load(f275/'setup.json')
    first = load(f275/'verified.json')
    assert first==load(f275/'scores.json') and first['setup']==digest(f275/'setup.json')
    assert first['counts']['hard']==56 and first['decision']=='negative'
    sources = load(f235/'setup.json')['selection']['shards']
    assert not set(SHARDS).intersection(load(f242/'setup.json')['selection']['opened'])
    assert not set(SHARDS).intersection(setup['excluded'])
    for name in SHARDS:
        assert digest(BASE/name)==sources[name]
    setup['shards'] = {k:sources[k] for k in SHARDS}
    setup['code'].update({k:digest(HERE/(k+'.py')) for k in ('subword_expanded','audit278')})
    for r in obs:
        r['count'] += {'sources':3,'panels':1}.get(r['group'],0)
    setup.update(spec_sha256=digest(SPEC),observations=obs,f275=digest(f275/'verified.json'))
    return setup


def membership(records):
    return {r['doc'] for groups in records.values() for episode in groups for r in episode['rows']}


def main(mode,out,f257,f235,f242,f268,cache,f275):
    assert mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    setup = inputs(f257,f235,f242,f268,cache,f275)
    data.SHARDS = SHARDS
    if mode=='preflight':
        return previous.write(out/'setup.json',setup)
    assert setup==load(out/'setup.json')
    pieces = [bytes.fromhex(h) for h in load(f257/'pieces.json')]
    train = np.memmap(f257/'train.bin',mode='r',dtype='<u2')
    rows,stats = data.filter_rows(data.candidates(f257,setup),train,pieces)
    groups,stats['hard_available'] = data.select(rows)
    fields,labels,records = data.pack(groups)
    counts = {k:len(g) for k,g in groups.items()}
    stats['shared_F275'] = len(membership(records) & membership(load(f275/'verified.json')['records']))
    print('support',stats,counts)
    files = store(out,fields,labels,pieces,mode=='verify')
    freq = load(f257/'verified.json')['splits']['train']['frequencies']
    lexical = {}
    for name,n in counts.items():
        if n:
            keys = gallery.load_labels(out,name)
            result = lexical[name] = gallery.lexical(*gallery.load_fields(out,name),keys,pieces,freq)
            if name.startswith('hard'):
                assert result['stem_count']['two']['estimate']==result['stem_count']['four']['estimate']==.5
                if keys['exact'].any():
                    assert result['content_count']['exact_two']['estimate']==.5
            print(name,{k:[round(v['estimate'],4) for v in rows.values()]
                        for k,rows in result.items()})
    ok = (counts['random']==512 and counts['hard']>=64 and
          counts['random_pilot']==counts['hard_pilot']==4)
    result = dict(setup=digest(out/'setup.json'),decision='success' if ok else 'negative',
                  records=records,counts=counts,support=stats,raw=files,lexical=lexical)
    if mode=='run':
        previous.write(out/'scores.json',result)
    else:
        assert load(out/'scores.json')==result
        previous.write(out/'verified.json',result)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
