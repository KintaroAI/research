"""F313. Remove every exact copy of a known training hit, keeping F309's sampler."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
from subword_holdout import write
import subword_categories as source

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00301-subword-filtered.json'
EXTRA = ('subword_filtered','test_subword_filtered','audit313')
F309 = '366a1fe7f091570b5f039be69f2e14ea25277ed87aeada4c8dfc051e62b8b08e'
LIMIT = 7  # First replacement and at most six further rounds.


def hit_rows(ids,training):
    """Per-field hit lists index the 768 rows, never positions in the training corpus."""
    rows = ids.reshape(-1,16)
    ix = sorted({i for field in training.values() for i in field['hits']})
    assert all(type(i) is int and 0 <= i < len(rows) for i in ix)
    out = [dict(row=i,ids=rows[i].tolist()) for i in ix]
    assert len({tuple(r['ids']) for r in out}) == len(ix)
    return out


def purge(pools,banned):
    """Remove exact sequences globally, independent of their document or marker position."""
    counts = Counter()
    kept = {}
    for key,items in pools.items():
        kept[key] = []
        for r in items:
            if r.ids in banned:
                counts[r.ids] += 1
            else:
                kept[key].append(r)
    # Every ban arose from a selected row of this original, unfiltered candidate bank.
    assert set(counts) == banned
    return kept,[counts[k] for k in sorted(banned)]


def advance(i,hits,banned):
    new = {tuple(row['ids']) for row in hits}
    assert len(new) == len(hits) and new.isdisjoint(banned)
    assert 0 <= i <= LIMIT
    if not new or i == LIMIT:
        return None
    return banned | new


def controls():
    a,b,c = (tuple(range(j,j+16)) for j in (10,20,30))
    near = a[:-1]+(1024,)
    def fake(seq,i):
        return source.Row('car',4,seq,'',str(i),30,i,1,2)
    pools = {'one':[fake(a,1),fake(b,2)],'two':[fake(a,3),fake(c,4),fake(near,5)]}
    x = np.array([a,b,c,near],dtype='<u2')
    first = hit_rows(x,dict(F257=dict(hits=[0]),Passage=dict(hits=[0])))
    assert first == [dict(row=0,ids=list(a))]
    ban = advance(0,first,set())
    kept,multiplicity = purge(pools,ban)
    assert multiplicity == [2] and [r.ids for r in kept['one']] == [b]
    assert [r.ids for r in kept['two']] == [c,near]
    second = hit_rows(x,dict(F257=dict(hits=[1])))
    ban = advance(1,second,ban)
    assert ban == {a,b} and purge(pools,ban)[1] == [2,1]
    assert advance(1,[],{a}) is None and advance(7,second,{a}) is None
    assert advance(6,second,{a}) == {a,b}
    return 6


def observations(prior,initial):
    values = {r['group']:r['count'] for r in prior}
    values.update(archives=5,initial=len(initial),removal=controls())
    spec = load(SPEC)
    output = []
    for item in spec['input']+spec['control']+spec['measurement']:
        key = item['group']
        assert item['metric'] == 'errors' and item['limit'] == 0 and item['op'] == '=='
        assert values[key] >= item['min_count']
        output.append(dict(group=key,metric='errors',value=0,count=values[key]))
    return output


def read_panel(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def same_panel(a,b):
    assert set(a) == set(b)
    for k,x in a.items():
        np.testing.assert_array_equal(x,b[k],strict=True)


def inputs(f257,f268,f278,f281,f309):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    assert digest(f309/'verified.json') == F309
    ref = load(f309/'verified.json')
    assert ref == load(f309/'scores.json') and ref['decision'] == 'negative'
    assert ref['setup'] == digest(f309/'setup.json')
    assert ref['raw'] == digest(f309/'panel.npz') and ref['review'] == digest(f309/'review.txt')
    prior = source.inputs(f257,f268,f278,f281)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(q) for q in load(f257/'pieces.json')]
    markers,neutral = source.vocabulary(tok,pieces)
    prior.update(observations=source.observations(markers),markers=markers.tolist(),neutral=neutral)
    assert prior == load(f309/'setup.json')
    original = read_panel(f309/'panel.npz')
    assert source.review(original).encode() == (f309/'review.txt').read_bytes()
    words,pos = source.schedule()
    for k,x in dict(markers=markers,word=words,pos=pos,neutral=np.array(neutral,dtype='<i8')).items():
        np.testing.assert_array_equal(original[k],x,strict=True)
    initial = hit_rows(original['ids'],ref['training'])
    assert len(initial) == len(ref['training']['F257']['hits']) == 25
    assert ref['training']['Passage']['hits'] == [128,444]
    code = {**prior['code'],**{m:digest(HERE/(m+'.py')) for m in EXTRA}}
    cfg = dict(prior,f309=F309,code=code,spec_sha256=digest(SPEC),limit=LIMIT,
               observations=observations(prior['observations'],initial))
    return cfg,tok,pieces,original,ref


def overlap(original,current):
    a,b = (x['ids'].reshape(-1,16) for x in (original,current))
    return dict(windows=len(set(map(bytes,a)) & set(map(bytes,b))),
                documents=len(set(original['doc'].flat) & set(current['doc'].flat)),
                slots=int((a == b).all(-1).sum()))


def store_panel(path,fields,verify):
    if verify:
        same_panel(fields,read_panel(path))
    else:
        with path.open('xb') as f:
            np.savez(f,**fields)
    return digest(path)


def store_bytes(path,data,verify):
    if verify:
        assert path.read_bytes() == data
    else:
        with path.open('xb') as f:
            f.write(data)
    return digest(path)


def run(out,f257,f281,setup,tok,pieces,original,ref,verify):
    markers = original['markers']
    neutral = int(original['neutral'])
    words,pos = source.schedule()
    pools = source.eligible(setup,tok,pieces,markers)
    banned,history = set(),[]
    for i in range(LIMIT+1):
        kept,removed = purge(pools,banned)
        rows,support = source.select(kept,words,pos,neutral)
        fields = source.pack(rows,words,pos,markers,neutral,tok,pieces)
        assert banned.isdisjoint(r.ids for r in rows.flat)
        assert support['candidates']+sum(removed) == ref['support']['candidates']
        # A fresh, full stream scan for every panel, including round zero.
        training = source.check_training(fields,f257,f281)
        if i == 0:
            same_panel(fields,original)
            assert support == ref['support'] and training == ref['training']
            raw = ref['raw']
        else:
            path = out/f'round-{i:02d}.npz'
            raw = store_panel(path,fields,verify)
        hits = hit_rows(fields['ids'],training)
        history.append(dict(round=i,raw=raw,support=support,training=training,hits=hits,
                            banned_before=len(banned),removed=removed))
        print('round',i,'prior bans',len(banned),'excluded occurrences',sum(removed),
              'new matches',len(hits),'flat indices',[r['row'] for r in hits],flush=True)
        new = advance(i,hits,banned)
        if new is None:
            break
        banned = new
    assert i > 0 and (i == LIMIT or not hits)
    final = store_bytes(out/'panel.npz',path.read_bytes(),verify)
    assert final == history[-1]['raw']
    preview = source.review(fields).replace('F309','F313',1)
    review = store_bytes(out/'review.txt',preview.encode('utf-8'),verify)
    return dict(setup=digest(out/'setup.json'),raw=final,review=review,f309=F309,
                galleries=48,documents=768,masked=768,training=training,support=support,
                rounds=i,history=history,shared=overlap(original,fields),
                decision='negative' if hits else 'success')


def main(mode,out,f257,f268,f278,f281,f309):
    assert mode in ('preflight','run','verify')
    out.mkdir(parents=True,exist_ok=True)
    setup,tok,pieces,original,ref = inputs(f257,f268,f278,f281,f309)
    if mode == 'preflight':
        return write(out/'setup.json',setup)
    assert setup == load(out/'setup.json')
    result = run(out,f257,f281,setup,tok,pieces,original,ref,mode=='verify')
    print('F313',result['decision'],'replacement rounds',result['rounds'],'shared',result['shared'])
    if mode == 'run':
        write(out/'scores.json',result)
    else:
        assert result == load(out/'scores.json')
        write(out/'verified.json',result)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 8
    main(sys.argv[1],*map(Path,sys.argv[2:]))
