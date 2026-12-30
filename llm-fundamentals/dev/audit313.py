"""F313. Audit all recorded panels and rebuild their exact training-hit history on the CPU."""
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest, load
import audit309 as base
from story_corpus import BASE

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00301-subword-filtered.json'
PIN = '366a1fe7f091570b5f039be69f2e14ea25277ed87aeada4c8dfc051e62b8b08e'


def bind(out,f309,paths):
    original,ref = base.bind(f309,paths)
    assert ref['decision'] == 'negative' and digest(f309/'verified.json') == PIN
    config = load(out/'setup.json')
    scores = load(out/'verified.json')
    assert scores == load(out/'scores.json') and scores['setup'] == digest(out/'setup.json')
    assert scores['f309'] == config['f309'] == PIN and config['limit'] == 7
    assert scores['raw'] == digest(out/'panel.npz') and scores['review'] == digest(out/'review.txt')
    for k in set(original)-{'code','observations','spec_sha256'}:
        assert config[k] == original[k]
    extra = {'subword_filtered','test_subword_filtered','audit313'}
    assert set(config['code']) == set(original['code']) | extra
    for key,h in config['code'].items():
        assert h == digest(HERE/(key+'.py'))
    assert config['spec_sha256'] == digest(SPEC)
    spec = load(SPEC)
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    for item,obs in zip(spec['input']+spec['control']+spec['measurement'],config['observations'],strict=True):
        assert item['metric'] == obs['metric'] == 'errors' and obs['value'] == item['limit'] == 0
        assert item['group'] == obs['group'] and obs['count'] >= item['min_count']
    return config,ref,scores


def archives(f309,out,ref,scores):
    assert 1 <= scores['rounds'] <= 7
    history = scores['history']
    assert len(history) == scores['rounds']+1
    assert {q.name for q in out.glob('round-*.npz')} == {f'round-{i:02d}.npz' for i in range(1,len(history))}
    for k,s in ((0,ref),(-1,scores)):
        for field in ('raw','training','support'):
            assert history[k][field] == s[field]
    panels = []
    for i,r in enumerate(history):
        path = out/f'round-{i:02d}.npz' if i else f309/'panel.npz'
        assert r['round'] == i and digest(path) == r['raw']
        with np.load(path,allow_pickle=False) as f:
            panels.append({k:f[k] for k in f.files})
    return panels


def sources(panels,manifest,tok,pieces):
    """Read all excluded sources once, checking the union of selected documents."""
    selected = {q for p in panels for q in p['doc'].flat}
    assert selected.isdisjoint(manifest['prior'])
    for name,h in manifest['excluded'].items():
        assert digest(BASE/name) == h
        assert selected.isdisjoint(base.identity(r['story']) for r in load(BASE/name))
    for panel in panels:
        base.verify_source(panel,dict(manifest,excluded={}),tok,pieces)


def recount(panels,f257,f281):
    """A panel is small. Scan the entire training data once against their union."""
    rows = [p['ids'].reshape(-1,16) for p in panels]
    bank = np.unique(np.concatenate(rows),axis=0)
    actual = base.find_hits(f257,f281,bank)
    found = {k:{tuple(bank[i]) for i in v['hits']} for k,v in actual.items()}
    return [{k:dict(starts=actual[k]['starts'],
                    hits=[i for i,z in enumerate(block) if tuple(z) in seqs])
             for k,seqs in found.items()} for block in rows]


def verify_history(panels,scores,actual):
    """A new round requires an observed hit. No sequence can survive its first rejection."""
    history = scores['history']
    assert 2 <= len(history) <= 8 and len(history)-1 == scores['rounds']
    excluded = set()
    counts = {}
    initial = history[0]['support']['candidates']
    for i,(record,panel,train) in enumerate(zip(history,panels,actual,strict=True)):
        assert train == record['training'] and record['round'] == i
        rows = [tuple(r.tolist()) for r in panel['ids'].reshape(-1,16)]
        assert len(rows) == len(set(rows)) == 768
        assert excluded.isdisjoint(rows)
        assert len(excluded) == record['banned_before'] == len(record['removed'])
        for seq,n in zip(sorted(excluded),record['removed'],strict=True):
            assert type(n) is int and n > 0 and counts.setdefault(seq,n) == n
        assert sum(counts.values())+record['support']['candidates'] == initial
        hits = sorted(set().union(*(field['hits'] for field in train.values())))
        assert record['hits'] == [dict(row=j,ids=list(rows[j])) for j in hits]
        if i == 0:
            assert len(hits) == 25 and hits == train['F257']['hits']
            assert train['Passage']['hits'] == [128,444]
        if i < len(history)-1:
            assert hits, 'Clean panel reached before final round'
        excluded.update(rows[j] for j in hits)
    assert not hits or scores['rounds'] == 7
    assert scores['decision'] == ('negative' if hits else 'success')
    old,new = panels[0],panels[-1]
    old_keys = {tuple(row) for row in old['ids'].reshape(-1,16)}
    assert scores['shared'] == {
        'windows':sum(row in old_keys for row in rows),
        'documents':len(set(old['doc'].flat).intersection(new['doc'].flat)),
        'slots':sum(np.array_equal(a,b) for a,b in zip(old['ids'].reshape(-1,16),
                                                       new['ids'].reshape(-1,16),strict=True))}
    return len(excluded)


def audit(out,f257,f268,f278,f281,f309):
    cfg,ref,scores = bind(out,f309,{257:f257,268:f268,278:f278,281:f281})
    panels = archives(f309,out,ref,scores)
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(t) for t in load(f257/'pieces.json')]
    for i,(panel,record) in enumerate(zip(panels,scores['history'],strict=True)):
        review = base.verify_layout(panel,pieces,cfg,dict(scores,support=record['support']))
        if i == 0:
            assert (f309/'review.txt').read_bytes() == review.encode('utf-8')
        for k in ('word','pos','markers','neutral'):
            np.testing.assert_array_equal(panel[k],panels[0][k],strict=True)
    assert (out/'review.txt').read_bytes() == review.replace('F309','F313',1).encode('utf-8')
    sources(panels,cfg,tok,pieces)
    count = verify_history(panels,scores,recount(panels,f257,f281))
    print('F313 independently recounted',len(panels),'panels and',count,'distinct training matches.')
    print('Final panel',scores['decision'],'training matches',len(scores['history'][-1]['hits']))
    if scores['decision'] != 'success':
        raise ValueError('F313 blocked after seven replacement rounds with residual training matches')


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 7
    audit(*map(Path,sys.argv[1:]))
