"""F466. Independently check selected stories, identical keywords and packet comparisons."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit418 import arrays, check_intervals, digest, load
from audit440 import predictions
from audit453 import verdict, ORDER
import audit463 as base
from recall_panel import BLANK
from subword_recheck import corpus_matches
import suffix_panel as old

eq = np.testing.assert_array_equal


def provenance(out,root,cache,freq):
    src = load(out/'source.json')
    assert src['file']==digest(out/'selection.npz') and src['cache']==digest(cache/'manifest.json')
    selected = arrays(out/'selection.npz')
    rows = selected['rows']
    refs = selected['reserve']
    assert refs.shape==(9216+2*2560,2)
    known = set(load(cache/'manifest.json')['shards'])|{'data42.json'}
    shards,_,_ = old.inputs(root,cache)
    assert src['sources']=={k:shards[k] for k in known|{'data43.json'}}
    stories = old.read(('data43.json',shards['data43.json']))
    documents = {old.canonical(stories[i]) for i,_ in refs}
    assert len(documents)==len(refs)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for sequence in pool.map(old.canonicalized,[(k,shards[k]) for k in sorted(known)]):
            assert documents.isdisjoint(sequence)
    p = root/'exp_00257/001_corpus'
    vocab = Tokenizer.from_file(str(p/'tokenizer.json'))
    pieces = [bytes.fromhex(z) for z in load(p/'pieces.json')]
    data = []
    for i,pos in refs:
        line = vocab.encode(stories[i],add_special_tokens=False).ids
        assert 0<pos<len(line)-86
        window = line[pos:pos+86]
        assert not BLANK.search(b''.join(pieces[k] for k in window))
        data.append(window)
    text = np.asarray(data,dtype='<u2')
    assert len(set(map(bytes,text[:,:48])))==len(set(map(bytes,text[:,46:70])))==len(refs)
    train = np.memmap(p/'train.bin',mode='r',dtype='<u2')
    hits = corpus_matches(train,dict(first=text[:,:48].copy(),last=text[:,46:70].copy()),freq)
    for k,u in hits.items():
        eq(u,selected[k])
        assert u.sum()==src['excluded'][k]
    blocked = set(np.flatnonzero(hits['first']|hits['last']))
    singles = [i for i in range(9216) if i not in blocked][:8192]
    paired = [i for i in range(9216,len(refs),2) if i not in blocked and i+1 not in blocked][:2048]
    order = singles+paired+[m+1 for m in paired]
    eq(order,selected['positions'])
    eq(rows,text[order],strict=True)
    old_pairs = base.keywords(text[9216:,:48],freq)
    eq(old_pairs[::2],old_pairs[1::2])
    assert len(set(map(bytes,old_pairs)))==2560
    return dict(ordinary=rows[:8192],matched=rows[8192:])


def verify_conditional(cost,new,s):
    n = len(new)//2
    def pair(delta,where):
        marked = np.where(where,delta,0.)
        return ((marked[n:]+marked[:n]).sum(1),
                where[n:].sum(1)+where[:n].sum(1))
    evidence = s['evidence']
    tests = {}
    for key in ('Rare','RareLiteral','JointBitSwap'):
        changes = (cost[key]-cost['JointBit'])[:,:8]
        tests['signs',key] = pair(changes,np.ones_like(new))
        tests['signs',key+'New'] = pair(changes,new)
    check_intervals(dict(signs=evidence),tests,n,4633)
    assert set(evidence)=={k[1] for k in tests}
    assert verdict(evidence,[(k,.02) for k in evidence])==s['beyond']


def packets(out,name,rows,s,qual,freq,book,corpus):
    n = len(rows)//2
    early,new = base.classes(rows,corpus)
    assert early.sum()==qual['early'] and new.sum()==qual['new']
    assert early.sum()>=(500 if name=='ordinary' else 150) and new.sum()>=10000
    base.contents(out,s,name,rows[:,:62],book,freq)
    if name=='matched':
        labels = base.keywords(rows[:,:48],freq)
        eq(labels[:n],labels[n:])
        assert len(set(map(bytes,labels)))==n
        data = (out/(name+'Rare.bin')).read_bytes()
        assert data==(out/(name+'RareLiteral.bin')).read_bytes()
        bits = np.unpackbits(np.frombuffer(data,dtype='u1').reshape(len(rows),28),axis=1)
        eq(bits[:n,:28],bits[n:,:28])
    cost = {}
    for label in (*base.METHODS,*(k+'Swap' for k in base.MESSAGE)):
        path = out/(name+label+'.npz')
        assert s['raw'][name+label]==digest(path)
        record = arrays(path)
        if label=='Raw16':
            for k,v in arrays(out/'direct'/(name+'Raw16.npz')).items():
                eq(record[k],v,strict=True)
        cost[label] = predictions(record,'direct',rows[:,46:])
    base.verify_report(cost,s['reports'][name],qual['raw'],early,new)
    contrast = base.pairs((cost['RawSwap']-cost['Raw62'])[:,:8],new)
    check_intervals(dict(raw=qual['raw']),{('raw','context'):contrast},n,4632)
    if name=='matched':
        assert verdict(qual['raw'],[('context',.02)])=='success'
        verify_conditional(cost,new,s)


def main(out,root,cache):
    cfg,s = load(out/'setup.json'),load(out/'verified.json')
    assert cfg['source']==digest(out/'source.json') and s==load(out/'scores.json')
    assert s['setup']==digest(out/'setup.json')
    q = root/'exp_00463/001_envelope'
    assert cfg['f463']==digest(q/'verified.json')
    old_result = load(q/'verified.json')
    for k,v in s['storage'].items():
        expected = old_result['storage'][k]
        overhead = 4 if k in ('JointBit','Random','Soft') else 0
        expected['calibration'] = overhead
        for label in ('bytes','including_B'):
            expected[label] += overhead
        assert v==expected
    book = np.fromfile(q/'lengths.bin',dtype='u1')
    freq = np.fromfile(q/'frequency.bin',dtype='<i4')
    corpus = root/'exp_00257/001_corpus'
    eq(freq,load(corpus/'verified.json')['splits']['train']['frequencies'])
    panels = provenance(out,root,cache,freq)
    print('Open sources, exact stories, offsets, exclusions and keyword pairs agree')
    for name,rows in panels.items():
        packets(out,name,rows,s,cfg['qualified'][name],freq,book,corpus)
        print(name,'packets, sampled logits, bits and paired bounds agree')
    assert s['replicated']==s['reports']['ordinary']['compared']['JointBit']
    assert min((s['replicated'],s['beyond']),key=ORDER.index)==s['decision']
    print('Decision',s['decision'])


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
