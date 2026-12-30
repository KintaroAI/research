"""F328. Check source spans, exclusions, edits, both candidate layouts and ties."""
from pathlib import Path
import sys
import numpy as np
from tokenizers import Tokenizer

import audit309 as earlier
from audit257 import load,digest
from subword_fresh import paths
from story_corpus import BASE

def audit_sources(d,cfg,p):
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    words=('lion monkey tiger elephant apple pear banana peach tree leaf flower bush hand foot arm leg '
           'box bag jar basket river pond lake ocean king queen prince princess doll kite ball puzzle').split()
    doc=set(d['doc'].flat)
    assert len(doc)==768
    for name,h in cfg['excluded'].items():
        assert digest(BASE/name)==h and doc.isdisjoint(earlier.identity(x['story']) for x in load(BASE/name))
    seen=set()
    assert len(set(d['text'].flat))==768
    for sh in range(33,36):
        name=f'data{sh}.json'
        assert digest(BASE/name)==cfg['shards'][name]
        data=load(BASE/name)
        for k in zip(*np.nonzero(d['shard']==sh)):
            text=data[d['row'][k]]['story'].strip()
            assert earlier.identity(text)==d['doc'][k]
            i=d['start'][k]
            enc=tok.encode(text)
            row=enc.ids[i:i+16]
            assert row==d['ids'][k].tolist() and enc.offsets[i][0]==d['offset'][k]
            assert tok.decode(row)==d['text'][k] and tok.encode(str(d['text'][k])).ids==row
            pos=d['pos'][k]
            assert pos==[4,11][(k[0]+k[1])%2]
            assert tok.decode([row[pos]])==' '+words[k[2]*4+d['word'][k]]
            row[pos]=int(d['neutral'])
            assert tok.encode(tok.decode(row)).ids==row and tok.decode([row[pos]])==' thing'
            seen.add(tuple(row))
        del data
    assert len(seen)==768
    for g in range(8):
        for side in (0,1):
            pairs=d['word'][side::2,:,g]
            assert sorted(map(tuple,pairs))==sorted([(a,b) for a in range(4) for b in range(4) if a!=b]*2)
    hits=earlier.find_hits(p[257],p[281],d['ids'].reshape(-1,16))
    assert hits==cfg['history'][-1]['training'] and not any(v['hits'] for v in hits.values())


def vote(row,idx,q,k):
    order=idx[np.argsort(-row[idx])]
    boundary=row[order[k-1]]
    n=np.count_nonzero(row[order]>boundary+1e-9)
    band=order[np.abs(row[order]-boundary)<=1e-9]
    return ((order[:n]%8==q%8).sum()+(k-n)*np.mean(band%8==q%8))/k


def recount(matrix,d):
    flat=np.arange(768)
    position=d['pos'].reshape(-1)
    word=d['word'].reshape(-1)+flat%8*4
    actual=np.empty((2,2,768))
    for q in flat:
        cand=flat[(position!=position[q])&(word!=word[q])]
        near=cand[cand//16==q//16]
        assert len(cand)==372 and len(near)==8 and sum(cand%8==q%8)==36
        for j in (0,1):
            actual[j,:,q]=vote(matrix[j,q],near,q,1),vote(matrix[j,q],cand,q,10)
    return actual


def main(out,root):
    cfg=load(out/'setup.json')
    r=load(out/'verified.json')
    assert digest(out/'setup.json')==r['setup'] and r==load(out/'scores.json')
    assert digest(out/'panel.npz')==cfg['panel']
    d=dict(np.load(out/'panel.npz'))
    audit_sources(d,cfg,paths(root))
    for k,h in r['raw'].items():
        path=out/(k+'.npz')
        assert digest(path)==h
        z=np.load(path)
        tr=recount(z['matrix'],d)
        np.testing.assert_allclose(tr,z['trace'],atol=1e-12,rtol=0)
        for a,mode in zip(tr,('intact','neutral'),strict=True):
            v=r['views'][k][mode]
            np.testing.assert_allclose(a.mean(1),[v['local']['estimate'],v['precision']])
            np.testing.assert_allclose(a[1].reshape(-1,8).mean(0),v['classes'])
    print('PASS sources, exclusions, counts and neighborhoods')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
