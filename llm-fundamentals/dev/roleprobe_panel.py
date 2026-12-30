"""F297. A separate fit panel. The eight F285 actor pairs never occur here."""
from itertools import combinations,product
import numpy as np
from tokenizers import Tokenizer
from audit257 import load
from handoff_panel import ACTORS,NOUNS,Parser,texts

PAIRS = np.array([(a,b) for a,b in combinations(range(16),2) if a//2!=b//2])
WORDS = 'book ball pen stick shoe cake sock key'.split()
SIZES = dict(q=(3584,16),p=(7168,64),e=(7168,16))
MODES = ('held','inventory')
VIEWS = ('main','event','transfer')


def damaged():
    rng = np.random.default_rng(2971)
    signs = np.ones((8,3,112,8),dtype='i1')
    for row in signs.reshape(-1,8):
        row[rng.permutation(8)[:4]] = -1
    return signs


def train_pairs(held):
    if held is None:
        return np.arange(112)
    return np.flatnonzero((PAIRS//2!=held).all(axis=1))


def fold_rows(side,held):
    n = SIZES[side][0]//112
    return (train_pairs(held)[:,None]*n+np.arange(n)).ravel()


def generate(f257,archive):
    tokenizer = Tokenizer.from_file(str(f257/'tokenizer.json'))
    fit = dict(pairs=PAIRS,shuffles=damaged())
    for field,shape in SIZES.items():
        cases = product(range(112),range(8),[0] if field=='q' else [0,2],range(2),range(2))
        metadata,lines = [],[]
        for pair,word,slot,grammar,role in cases:
            a,b = (ACTORS[x] for x in PAIRS[pair,::1-2*role])
            noun = WORDS[word]
            lines.append(texts(a,b,noun,noun,grammar,grammar,slot)[field])
            metadata.append((pair,word,slot,grammar,role))
        rows = np.array([x.ids for x in tokenizer.encode_batch_fast(lines)],dtype='<u2')
        assert rows.shape==shape
        fit[field],fit[field+'meta'] = rows,np.array(metadata)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    check(fit,archive,pieces)
    return fit,pieces


def check(fit,archive,pieces):
    Parser(pieces).check(archive)
    assert set(WORDS).isdisjoint(NOUNS) and len(set(WORDS))==8
    assert fit['shuffles'].shape==(8,3,112,8) and np.all(fit['shuffles'].sum(-1)==0)
    assert np.all(np.abs(fit['shuffles'])==1)
    seen = {bytes(row) for side in 'qrpe' for row in archive[side]}
    assert len(seen)==6144
    actor = np.array([pieces.index((' '+s).encode()) for s in ACTORS])
    nouns = np.array([pieces.index((' '+s).encode()) for s in WORDS])
    verb = {s:pieces.index((' '+s).encode()) for s in 'gave handed got received to from'.split()}
    for s,shape in SIZES.items():
        data = fit[s]
        pairs,word,slot,grammar,role = fit[s+'meta'].T
        assert data.shape==shape and np.all(pairs==np.arange(len(data))//(len(data)//112))
        material = set(map(bytes,data))
        assert len(material)==len(data) and not material.intersection(seen)
        seen.update(material)
        block = data[np.arange(len(slot))[:,None],slot[:,None]*16+np.arange(16)] if s=='p' else data
        if s=='p':
            np.testing.assert_array_equal(fit['e'],block)
            assert set(slot)=={0,2}
        a,b = PAIRS[pairs].T
        assert np.all(a//2!=b//2)
        first = np.where(role==grammar,a,b)
        second = np.where(role==grammar,b,a)
        i = 1 if s=='q' else 4
        assert np.array_equal(block[:,i],actor[first]) and np.array_equal(block[:,i+6],actor[second])
        assert np.array_equal(block[:,i+4],nouns[word])
        verbs = [verb[k] for k in (('gave','got') if s=='q' else ('handed','received'))]
        assert np.array_equal(block[:,i+1],np.array(verbs)[grammar])
        assert np.array_equal(block[:,i+5],np.array([verb['to'],verb['from']])[grammar])
        np.testing.assert_array_equal(np.sort(data[::2],axis=1),np.sort(data[1::2],axis=1))
        for held in range(8):
            use = fold_rows(s,held)
            assert len(use)==(2688 if s=='q' else 5376)
            assert not np.isin(data[use],actor[2*held:2*held+2]).any()
            assert len(np.unique(pairs[use]))==84
            assert np.unique(fit[s+'meta'][use,1:],axis=0,return_counts=True)[1].min()==84
    assert len(seen)==6144+17920


def geometry(actors,voice,kind):
    """Artificial controls with continuous two-coordinate codes for names."""
    angle = np.arange(16)*np.pi/8
    code = np.stack([np.cos(angle),np.sin(angle)],axis=1)
    a,b = code[actors].transpose(1,0,2)
    values = [a+b if kind=='bag' else a-b,voice[:,None]]
    if kind=='explicit':
        values.append((a-b)*voice[:,None])
    return np.concatenate(values,axis=1)


def artificial(fit,archive,kind):
    source,test = {},{}
    for s in SIZES:
        pair,word,slot,grammar,role = fit[s+'meta'].T
        first = PAIRS[pair].copy()
        reverse = grammar!=role
        first[reverse] = first[reverse,::-1]
        source[s] = geometry(first,1-2*grammar,kind)
        _,actors,q,p,_ = archive['cells'].T
        short = s=='q'
        voice = q if short else p
        order = archive['oq' if short else 'op']
        start = actors[:,None]*2+((order//2)^voice[:,None])
        pairs = np.stack([start,start^1],axis=2).reshape(-1,2)
        rows = geometry(pairs,np.repeat(1-2*voice,4),kind)
        ix = archive[s+'i'].ravel()
        test[s] = np.empty((len(archive[s]),rows.shape[1]))
        test[s][ix] = rows
        np.testing.assert_array_equal(test[s][ix],rows)
    return source,test
