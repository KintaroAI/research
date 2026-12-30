"""F269. Independent NumPy recount from actual messages and the locked F268 labels."""
from hashlib import sha256
from pathlib import Path
import re
import sys

import numpy as np

from audit257 import digest, load


HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00257-subword-natural.json'
VOCAB = 'cat dog rabbit horse kitten puppy bunny pony'.split()
LINES = [3,5,6,8,9,12,15,16,17,18,21,22,23,24,25,26,28,30,31,32,
         34,35,36,38,39,40,42,43,44,45,49,50,51,52,53,54,55,59,61,63]
SUBSETS = dict(full=np.arange(64), strict=np.array(LINES)-3)


def inputs(out, f257, f258, f259, f261, f262, f268):
    task, meta = load(SPEC),load(out/'setup.json')
    assert '3090' in meta['device'] and meta['spec_sha256'] == digest(SPEC)
    assert task['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert {'audit269','natural_gallery','subword_natural','subword_animals'} <= set(meta['code'])
    for key,value in meta['code'].items():
        assert digest(HERE/(key+'.py')) == value
    gates = task['input']+task['control']+task['measurement']
    for test, actual in zip(gates,meta['observations'],strict=True):
        assert test['group'] == actual['group'] and test['metric'] == actual['metric']
        assert actual['count'] >= test['min_count']
        assert test['op'] == '==' and test['limit'] == actual['value']
    for n,path in [(257,f257),(258,f258),(259,f259),(261,f261),(262,f262),(268,f268)]:
        assert meta[f'f{n}'] == digest(path/'verified.json')
        old = load(path/'verified.json')
        assert old == load(path/'scores.json')
        owner = old['training'] if n == 258 else old
        assert owner['setup'] == digest(path/'setup.json')
        if n != 257:
            assert load(path/'setup.json')['f257'] == meta['f257']
    for name,path in [('Vector',f259/'Vector.pt'), ('Mean',f259/'Mean.pt'),
                      ('Prior',f261/'Vector.pt'), ('Spread',f262/'Spread.pt'),
                      ('Dense',f258/'terminal.pt')]:
        prior = load(path.parent/'verified.json')
        info = prior['training'] if name == 'Dense' else prior['updates'][path.stem]
        assert digest(path) == meta['weights'][name] == info['weights']
    assert meta['f268'] == '784863def2605595acfcc7643540f2cead8935b3f37f6eeb5cbc21ca520493d1'
    assert digest(f268/'review.txt') == meta['panel']['preview']
    assert meta['panel']['strict_lines'] == LINES
    assert digest(f257/'pieces.json') == load(f257/'setup.json')['artifacts']['pieces.json']
    pieces = [bytes.fromhex(h) for h in load(f257/'pieces.json')]
    source = load(f268/'verified.json')['report']
    assert len(source) == 64 and len({r['doc'] for row in source for r in row}) == 512
    with np.load(out/'panel.npz') as data:
        panel = dict(data)
    ids = panel['ids']
    assert ids.shape == (2560,8) and sha256(ids).hexdigest() == meta['panel']['ids']
    np.testing.assert_array_equal(panel['strict'],SUBSETS['strict'])
    np.testing.assert_array_equal(panel['intact'].ravel(),np.arange(512))
    np.testing.assert_array_equal(panel['neutral'].ravel(),np.arange(2048,2560))
    np.testing.assert_array_equal(np.sort(panel['fixed'].ravel()),np.arange(2048))
    for episode,group in enumerate(source):
        for j,row in enumerate(group):
            i = 8*episode+j
            side, label = divmod(j,4)
            assert row['marker'] == VOCAB[j] and row['pos'] == [3,6][(episode+side)%2]
            assert row['ids'] == ids[i].tolist()
            assert b''.join(pieces[k] for k in ids[i]).decode() == row['text']
            changed = panel['fixed'][episode,side,label]
            assert changed[label] == i
            for replacement,idx in enumerate([*changed,2048+i]):
                expected = list(row['ids'])
                token = 'pet' if replacement == 4 else VOCAB[side*4+replacement]
                expected[row['pos']] = pieces.index((' '+token).encode())
                assert ids[idx].tolist() == expected and panel['pos'][idx] == row['pos']
    return panel,pieces


def decoded(ids, pieces):
    labels = np.full(len(ids),-1,dtype='i8')
    for i,row in enumerate(ids):
        try:
            s = b''.join(pieces[k] for k in row).decode().casefold()
        except UnicodeDecodeError:
            continue
        hits = [w for w in re.split(r'\W+',s) if w in VOCAB]
        if len(hits) == 1:
            labels[i] = VOCAB.index(hits[0])%4
    return labels


def messages(raw, name):
    assert all(np.isfinite(a).all() for a in raw.values())
    pred = raw['decoded']
    assert pred.shape == (2560,8) and pred.min() >= 0 and pred.max() < 10000
    assert raw['val_vectors'].shape == (2048,2,256)
    assert raw['vectors'].shape == (2560,2,256)
    values = np.concatenate([raw['vectors'],raw['val_vectors']])
    wire = np.concatenate([raw['wire'],raw['val_wire']])
    assert wire.dtype == np.uint8
    if name == 'Spread':
        assert wire.shape == (4608,3)
        packed = wire.astype('i8') @ [1,256,65536]
        codes = np.column_stack((packed%4096,packed//4096))
        np.testing.assert_array_equal(codes[:len(pred)],raw['codes'])
        _,first,reverse = np.unique(codes.ravel(),return_index=True,return_inverse=True)
        table = values.reshape(-1,256)
        assert np.array_equal(table,table[first[reverse]])
    else:
        assert wire.shape == (4608,1024)
        assert values.astype('<f2').tobytes() == wire.tobytes()
        assert np.array_equal(values,np.frombuffer(wire.tobytes(),dtype='<f2').reshape(values.shape))
    cache = {}
    for msg,row in zip(raw['wire'],pred,strict=True):
        assert cache.setdefault(msg.tobytes(),row.tobytes()) == row.tobytes()
    center = raw['val_vectors'].astype('f8').sum(axis=0)/2048
    np.testing.assert_allclose(raw['center'],center,rtol=0,atol=1e-12)
    return raw['vectors']-center


def interval(episodes, idx, actual):
    assert len(episodes) == 64
    rng = np.random.default_rng(2691)
    halves = []
    for parity in (0,1):
        group = idx[idx%2 == parity]
        sample = group[rng.integers(len(group),size=(5000,len(group)))]
        halves.append(episodes[sample].mean(axis=1))
    bounds = np.percentile((halves[0]+halves[1])/2,[2.5,97.5])
    value = float(episodes[idx].mean())
    assert abs(actual['estimate']-value) <= 1e-11
    np.testing.assert_allclose(actual['ci95'],bounds,atol=1e-11,rtol=0)
    return value,float(bounds[0])


def recount(vectors, records, tags=None):
    """Both searches come from one four-by-four matrix per intact episode."""
    x = vectors[:512].astype('f8').reshape(64,2,4,-1)
    norm = np.linalg.norm(x,axis=-1)
    denom = norm[:,0,:,None]*norm[:,1,None,:]
    dots = x[:,0] @ x[:,1].transpose(0,2,1)
    sim = np.divide(dots,denom,out=np.zeros_like(dots),where=denom>0)
    scores = np.stack((sim,sim.transpose(0,2,1)),axis=1)
    ties = np.abs(scores-scores.max(axis=3,keepdims=True)) <= 1e-9
    winning = ties/ties.sum(axis=3,keepdims=True)
    fractions = winning.diagonal(axis1=2,axis2=3)
    episodes = fractions.mean(axis=(1,2))
    accepted = {}
    for label,idx in SUBSETS.items():
        r = records[label]['intact']
        assert r['strict'] == int((fractions[idx]==1).sum())
        assert r['ties'] == int((ties[idx].sum(axis=3)>1).sum())
        np.testing.assert_allclose(r['episodes'],episodes[idx],atol=1e-11,rtol=0)
        np.testing.assert_allclose(r['classes'],fractions[idx].mean(axis=(0,1)),atol=1e-11,rtol=0)
        val,low = interval(episodes,idx,r)
        left,right = fractions[idx].mean(axis=(0,2))
        np.testing.assert_allclose([r['forward'],r['backward']],[left,right],atol=1e-11,rtol=0)
        ok = bool(val >= .40 and low > .25 and min(left,right) > .25)
        if tags is not None:
            gallery = tags[:512].reshape(64,2,4)[:,::-1]
            readout = gallery[:,:,None,:] == np.arange(4)[None,None,:,None]
            for key, hit in [('decoded',readout),('joint',readout*np.eye(4))]:
                actual = (winning*hit).sum(axis=3).mean(axis=(1,2))
                uniform = hit.mean(axis=(1,2,3))
                assert abs(actual[idx].mean()-r[key]['rate']) < 1e-11
                assert abs(uniform[idx].mean()-r[key]['uniform']) < 1e-11
                _,floor = interval(actual-uniform,idx,r[key]['gain'])
                if key == 'joint':
                    accepted[label] = dict(geometry=ok, positive_joint_gain=floor > 0)
        else:
            assert 'joint' not in r and 'decoded' not in r
    return episodes,accepted


def audit(out, f257, f258, f259, f261, f262, f268):
    saved = load(out/'verified.json')
    assert saved == load(out/'scores.json') and saved['setup'] == digest(out/'setup.json')
    assert saved['raw']['panel'] == digest(out/'panel.npz')
    panel,pieces = inputs(out,f257,f258,f259,f261,f262,f268)
    assert set(saved['arms']) == {'Vector','Mean','Prior','Dense','Spread'}
    for name,arm in saved['arms'].items():
        path = out/(name+'.npz')
        assert digest(path) == saved['raw'][name]
        with np.load(path) as data:
            raw = dict(data)
        if name == 'Dense':
            assert 'message' not in arm
        else:
            x = messages(raw,name)
            tags = decoded(raw['decoded'],pieces)
            results,checks = recount(x,arm['message'],tags)
            if name == 'Vector':
                decision = checks['full']
        controls = dict(input=raw['inputs'].astype('f8').mean(1)-raw['input_center'],
                        context=raw['context']-raw['context_center'],
                        word=raw['inputs'][np.arange(2560),panel['pos']]-raw['input_center'])
        for key,y in controls.items():
            base,_ = recount(y,arm['controls'][key])
            if name != 'Dense':
                for subset,idx in SUBSETS.items():
                    interval(results-base,idx,arm['paired'][key][subset])
        del raw
    assert saved['checks'] == decision
    assert saved['decision'] == ('success' if all(decision.values()) else 'negative')
    print('F269 CPU recount passed',saved['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 8
    audit(*map(Path,sys.argv[1:]))
