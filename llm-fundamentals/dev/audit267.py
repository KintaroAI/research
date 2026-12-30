"""F267 independent CPU recount of primary assignments from the saved feature packets."""
from hashlib import sha256
from itertools import permutations, product
from pathlib import Path
import re
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00255-subword-animals.json'
TEXT = '6b0454cc6477e93f65b1409962a4626f2c6324608bdda117e06fed7760c3817b'
WORDS = ('cat dog rabbit horse kitten puppy bunny pony'.split(),
         'saw hugged saved scared spotted cuddled rescued frightened'.split())
DRAWS = np.random.default_rng(2671).choice(16,size=(5000,16))


def setup_check(out, f257, f258, f259, f261, f262, cache):
    spec, meta = load(SPEC), load(out/'setup.json')
    assert meta['spec_sha256'] == digest(SPEC) and '3090' in meta['device']
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert {'subword_animals','subword_gallery','audit267'} <= set(meta['code'])
    for module, sha in meta['code'].items():
        assert sha == digest(HERE/(module+'.py'))
    gates = spec['input']+spec['control']+spec['measurement']
    for gate, obs in zip(gates,meta['observations'],strict=True):
        assert gate['group'] == obs['group'] and gate['metric'] == obs['metric']
        assert obs['count'] >= gate['min_count'] and gate['op'] == '=='
        assert gate['limit'] == obs['value']
    for n,path in [(257,f257),(258,f258),(259,f259),(261,f261),(262,f262)]:
        assert meta[f'f{n}'] == digest(path/'verified.json')
        prior = load(path/'verified.json')
        assert prior == load(path/'scores.json')
        check = prior['training'] if n == 258 else prior
        assert check['setup'] == digest(path/'setup.json')
        if n != 257:
            assert load(path/'setup.json')['f257'] == meta['f257']
    for name,path in [('Vector',f259/'Vector.pt'), ('Mean',f259/'Mean.pt'),
                      ('Prior',f261/'Vector.pt'), ('Spread',f262/'Spread.pt'),
                      ('Dense',f258/'terminal.pt')]:
        prior = load(path.parent/'verified.json')
        entry = prior['training'] if name == 'Dense' else prior['updates'][path.stem]
        assert digest(path) == meta['weights'][name] == entry['weights']
    base = load(f257/'setup.json')
    assert digest(cache/'train.bin') == meta['panel']['train'] == base['inputs']['train']['sha']
    assert digest(f257/'pieces.json') == base['artifacts']['pieces.json']
    pieces = [bytes.fromhex(s) for s in load(f257/'pieces.json')]
    with np.load(out/'panel.npz') as raw:
        texts, ids = raw['texts'].tolist(), raw['ids']
    assert digest(out/'panel.npz') == load(out/'verified.json')['raw']['panel']
    assert sha256('\n'.join(texts).encode()).hexdigest() == meta['panel']['text'] == TEXT
    assert sha256(ids).hexdigest() == meta['panel']['ids']
    assert ids.shape == (1792,8) and 0 <= ids.min() and ids.max() < 10000
    for text, row in zip(texts,ids,strict=True):
        assert b''.join(pieces[t] for t in row) == text.encode()
    return ids, pieces


def decode(rows, pieces):
    """No position hints. Count complete markers and fail on duplicate words."""
    out = np.full((len(rows),2),-1,dtype='i8')
    for k,row in enumerate(rows):
        try:
            line = b''.join(pieces[t] for t in row).decode().casefold()
        except UnicodeDecodeError:
            continue
        words = re.split(r'\W+',line)
        for j,vocabulary in enumerate(WORDS):
            matches = [vocabulary.index(s)%4 for s in words if s in vocabulary]
            if len(matches) == 1:
                out[k,j] = matches[0]
    return out


def check_packet(raw, ids, name):
    inp, context = raw['inputs'], raw['context']
    assert inp.shape == (1792,8,256) and context.shape == (1792,2,256)
    assert all(np.isfinite(x).all() for x in raw.values())
    _, first, reverse = np.unique(ids.ravel(),return_index=True,return_inverse=True)
    table = inp.reshape(-1,256)
    assert np.array_equal(table,table[first[reverse]])
    if name == 'Dense':
        assert 'vectors' not in raw
        return
    assert raw['decoded'].shape == ids.shape and 0 <= raw['decoded'].min() and raw['decoded'].max() < 10000
    val = raw['val_vectors']
    assert val.shape == (2048,2,256) and raw['vectors'].shape == (1792,2,256)
    np.testing.assert_allclose(np.sum(val.astype('f8'),axis=0)/2048,raw['center'],atol=1e-12,rtol=0)
    assert raw['wire'].dtype == raw['val_wire'].dtype == np.uint8
    wires = np.concatenate([raw['wire'],raw['val_wire']])
    features = np.concatenate([raw['vectors'],val])
    np.testing.assert_allclose(np.linalg.norm(features,axis=-1),1.,atol=.001,rtol=0)
    if name == 'Spread':
        assert wires.shape == (3840,3)
        packed = wires.astype('i8') @ [1,256,65536]
        codes = np.stack([packed & 4095, packed >> 12],axis=1)
        assert np.array_equal(codes[:len(ids)],raw['codes'])
        _, first, reverse = np.unique(codes.ravel(),return_index=True,return_inverse=True)
        rows = features.reshape(-1,256)
        assert np.array_equal(rows,rows[first[reverse]])
    else:
        assert wires.shape == (3840,1024)
        assert features.astype('<f2').tobytes() == wires.tobytes()
        assert np.array_equal(features,np.frombuffer(wires.tobytes(),dtype='<f2').reshape(features.shape))
    seen = {}
    for wire,pred in zip(raw['wire'],raw['decoded'],strict=True):
        assert seen.setdefault(wire.tobytes(),pred.tobytes()) == pred.tobytes()


def groups(axis):
    """Independent construction by A2 and the eligible passive frames."""
    rows = []
    for pair, passive, fwd in product(range(16), (4,5) if axis == 0 else (4,), (True,False)):
        start = pair*96
        left, right = start+16,start+16*passive
        q, g = (left,right) if fwd else (right,left)
        for label, other, different in product(range(4),repeat=3):
            if other == different:
                continue
            stride = (4 if axis == 0 else 1)
            qid = q+label*stride+other*(5-stride)
            candidates = g+np.arange(4)*stride+different*(5-stride)
            rows.append([pair,fwd,qid,label,*candidates])
    return np.asarray(rows,dtype='i8')


def interval(values, entry):
    assert values.shape == (16,)
    ci = np.percentile(values[DRAWS].mean(axis=1),[2.5,97.5])
    np.testing.assert_allclose(ci,entry['ci95'],rtol=0,atol=1e-11)
    assert abs(values.mean()-entry['estimate']) < 1e-11
    return float(values.mean()), float(ci[0])


def recount(x, axis, result, tags=None):
    """Compare scalar query-candidate cosines and aggregate both directions."""
    rows = groups(axis)
    pair, fwd, q, goal = rows[:,:4].T
    fwd = fwd.astype(bool)
    gallery = rows[:,4:]
    x = np.asarray(x,dtype='f8').reshape(len(x),-1)
    strengths = np.linalg.norm(x,axis=1)
    sim = np.zeros(gallery.shape)
    for k, idx in enumerate(gallery.T):
        score = np.sum(x[q]*x[idx],axis=1)
        norm = strengths[q]*strengths[idx]
        np.divide(score,norm,where=norm>0,out=sim[:,k])
    take = np.abs(sim-sim.max(axis=1)[:,None]) <= 1e-9
    width = take.sum(axis=1)
    credit = take[np.arange(len(q)),goal]/width
    frame = result['primary']
    assert frame['n'] == len(q) and frame['strict'] == int((credit==1).sum())
    assert frame['ties'] == int((width>1).sum())
    def means(keep, values=credit):
        return np.array([values[(pair==i)&keep].mean() for i in range(16)])
    scores = means(True)
    np.testing.assert_allclose(scores,result['pairs'],atol=1e-12,rtol=0)
    value, floor = interval(scores,frame)
    good = value >= .4 and floor > .25
    for name, keep in [('primary_forward',fwd), ('primary_backward',~fwd)]:
        reading, _ = interval(means(keep),result[name])
        good &= reading > .25
    for i in range(4):
        interval(means(goal==i),result['classes'][i])
    fractions = take/width[:,None]
    assignments = []
    for permutation in permutations(range(4)):
        order = np.array(permutation)
        correct = np.where(fwd, order[goal], np.argsort(order)[goal])
        assignments.append(fractions[np.arange(len(q)),correct].mean())
    np.testing.assert_allclose(result['mapping']['scores'],assignments,atol=1e-11,rtol=0)
    assert result['mapping']['rank'] == 1+sum(z>value+1e-9 for z in assignments)
    if tags is not None:
        eligible = tags[gallery[np.arange(len(q)),goal],axis] == goal
        assert abs(np.mean(eligible*credit)-frame['joint']) < 1e-11
        assert abs(eligible.mean()/4-frame['uniform']) < 1e-11
        gain = means(True,(credit-.25)*eligible)
        good &= interval(gain,frame['gain'])[1] > 0
    return scores, good


def audit(out, f257, f258, f259, f261, f262, cache):
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    ids, pieces = setup_check(out,f257,f258,f259,f261,f262,cache)
    assert set(result['arms']) == {'Dense','Vector','Mean','Prior','Spread'}
    source = decode(ids[:1536],pieces)
    np.testing.assert_array_equal(source,np.tile(list(product(range(4),repeat=2)),(96,1)))
    verdict = None
    for name, record in result['arms'].items():
        path = out/(name+'.npz')
        assert digest(path) == result['raw'][name]
        with np.load(path) as data:
            raw = dict(data)
        check_packet(raw,ids,name)
        if name != 'Dense':
            tags = decode(raw['decoded'],pieces)
            for axis,kind in enumerate(('animal','action')):
                assert record['direct'][kind] == (tags[:len(source),axis] == source[:,axis]).mean()
        for axis,kind in enumerate(('animal','action')):
            positions = ((4,2),(7,5),(4,2),(6,4),(2,4),(3,5))
            # Read the tested word from its actual frame position, not its class ID.
            offsets = np.tile(np.repeat(np.array(positions)[:,axis]-1,16),16)
            controls = dict(word=raw['inputs'][np.arange(1536),offsets]-raw['input_center'],
                            context=raw['context']-raw['context_center'])
            if name != 'Dense':
                scores, passed = recount(raw['vectors']-raw['center'],axis,
                                         record['message'][kind],tags)
                if name == 'Vector' and axis == 0:
                    verdict = 'success' if passed else 'negative'
            for key,features in controls.items():
                base, _ = recount(features,axis,record[key][kind])
                if name != 'Dense':
                    interval(scores-base,record['gains'][key][kind])
    assert verdict == result['decision']
    print('F267 CPU recount passed',verdict)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 7
    audit(*map(Path,sys.argv[1:]))
