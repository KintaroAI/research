"""F263. NumPy scoring and audit of complete binary unpacking from saved bytes."""
from hashlib import sha256
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00251-subword-recursion.json'
ARMS = ('Mean', 'Vector')
TESTS = ('clean', 'shuffle', 'first', 'second')
THRESHOLDS = (98, 90, 75, 50)


def _vectors(wire):
    assert wire.dtype == np.uint8 and wire.ndim == 2 and wire.shape[1] == 1024
    x = np.ascontiguousarray(wire).view('<f2').astype(np.float64)
    assert np.isfinite(x).all()
    return x


def children(predicted, actual):
    """Each predicted child independently picks the closer of two true children.

    One comparison uses the concatenation of the child's two 256-wide slots.
    Adjacent rows are left and right children of the same immediate parent.
    """
    assert predicted.shape == actual.shape and len(actual) % 2 == 0
    got, target = _vectors(predicted), _vectors(actual)
    def unit(x):
        scale = np.sqrt(np.einsum('ij,ij->i', x, x))
        assert (scale > 0).all()
        x /= scale[:,None]
    unit(got)
    unit(target)
    own = np.einsum('ij,ij->i', got, target)
    other = np.einsum('ij,ij->i', got, target[np.arange(len(target)) ^ 1])
    ties = int(np.count_nonzero(own == other))
    matches = int(np.count_nonzero(own > other))
    return dict(cosine=float(own.mean()), swapped=float(other.mean()),
                match=(matches+.5*ties)/len(target), ties=ties, n=len(target))


def _oracle():
    """Only the second slot distinguishes the two siblings."""
    x = np.zeros((2,2,256), dtype='<f2')
    x[:,0,0] = 1
    x[0,1,1] = 1
    x[1,1,2] = 1
    wire = x.view('u1').reshape(2,1024)
    original = children(wire, wire)
    assert original['match'] == 1 and abs(original['cosine']-1.) < 1e-12
    assert abs(original['swapped']-.5) < 1e-12
    assert children(wire[::-1], wire)['match'] == 0
    tied = children(wire, np.repeat(wire[:1],2,axis=0))
    assert tied['ties'] == 2 and tied['match'] == .5


def measure(raw):
    """Return rates over all subtrees at each root depth, with no donor rescoring."""
    ids, pred, loss = raw['ids'], raw['pred'], raw['loss']
    n = len(ids)
    assert n and ids.shape == (n, 64) and pred.shape == loss.shape == (4, 4, n, 64)
    for x in (ids, pred):
        assert np.issubdtype(x.dtype, np.integer) and x.min() >= 0 and x.max() < 10000
    assert np.isfinite(loss).all() and (loss >= 0).all()
    levels, descent = [], {}
    for depth in range(4):
        size = 8 << depth
        wire = raw[f'wire{depth}']
        assert wire.dtype == np.uint8 and wire.shape == (n*(8 >> depth), 1024)
        level = {}
        for j, name in enumerate(TESTS):
            hits = pred[depth,j] == ids
            level[name] = dict(bits=float(np.mean(loss[depth,j], dtype=np.float64)),
                               acc=float(hits.mean()),
                               exact=float(hits.reshape(-1,size).all(axis=1).mean()),
                               leaves=float(hits.reshape(-1,8).all(axis=1).mean()))
        levels.append(level)
        for child in range(depth):
            key = f'{depth}{child}'
            descent[key] = children(raw['down'+key], raw[f'wire{child}'])
    return dict(levels=levels, descent=descent)


def decision(arms):
    assert set(arms) == set(ARMS)
    def passes(arm):
        assert len(arm['levels']) == 4
        for level, minimum in zip(arm['levels'], THRESHOLDS, strict=True):
            acc = level['clean']['acc']
            if acc < minimum/100 or acc-level['shuffle']['acc'] < .30-1e-12:
                return False
        return True
    return 'success' if any(passes(arm) for arm in arms.values()) else 'negative'


def _setup(out, f257, f259):
    meta = load(out/'setup.json')
    spec = load(SPEC)
    assert digest(SPEC) == meta['spec_sha256']
    assert spec['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    assert '4090' in meta['device']
    for name, value in meta['code'].items():
        assert digest(HERE/(name+'.py')) == value
    rules = spec['input']+spec['control']+spec['measurement']
    for test, fact in zip(rules, meta['observations'], strict=True):
        assert test['group'] == fact['group'] and test['metric'] == fact['metric']
        assert fact['count'] >= test['min_count'] and test['op'] == '=='
        assert test['limit'] == fact['value']
    for key, path in [('f257',f257), ('f259',f259)]:
        assert meta[key] == digest(path/'verified.json')
        result = load(path/'verified.json')
        assert result == load(path/'scores.json') and result['setup'] == digest(path/'setup.json')
    source, prior = load(f257/'verified.json'), load(f259/'verified.json')
    old = load(f259/'setup.json')
    assert source['decision'] == 'success' and old['f257'] == meta['f257']
    for module in ('subword_codec', 'subword_model'):
        assert old['code'][module] == meta['code'][module]
    for key, info in source['splits'].items():
        path = f257/(key+'.bin')
        assert path.stat().st_size == 2*info['tokens'] and digest(path) == info['sha']
    for name in ARMS:
        state = prior['updates'][name]
        assert state['steps'] == 10000 and state['weights'] == digest(f259/(name+'.pt'))
        path = f259/(name+'.npz')
        assert state['raw'] == digest(path)
        with np.load(path) as data:
            leaf = np.mean(data['pred'][0,:256] == data['ids'][:256])
        assert leaf == meta['initial'][name] and leaf > .98
    length = source['splits']['train']['tokens']
    draws = np.random.default_rng(2631).integers(0, length-63, size=30000*32)
    assert sha256(draws).hexdigest() == meta['starts']
    return length


def _schedule(out, name, info, length):
    for key, ext in [('weights','.pt'), ('raw','.npz'), ('log','-updates.npz')]:
        assert digest(out/(name+ext)) == info[key]
    steps, history = info['steps'], info['history']
    assert steps in (10000, 30000) and 0 < info['seconds'] <= 4200
    points = (0, 500, 2000, 5000, 10000, 20000, 30000)
    assert set(history) == {str(i) for i in points if i <= steps}
    for rows in history.values():
        assert len(rows) == 4
        for row in rows:
            assert 0 <= row['acc'] <= 1 and 0 <= row['shuffle'] <= 1
    a, b = history['5000'], history['10000']
    stop = (all(h[1]['acc']-h[1]['shuffle'] < .10 for h in (a,b)) or
            all(h[0]['acc'] < .80 for h in (a,b)))
    assert stop == (steps == 10000)
    with np.load(out/(name+'-updates.npz')) as f:
        starts, rates, log = f['starts'], f['rates'], f['log']
    draws = np.random.default_rng(2631).integers(0, length-63, size=steps*32)
    np.testing.assert_array_equal(starts, draws.reshape(-1,32))
    assert starts.dtype == np.int64 and rates.dtype == np.float32
    def rate(i):
        if i <= 1000:
            return .00025*i/1000
        return .000025+.0001125*(1+math.cos(math.pi*(i-1000)/29000))
    wanted = np.array([rate(i) for i in range(1,steps+1)], dtype=np.float32)
    np.testing.assert_array_equal(rates, wanted)
    assert log.shape == (steps,7) and np.isfinite(log).all()
    assert (log[:,:6] >= 0).all() and log[:,6].min() >= -.002 and log[:,6].max() <= 2.002
    np.testing.assert_allclose(log[:,0], log[:,2:6].mean(1)+.5*log[:,6], rtol=1e-6, atol=1e-6)


def _edges(raw, descent):
    """Recompute the full two-by-two sibling score matrix using unscaled dot products."""
    for name, wire in raw.items():
        if name.startswith(('wire', 'down')):
            slots = _vectors(wire).reshape(-1,256)
            np.testing.assert_allclose(np.linalg.norm(slots, axis=1), 1., rtol=0, atol=.001)
    for key, item in descent.items():
        left = _vectors(raw['down'+key]).reshape(-1,2,512)
        right = _vectors(raw['wire'+key[1]]).reshape(-1,2,512)
        dots = left @ right.transpose(0,2,1)
        scales = np.linalg.norm(left,axis=-1)[:,:,None]*np.linalg.norm(right,axis=-1)[:,None,:]
        matrix = dots/scales
        correct = matrix.diagonal(axis1=1,axis2=2)
        swapped = matrix[:,:,::-1].diagonal(axis1=1,axis2=2)
        assert abs(float(correct.mean())-item['cosine']) < 1e-12
        assert abs(float(swapped.mean())-item['swapped']) < 1e-12
        assert item['n'] == correct.size
        ties = int((correct == swapped).sum())
        assert item['ties'] == ties
        two_points = 2*int((correct > swapped).sum())+ties
        assert two_points == 2*correct.size*item['match']


def _recount(raw, levels):
    """Rebuild donor positions and count exact recoveries by first reducing into leaves."""
    pred, bits, ids = raw['pred'], raw['loss'], raw['ids']
    assert pred.dtype == np.uint16 and bits.dtype == np.float64
    assert (bits[pred != ids] >= .99999999).all()
    passed = True
    for depth, item in enumerate(levels):
        answers = pred[depth].reshape(4,-1, 8 << depth)
        wire = raw[f'wire{depth}']
        split = len(wire)//2
        assert np.array_equal(answers[1,:split],answers[0,split:])
        assert np.array_equal(answers[1,split:],answers[0,:split])
        # Check consistency for every reappearance of a complete or mixed payload.
        seen = {}
        for i, row in enumerate(wire):
            own, donor = row.tobytes(), wire[i-split].tobytes()
            messages = (own, donor, donor[:512]+own[512:], own[:512]+donor[512:])
            for k, msg in enumerate(messages):
                decoded = answers[k,i].tobytes()
                assert seen.setdefault(msg, decoded) == decoded
        totals = []
        for k, condition in enumerate(TESTS):
            result = item[condition]
            incorrect = (ids != pred[depth,k]).reshape(-1,8).sum(axis=1)
            hits = ids.size-int(incorrect.sum())
            totals.append(hits)
            assert result['acc'] == hits/ids.size
            assert result['leaves'] == incorrect.tolist().count(0)/len(incorrect)
            counts = np.add.reduceat(incorrect, np.arange(0,len(incorrect),2**depth))
            assert result['exact'] == counts.tolist().count(0)/len(counts)
            assert abs(math.fsum(bits[depth,k].flat)/ids.size-result['bits']) < 1e-10
        passed &= 100*totals[0] >= (98,90,75,50)[depth]*ids.size
        passed &= 10*(totals[0]-totals[1]) >= 3*ids.size
    return passed


def audit(out, f257, f259):
    _oracle()
    train_length = _setup(out, f257, f259)
    result = load(out/'verified.json')
    assert result == load(out/'scores.json') and result['setup'] == digest(out/'setup.json')
    agreement = load(out/'agreement.json')
    assert set(agreement) == set(result['arms']) == set(result['updates']) == set(ARMS)
    assert all(0 <= value <= 1e-5 for value in agreement.values())
    text = np.fromfile(f257/'report.bin', dtype='<u2')
    ids = np.stack([text[i:i+64] for i in range(0,2048*768,768)])
    qualified = {}
    for name in ARMS:
        _schedule(out, name, result['updates'][name], train_length)
        with np.load(out/(name+'.npz')) as data:
            raw = dict(data)
        assert raw['ids'].dtype == np.int64
        np.testing.assert_array_equal(raw['ids'], ids)
        item = measure(raw)
        assert item == result['arms'][name], name
        _edges(raw, item['descent'])
        qualified[name] = _recount(raw, item['levels'])
        del raw
    verdict = 'success' if any(qualified.values()) else 'negative'
    assert result['decision'] == decision(result['arms']) == verdict
    print('F263 CPU recount passed', verdict, qualified)


if __name__ == '__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
