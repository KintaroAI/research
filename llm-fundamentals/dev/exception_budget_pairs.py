"""F205. Synthetic two-key retrieval under balanced paired value changes."""
import numpy as np

import exception_budget as a
import exception_budget_verify as check

MODES = ('clustered', 'spread', 'distractors')
LAYOUTS = 16
QUESTIONS = np.zeros((4,64))
for _i in range(4):
    QUESTIONS[_i,2*_i:2*_i+2] = 8.


def fixture(layout, mode):
    """Four two-channel questions about an old binary root, two recent packets."""
    assert mode in MODES
    rng = np.random.default_rng([205,layout])
    x = rng.standard_normal((4352,2,64), dtype=np.float32)*np.float32(.01)
    x[:,1,:8] = 0.
    groups = rng.permutation(8)
    offsets = np.stack([rng.choice(512,2,replace=False) for _ in range(8)])
    signs = rng.choice([-1,1], size=8)
    for i in range(8):
        g = int(groups[i if mode == 'spread' else i//2])
        p = g*512+offsets[g,i%2]
        x[p,0] = 0.
        x[p,0,i] = 20.
        x[p,1,i] = signs[i]
    if mode == 'distractors':
        for i in range(8):
            g = int(groups[4+i//2])
            p = g*512+offsets[g,i%2]
            x[p,0] = 0.
            x[p,0,8+i] = 25.
    return x, signs


def dense(x):
    logits = QUESTIONS @ x[:,0].T / 8.
    p = np.exp(logits-logits.max(1,keepdims=True))
    return (p/p.sum(1,keepdims=True)) @ x[:,1]


def paired(y, signs):
    """All four requested signs, both channels in both worlds, above threshold."""
    assert y.shape == (2,4,64)
    aligned = y * np.array([1.,-1.])[:,None,None]
    return np.array([np.all(aligned[:,i,2*i:2*i+2]*signs[2*i:2*i+2] > .4)
                     for i in range(4)])


def controls():
    correct, damaged = [], []
    for mode in MODES:
        x, signs = fixture(105,mode)
        positive, negative = [], []
        for _ in range(2):
            positive.append(dense(x))
            altered = x.copy()
            altered[:,1,:8:2] = 0.
            negative.append(dense(altered))
            x[:,1,:8] *= -1
        correct.append(int(paired(np.stack(positive),signs).sum()))
        damaged.append(int(paired(np.stack(negative),signs).sum()))
    return min(correct), max(damaged)


def collect(count=LAYOUTS, first=1):
    y = {arm:np.empty((len(MODES),count,2,4,64)) for arm in ('Dense',)+a.ARMS}
    for m, mode in enumerate(MODES):
        for i in range(count):
            x, _ = fixture(first+i,mode)
            for k in range(2):
                y['Dense'][m,i,k] = dense(x)
                for arm in a.ARMS:
                    r = a.Reader(arm,i)
                    for block in x.reshape(-1,128,2,64):
                        r.arrive(block)
                    for j,q in enumerate(QUESTIONS):
                        y[arm][m,i,k,j] = r.read(q)
                x[:,1,:8] *= -1
    return y


def assess(data, verify=False, count=LAYOUTS, first=1):
    scores = {arm:{} for arm in ('Dense',)+a.ARMS}
    assert set(data) == set(scores)
    err = 0.
    for m,mode in enumerate(MODES):
        hits = {arm:0 for arm in scores}
        for i in range(count):
            x,signs = fixture(first+i,mode)
            for arm, y in data.items():
                assert y.shape == (len(MODES),count,2,4,64) and np.isfinite(y[m,i]).all()
                hits[arm] += int(paired(y[m,i],signs).sum())
            if verify:
                recalc = {arm:0 for arm in scores}
                for k in range(2):
                    raw = check.Static(x,i)
                    for j, q in enumerate(QUESTIONS):
                        for arm in scores:
                            expected = (check.weighted(raw.x,q)[0] if arm == 'Dense' else
                                        raw.answer(arm,34,q)[0])
                            err = max(err,float(abs(expected-data[arm][m,i,k,j]).max()))
                            if min(expected[l]*signs[l]*(-1)**k for l in (2*j,2*j+1)) <= .4:
                                recalc[arm] |= 1 << j
                    raw.root.cache_clear()
                    x[:,1,:8] *= -1
                for arm in recalc:
                    flag = 4-recalc[arm].bit_count()
                    assert flag == int(paired(data[arm][m,i],signs).sum())
        assert hits['Dense'] == 4*count
        for arm in scores:
            scores[arm][mode] = hits[arm]
    assert err <= 1e-10
    return scores,err
