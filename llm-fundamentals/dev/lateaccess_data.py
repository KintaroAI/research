"""F490. Recover only the already priced winners. No reranking with later evidence."""
import numpy as np

from subword_common import HERE, digest, load
from silence_rule import read
from subword_silence import bits

PINS = {
    483: ('silence', 'f5941aec228e26e2c02570e74a02b8ccd1991d93271ba50e4d1b55809cf87ef4'),
    486: ('delayread', '8d85c6d043f9db9c61f6ee8c79c5a2da4792edddac3b0cb526915b954e0eb3e6'),
    488: ('pairread', '3bf38c197b2f93b97cf760e57df47cdcc474a5c50c2633636ac7a8ecbd8ba942'),
}
SCOPES = ('Present', 'Missing')
SIZES = (1024, 65536, 524288)
CUTS = dict(old=24.386007558572985, cut=37.293665293532385)
eq = np.testing.assert_array_equal


def archives(root):
    paths = {}
    for num, (stem, pin) in PINS.items():
        folder = paths[num] = root/f'exp_{num:05d}'/('001_'+stem)
        assert digest(folder/'verified.json') == digest(folder/'scores.json') == pin
        report = load(folder/'verified.json')
        assert report['setup'] == digest(folder/'setup.json')
        saved = load(folder/'setup.json')
        assert all(x['value'] == 0 for x in saved['observations'])
        assert all(digest(HERE/(k+'.py')) == v for k, v in saved['code'].items())
        c = saved['cuts'] if num == 488 else saved
        assert {k:c[k] for k in CUTS} == CUTS
        if num == 488:
            assert saved['sources']['483'] == PINS[483][1]
            for filename, mark in report['raw'].items():
                assert digest(folder/(filename+'.npz')) == mark
        else:
            assert digest(folder/'records.npz') == report['raw']
    return paths


def qualify(recent, candidate, seen, slots, slot, lead, truth, grants, missing):
    n = len(recent)
    assert recent.shape == candidate.shape == (n, 32)
    assert seen.shape == (n, 8, 32) and slots.shape == (n, 8)
    for field in [recent, candidate, seen]:
        assert np.isfinite(field).all() and (field >= 0).all()
    assert np.all(np.diff(np.sort(slots, axis=1), axis=1) > 0)
    cost = seen.sum(-1)
    eq(slots[np.arange(n), cost.argmin(1)], slot)
    eq(np.diff(np.sort(cost, axis=1)[:, :2], axis=1).ravel(), lead)
    for p in ('Soft', 'Selective'):
        soft = p == 'Soft'
        high = lead > CUTS['old' if soft else 'cut']
        eq(high, grants[p+'High'])
        w = np.where(high, .75, .0625 if soft else 0.)
        base = read(recent, candidate, w)
        eq(base['Gain'], grants[p+'Gain'])
    right = slot == truth
    offer = (slots == truth[:, None]).any(axis=1)
    assert (right <= offer).all()
    assert not offer.any() if missing else right.reshape(-1, 768).any(axis=1).all()
    return dict(recent=recent, candidate=candidate, lead=lead, right=right, offer=offer)


def cache(raw, prefix, key, ids):
    codes = raw[prefix+key+'Code']
    i = np.searchsorted(codes, ids)
    eq(codes[i], ids)
    return bits(raw[prefix+key+'Price'][i])


def decoded(raw, group=None, delay=None):
    prefix = '' if group is None else f'{group}G{delay}_'
    truth = raw['Location'] if not prefix else raw[group+'loc']
    origin = np.arange(3072)//768
    eq(truth//1024, origin)
    data = {}
    for j, scope in enumerate(SCOPES):
        p = prefix+scope
        slot = raw[p+'Slot']
        if prefix:
            slots = raw[p+'List']
            labels = raw[group+'labels'][0]
            q = np.arange(3072)*65536
            seen = cache(raw, prefix, 'Observed', q[:, None]+labels[slots])
            candidate = cache(raw, prefix, 'Future', q+labels[slot])
            recent = bits(raw[prefix+'Recent'])
            good = truth == slot
            eq(candidate[good], bits(raw[prefix+'Direct'])[good])
        else:
            slots, seen = raw[p+'IDs'], raw[p+'Seen']
            candidate, recent = raw[p+'Future'], raw['Recent']
        eq(slots//1024, np.broadcast_to((origin ^ j)[:, None], slots.shape))
        grants = {k:raw[p+k] for k in ('SoftHigh','SoftGain','SelectiveHigh','SelectiveGain')}
        data[scope] = qualify(recent, candidate, seen, slots, slot, raw[p+'Gap'], truth, grants, j)
    return data


def pair(folder, size):
    with np.load(folder/'references.npz') as ref:
        recent, known = bits(ref['recent']), bits(ref['known'])
    with np.load(folder/f'n{size}-paired.npz') as z:
        pairs = {k:z[k] for k in z.files if k == 'where' or k.startswith('Pair')}
    banks = []
    for b in (0, 1):
        with np.load(folder/f'n{size}b{b}-Pair.npz') as z:
            banks.append({k:z[k] for k in ('slots','winner','gap','future','observed')})
    out = {}
    for j, scope in enumerate(SCOPES):
        q = np.arange(1536)
        origin = (q//768) ^ j
        chosen = {k:np.stack([b[k] for b in banks])[origin, q] for k in banks[0]}
        truth = pairs['where'][j]
        assert ((truth == -1) if j else ((truth >= 0) & (truth < size))).all()
        slots = chosen['slots']
        assert (slots >= 0).all() and (slots < size).all()
        grants = {k[4:]:v[j] for k,v in pairs.items() if k.startswith('Pair')}
        target = out[scope] = qualify(recent, bits(chosen['future']), bits(chosen['observed']),
                                     slots, chosen['winner'], chosen['gap'], truth, grants, j)
        eq(target['right'], pairs['Pair-hit'][j])
        eq(target['offer'], pairs['Pair-offer'][j])
        eq(known[target['right']], target['candidate'][target['right']])
    return out


def inputs(root):
    folders = archives(root)
    with np.load(folders[483]/'records.npz') as z:
        cases = {'F476':decoded(z)}
    assert cases['F476']['Present']['right'].sum() == 1969
    for size, count in zip(SIZES, (614, 406, 222), strict=True):
        sample = cases[f'Pair{size}'] = pair(folders[488], size)
        assert sample['Present']['right'].sum() == count
    with np.load(folders[486]/'records.npz') as z:
        for panel in '01':
            for gap in (0, 32, 96):
                cases[f'P{panel}G{gap}'] = decoded(z, panel, gap)
    for case in cases.values():
        eq(case['Present']['recent'], case['Missing']['recent'])
    return cases
