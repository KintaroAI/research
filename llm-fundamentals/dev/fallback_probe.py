"""F407. Cross two frozen long views with both short contexts on the same edited stories."""
import numpy as np

SOURCES = ('400', '404')
LENS = {'96': 'Suffix', '160': 'Recent'}
SEARCHES = ('Tree', 'Rare')
MODES = ('Anchor', 'Walk', 'Unrelated')
POLICIES = ('Force', 'Hard', 'Soft')
ROUTES = ('fixed', 'live')
N = 384
eq = np.testing.assert_array_equal


def win(logp):
    assert logp.shape[1:] == (2, 2) and np.isfinite(logp).all()
    return (logp[:, 0, 0] > logp[:, 0, 1]) & (logp[:, 1, 1] > logp[:, 1, 0])


def route(a, name, form, routing):
    """Choose the archived read and decision for each spelling, before any mixture."""
    if routing == 'fixed':
        return a[name+form][0], np.repeat(a[name+'Accept'][0, :, None], 2, axis=1)
    assert routing == 'live'
    flip = a['coins'][:, None] ^ np.arange(2)
    row = np.arange(len(flip))[:, None]
    return a[name+form][flip, row, np.arange(2)], a[name+'Accept'][flip, row]


def combine(long, short, ok, policy):
    assert long.shape == short.shape == (*ok.shape, 2)
    if policy == 'Force':
        return long
    if policy == 'Hard':
        return np.where(ok[:, :, None], long, short)
    assert policy == 'Soft'
    p = np.where(ok, .75, .0625)[:, :, None]
    return np.logaddexp2(long+np.log2(p), short+np.log2(1-p))


def cost(source, form, length, accepted, policy):
    width = (160 if source == '400' else 224) if form == 'Anchor' else 288
    if policy == 'Force':
        return 920+width
    if policy == 'Hard':
        return 920+float(np.where(accepted, width, int(length)).mean())
    return 920+width+int(length)


def verdict(retain, recover, net, low):
    if retain < 111 or recover < 23 or net < .05:
        return 'negative'
    return 'success' if low > 0 else 'inconclusive'


def key(*parts):
    return '-'.join(parts)


def reads(data, original=False):
    pred = {}
    for source, a in data.items():
        for name in SEARCHES:
            for form in MODES:
                for r in ROUTES:
                    long, ok = route(a, name, form, r)
                    for length, fallback in LENS.items():
                        if original and (source == '400') != (length == '96'):
                            continue
                        for policy in POLICIES:
                            y = combine(long, a[fallback], ok, policy)
                            pred[key(source, name, form, length, policy, r)] = y
    return pred


class Counts:
    def __init__(self, data):
        self.group = data['400']['cue']//64
        self.recent = win(data['400']['Recent'])
        self.older = data['404']['OldTreeWalk'] & (self.group < 2)
        rng = np.random.default_rng(4042)
        self.sample = np.column_stack([rng.choice(np.flatnonzero(self.group == j), size=(5000, 128))
                                      for j in range(3)])
        eq(self.bands(self.older), [0, 24, 22])
        eq(self.bands(self.recent), [116, 0, 0])

    def bands(self, v):
        return [int(v[self.group == j].sum()) for j in (2, 1, 0)]

    def summary(self, v):
        return dict(wins=self.bands(v), retained=int((v & self.recent).sum()),
                    recovered=self.bands(v & self.older), losses=int((self.recent & ~v).sum()),
                    gains=self.bands(v & ~self.recent))

    def paired(self, left, right, older=False):
        d = left.astype(int)-right
        ids = self.sample[:, :256] if older else self.sample
        pick = self.group < (2 if older else 3)
        return dict(mean=float(d[pick].mean()), ci=np.quantile(d[ids].mean(1), [.025, .975]).tolist(),
                    gains=self.bands((left & ~right) & pick), losses=self.bands((right & ~left) & pick))


def report(data, pred):
    c = Counts(data)
    rows, tests, contrasts = {}, {}, {}
    fixed = {}
    for source, a in data.items():
        for name in SEARCHES:
            accept = a[name+'Accept'][0]
            for form in MODES:
                for length in LENS:
                    tag = key(source, name, form, length)
                    row = rows[tag] = dict(accepted=c.bands(accept))
                    for policy in POLICIES:
                        s = row[policy] = dict(positions=cost(source, form, length, accept, policy))
                        for r in ROUTES:
                            w = win(pred[key(tag, policy, r)])
                            s[r] = c.summary(w)
                            if r == 'fixed' and policy == 'Soft':
                                fixed[source, name, form, length] = w
                                s['accepted_wins'] = c.bands(w & accept)
                                s['declined_wins'] = c.bands(w & ~accept)
            for length in LENS:
                w = fixed[source, name, 'Walk', length]
                status = c.summary(w)
                net = c.paired(w, c.recent)
                result = verdict(status['retained'], sum(status['recovered']), net['mean'], net['ci'][0])
                effects = {k: c.paired(w, fixed[source, name, k, length], True)
                           for k in ('Anchor', 'Unrelated')}
                tests[key(source, name, length)] = dict(**status, net=net, older=effects, decision=result)
            contrasts[key('LongerShort', source, name)] = c.paired(fixed[source, name, 'Walk', '160'],
                                                                   fixed[source, name, 'Walk', '96'])
        for length in LENS:
            contrasts[key('TreeMinusRare', source, length)] = c.paired(fixed[source, 'Tree', 'Walk', length],
                                                                      fixed[source, 'Rare', 'Walk', length])
    for name in SEARCHES:
        for length in LENS:
            contrasts[key('OriginalMinusProtected', name, length)] = c.paired(fixed['400', name, 'Walk', length],
                                                                             fixed['404', name, 'Walk', length])
    return dict(result=rows, tests=tests, contrasts=contrasts, decision=tests['400-Tree-160']['decision'])


def controls():
    long = np.array([[[-1., -4.], [-4., -1.]], [[-4., -1.], [-1., -4.]]])
    short = long[:, ::-1]
    ok = np.array([[True, False], [False, True]])
    eq(combine(long, short, ok, 'Force'), long)
    eq(combine(long, short, ok, 'Hard'), np.array([[[-1., -4.], [-1., -4.]], [[-1., -4.], [-1., -4.]]]))
    w = (1+11*ok)[:, :, None]
    np.testing.assert_allclose(np.exp2(combine(long, short, ok, 'Soft')),
                               (w*np.exp2(long)+(16-w)*np.exp2(short))/16)
    a = dict(coins=np.arange(2), TreeWalk=np.array([long, short]), TreeAccept=ok)
    eq(route(a, 'Tree', 'Walk', 'fixed')[0], long)
    live, gates = route(a, 'Tree', 'Walk', 'live')
    eq(gates, [[True, False], [True, False]])
    eq(live, np.repeat(long[0, :1][None], 2, axis=0).repeat(2, axis=1))
    eq(win(live), [False, False])
    eq(win(long), [True, False])
    eq(win(np.zeros_like(long)), [False, False])
    for source in SOURCES:
        for length in LENS:
            assert cost(source, 'Walk', length, ok, 'Soft') == 1208+int(length)
            assert cost(source, 'Walk', length, ok, 'Force') == 1208
    assert verdict(111, 23, .05, .001) == 'success'
    assert verdict(111, 23, .05, 0.) == 'inconclusive'
    for values in [(110, 23, .05), (111, 22, .05), (111, 23, .049)]:
        assert verdict(*values, .001) == 'negative'
    return 5
