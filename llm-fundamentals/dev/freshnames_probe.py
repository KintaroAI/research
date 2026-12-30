"""F413. Same policies and comparisons as F400/F407 on the disjoint paired panel."""
import numpy as np
import backtrack_probe as walk
import fallback_probe as frozen

SIZE, N = walk.SIZE, 192
eq = np.testing.assert_array_equal


def schedule():
    rng = np.random.default_rng(4132)
    coins = rng.integers(2, size=N)
    start = rng.permutation(SIZE//64)[:N]*64+rng.integers(2, 62, size=N)
    home = start[:, None]+np.arange(3)
    empty = np.ones(SIZE, bool)
    empty[home.ravel()] = False
    filler = rng.permutation(np.flatnonzero(empty))
    address = rng.permutation(SIZE)
    sample = rng.permuted(filler[:3*N].reshape(N, 3), axis=1)
    return dict(coins=coins, home=home, address=address, filler=filler, sample=sample)


def placement(layout, text, bg, swap):
    x = np.empty((SIZE+2, 64), dtype='<u2')
    spell = layout['coins'] ^ swap
    x[layout['home']] = text[np.arange(N), spell, :192].reshape(N, 3, 64)
    x[layout['filler']] = bg[:-2]
    x[-2:] = bg[-2:]
    return x


def intervention(bank, path, text, home):
    """Hold selection fixed. The edit can affect the prediction only through visible text."""
    long = np.repeat(bank[path][:, None], 2, axis=1)
    for j in range(3):
        row, col = np.where(path == home[:, j, None])
        long[row, :, col] = text[row, :, j*64:j*64+64]
    return np.concatenate((long.reshape(len(text), 2, -1), text[:, :, -96:]), axis=2)


def verdict(retained, recent, recovered, older, delta, lower):
    if older < 8 or recent == 0:
        return 'inconclusive'
    if retained*116 < 111*recent or recovered*2 < older or delta < .05:
        return 'negative'
    return 'success' if lower > 0 else 'inconclusive'


def score(a):
    pred = frozen.reads({'400': a})
    wins = {k[4:]: frozen.win(v) for k, v in pred.items()}
    position = a['cue']//64
    recent = frozen.win(a['Recent'])
    earlier = wins['Tree-Walk-96-Soft-fixed'] & (position < 2)
    target = a['home'][np.arange(N), position]
    rng = np.random.default_rng(4133)
    ix = np.column_stack([rng.choice(np.flatnonzero(position == j), size=(5000, N//3))
                          for j in (0, 1, 2)])

    def groups(v):
        return [int(v[position == i].sum()) for i in (2, 1, 0)]

    def paired(u, v, old=False):
        diff = u.astype(int)-v
        use = position < (2 if old else 3)
        samples = ix[:, :128] if old else ix
        return dict(mean=float(diff[use].mean()),
                    ci=np.quantile(diff[samples].mean(1), [.025, .975]).tolist(),
                    gains=groups((u & ~v) & use), losses=groups((~u & v) & use))

    controls = {k: groups(frozen.win(a[k])) for k in ('Recent', 'Suffix', 'Full', 'Located')}
    result, tests = {}, {}
    for name in frozen.SEARCHES:
        loc = a[name+'AnchorTime']
        ok = a[name+'Accept'][0]
        row = result[name] = dict(changed=groups(loc[0] != loc[1]), accepted=groups(ok),
                                  covered=groups((a[name+'Top'][0] == target[:, None]).any(1)),
                                  padded=[int((v < 2).sum()) for v in loc],
                                  slots=[groups(loc[0] == a['home'][:, j]) for j in (2, 1, 0)])
        for form in frozen.MODES:
            reached = (a[name+form+'Path'][0] == target[:, None]).any(1)
            row[form] = dict(reached=groups(reached))
            for length in frozen.LENS:
                scores = row[form][length] = {}
                for policy in frozen.POLICIES:
                    tag = frozen.key(name, form, length, policy)
                    summary = scores[policy] = dict(positions=frozen.cost('400', form, length, ok, policy))
                    for routing in frozen.ROUTES:
                        w = wins[tag+'-'+routing]
                        summary[routing] = dict(wins=groups(w), retained=int((w & recent).sum()),
                                                recovered=groups(w & earlier))
                        if routing == 'fixed':
                            assert not (w & ~reached & ((position < 2) | (length == '96'))).any()
                            summary['accepted_wins'] = groups(w & ok)
        w = wins[name+'-Walk-160-Soft-fixed']
        net = paired(w, recent)
        keep = int((w & recent).sum())
        again = int((w & earlier).sum())
        status = verdict(keep, recent.sum(), again, earlier.sum(), net['mean'], net['ci'][0])
        older = {k: paired(w, wins[name+'-'+k+'-160-Soft-fixed'], True) for k in ('Anchor', 'Unrelated')}
        tests[name] = dict(retained=keep, recovered=again, decision=status, net=net,
                           longer=paired(w, wins[name+'-Walk-96-Soft-fixed']), older=older)
    contrast = paired(wins['Tree-Walk-160-Soft-fixed'], wins['Rare-Walk-160-Soft-fixed'])
    return dict(controls=controls, old=groups(earlier), result=result, tests=tests,
                tree_vs_rare=contrast, decision=tests['Tree']['decision'])


def controls():
    frozen.controls()
    layout = schedule()
    home = layout['home']
    eq(np.sort(np.r_[home.ravel(), layout['filler']]), np.arange(SIZE))
    assert len(np.unique(home[:, 0]//64)) == N
    bg = np.zeros((24002, 64), dtype='<u2')
    text = np.ones((N, 2, 288), dtype='<u2')
    idx = np.arange(N)
    j = idx % 3
    text[idx, 1, j*64] = 2
    x = placement(layout, text, bg, 0)
    y = placement(layout, text, bg, 1)
    eq((x[home] != y[home]).sum((1, 2)), np.ones(N))
    paths = walk.paths(home[:, 2], layout['sample'])
    eq(intervention(x, paths['Walk'], text, home), text)
    for k in ('Anchor', 'Unrelated'):
        values = intervention(x, paths[k], text, home)
        eq((values[:, 0] != values[:, 1]).sum(1), j == 2)
    assert verdict(111, 116, 4, 8, .05, .001) == 'success'
    assert verdict(111, 116, 4, 8, .05, 0.) == 'inconclusive'
    assert verdict(111, 116, 4, 7, .05, .001) == 'inconclusive'
    assert verdict(0, 0, 4, 8, .05, .001) == 'inconclusive'
    assert verdict(110, 116, 4, 8, .05, .001) == 'negative'
    assert verdict(111, 116, 3, 8, .05, .001) == 'negative'
    assert verdict(111, 116, 4, 8, .0499, .001) == 'negative'
    return 7
