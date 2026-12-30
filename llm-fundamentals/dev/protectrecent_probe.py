"""F404. Keep 160 recent subwords available to both views of each edited story."""
import numpy as np
import backtrack_probe as prior

COUNT, SIZE = prior.COUNT, prior.SIZE
ROWS = np.arange(COUNT)
eq = np.testing.assert_array_equal
win = prior.win
SEARCH = prior.SEARCH
MODES = ('Anchor', 'Walk', 'Unrelated')


def schedule(original):
    # Keep the exact same addresses. Retired third records become additional fillers.
    return dict(home=original['home'][:, :2], coins=original['coins'],
                filler=np.r_[original['filler'], original['home'][:, 2]],
                address=original['address'], sample=original['sample'])


def placement(config, pairs, bg, swap):
    spell = config['coins'] ^ swap
    text = pairs[ROWS, spell]
    bank = np.empty((SIZE+2, 64), dtype='<u2')
    bank[config['filler']] = bg[:-2]
    bank[config['home']] = text[:, :128].reshape(COUNT, 2, 64)
    bank[-2:] = bg[-2:]
    return bank, text[:, 128:224].copy()


def paths(times, sample):
    # Use the first unrelated draw unless it is also the chosen record.
    alt = np.where(sample[:, 0] == times, sample[:, 1], sample[:, 0])
    return dict(Anchor=times[:, None], Walk=times[:, None]+[-1, 0],
                Unrelated=np.column_stack((alt, times)))


def intervention(addresses, bank, pairs, home):
    """Only at evaluation time, show both versions with addresses held constant."""
    prefix = np.repeat(bank[addresses][:, None], 2, axis=1)
    for k in range(2):
        row, slot = np.where(addresses == home[:, k, None])
        prefix[row, :, slot] = pairs[row, :, 64*k:64*(k+1)]
    return np.concatenate((prefix.reshape(COUNT, 2, -1), pairs[:, :, 128:]), axis=2)


def visibility(addresses, home, group):
    # Near cues are never indexed. A hit here requires an actual older record.
    old = group < 2
    hit = np.zeros(COUNT, bool)
    hit[old] = (addresses[old] == home[ROWS[old], group[old], None]).any(1)
    return hit


def scores(a, name, form, rule, live):
    """Both versions share the first decision unless live routing is requested."""
    index = (a['coins'][:, None] ^ np.arange(2)) if live else np.zeros((COUNT, 2), int)
    take = index, ROWS[:, None]
    ok = a[name+'Accept'][take][:, :, None]
    long = a[name+form][*take, np.arange(2)]
    if rule == 'Force':
        return long
    if rule == 'Hard':
        return np.where(ok, long, a['Recent'])
    assert rule == 'Soft'
    p = np.where(ok, .75, .0625)
    return np.logaddexp2(long + np.log2(p), a['Recent'] + np.log2(1-p))


def interval(diff, group, bands=(0, 1, 2)):
    rng = np.random.default_rng(4042)
    ix = np.column_stack([rng.choice(np.flatnonzero(group == j), size=(5000, 128))
                          for j in bands])
    return dict(mean=float(diff[np.isin(group, bands)].mean()),
                ci=np.quantile(diff[ix].mean(1), [.025, .975]).tolist())


def decision(keep, again, net, low):
    if keep < 111 or again < 23 or net < .05:
        return 'negative'
    return 'success' if low > 0 else 'inconclusive'


def positions(form, n):
    # Logical reader positions per first-route decision, omitting index overhead.
    query = 2*(95+127+159) + 63+95
    size = 224 if form == 'Anchor' else 288
    return dict(Force=query+size, Hard=query+160+(size-160)*n/COUNT, Soft=query+size+160)


def describe(a):
    group = a['cue']//64
    near = group == 2

    def counts(x):
        return [int(x[group == j].sum()) for j in (2, 1, 0)]

    result = {k: counts(win(a[k])) for k in ('Recent', 'Located', 'Full', 'Suffix')}
    recent, earlier = win(a['Recent']), a['OldTreeWalk']
    sought = earlier & ~recent
    assert counts(recent) == [116, 0, 0] and counts(sought) == [0, 24, 22]
    result['F400'] = counts(earlier)
    tests, soft = {}, {}
    for name in SEARCH:
        t, ok = a[name+'AnchorTime'], a[name+'Accept']
        row = result[name] = dict(changed=counts(t[0] != t[1]), accepted=counts(ok[0]),
                                  changed_gate=counts(ok[0] != ok[1]),
                                  padded=[int((v == 0).sum()) for v in t],
                                  slots=[counts(t[0] == a['home'][:, j]) for j in (1, 0)],
                                  available=counts(visibility(a[name+'Top'][0], a['home'], group)))
        hit = {}
        for form in MODES:
            addr = a[name+form+'Path'][0]
            found = visibility(addr, a['home'], group)
            out = row[form] = dict(found=counts(found), found_prior=counts(found & sought),
                                   positions=positions(form, int(ok[0].sum())))
            for rule in prior.READERS:
                tag = out[rule] = {}
                for live, key in [(False, 'fixed'), (True, 'live')]:
                    logp = scores(a, name, form, rule, live)
                    w = win(logp)
                    tag[key] = dict(wins=counts(w), retained=int((w & recent).sum()),
                                    recovered=counts(w & sought))
                    if not live:
                        assert not (w & ~(found | near)).any()
                        if rule == 'Soft':
                            hit[form] = w
                            tag['accepted'] = counts(w & ok[0])
        soft[name] = w = hit['Walk']
        net = interval(w.astype(int) - recent, group)
        keep, again = int((w & recent).sum()), int((w & sought).sum())
        changes = {k: interval(w.astype(int) - hit[k], group, (0, 1))
                   for k in ('Anchor', 'Unrelated')}
        tests[name] = dict(retained=keep, recovered=again, net=net, older=changes,
                           decision=decision(keep, again, net['mean'], net['ci'][0]))
    diff = interval(soft['Tree'].astype(int) - soft['Rare'], group)
    return dict(result=result, tests=tests, tree_vs_rare=diff, decision=tests['Tree']['decision'])


def controls():
    cfg = schedule(prior.schedule())
    home = cfg['home']
    eq(np.sort(np.r_[home.ravel(), cfg['filler']]), np.arange(SIZE))
    q = np.ones((COUNT, 2, 288), dtype='<u2')
    group = ROWS % 3
    q[ROWS, 1, group*64] = 2
    bg = np.zeros((len(cfg['filler'])+2, 64), dtype='<u2')
    x, u = placement(cfg, q, bg, 0)
    y, v = placement(cfg, q, bg, 1)
    eq((u != v).sum(1), group == 2)
    eq((x[home] != y[home]).sum((1, 2)), group < 2)
    for mode, addr in paths(home[:, 1], cfg['sample']).items():
        text = intervention(addr, x, q, home)
        if mode == 'Walk':
            eq(addr, home)
            eq(text, q)
        else:
            eq((text[:, 0] != text[:, 1]).sum(1), group != 0)
        eq(visibility(addr, home, group), (group < 2) & ((mode == 'Walk') | (group == 1)))
    first = paths(np.zeros(COUNT, int), cfg['sample'])
    eq(first['Walk'][0], [-1, 0])
    assert decision(111, 23, .05, .001) == 'success'
    assert decision(111, 23, .05, 0.) == 'inconclusive'
    assert decision(110, 23, .05, .001) == 'negative'
    assert decision(111, 22, .05, .001) == 'negative'
    assert decision(111, 23, .049, .001) == 'negative'
    assert not win(np.zeros((1, 2, 2)))[0]
