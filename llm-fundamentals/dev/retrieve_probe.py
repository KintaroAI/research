"""F301. Independent-history rankings, interventions, effects and reader budget."""
from hashlib import sha256

import numpy as np

TEXT, PAIRS = 2048, 512
TOTAL = TEXT + 2*PAIRS
KEYS = ('Both', 'Next', 'Synopsis', 'Mean')
BUDGETS = (1, 2, 4)
SELECTORS = (*KEYS, 'Trigram', 'Recent', 'Fixed', 'Random')
DETAILS = ('Exact', 'Read')


def parts(history):
    """Disjoint copies. Never pass continuations or labels to the selector."""
    assert history.shape[1] == 544
    return history[:, :512].reshape(-1, 8, 64).copy(), history[:, -16:].copy()


def text_hash(x):
    return np.frombuffer(sha256(np.ascontiguousarray(x, dtype='<u2')).digest(), dtype='u1')


def trigram(p, q, pieces):
    def bag(row):
        s = b''.join(pieces[i] for i in row).decode('utf-8', 'replace').casefold()
        return {s[i:i+3] for i in range(len(s)-2)}
    scores = np.empty((len(q), 8))
    for i, query in enumerate(q):
        x = bag(query)
        for j, row in enumerate(p[i]):
            y = bag(row)
            scores[i, j] = len(x & y) / max(len(x | y), 1)
    return scores


def vectors(w):
    assert w.dtype == np.uint8 and w.ndim == 2 and w.shape[1] == 1024
    a = np.ascontiguousarray(w).view('<f2').astype('f8')
    assert np.isfinite(a).all() and np.max(abs(np.linalg.norm(a.reshape(-1, 256), axis=1)-1)) < .001
    return a


def similarity(qwire, pwire, qval, pval):
    """Field-specific centers fixed on the original validation split."""
    def normalize(w, v):
        x = vectors(w) - vectors(v).mean(0)
        norm = np.linalg.norm(x, axis=1, keepdims=True)
        assert norm.min() > 0
        return x / norm
    q = normalize(qwire, qval)
    y = np.empty((len(q), 8))
    assert len(pwire) == 8*len(q)
    for i in range(0, len(q), 256):
        p = normalize(pwire[8*i:8*(i+256)], pval).reshape(-1, 8, 512)
        y[i:i+256] = (q[i:i+256, None] * p).sum(-1)
    return y


def assign(seed, n=TEXT, pairs=PAIRS):
    rng = np.random.default_rng(seed)
    x = rng.permuted(np.tile(np.arange(8), (n+pairs, 1)), axis=1)
    return np.concatenate([x[:n], np.repeat(x[n:], 2, axis=0)])


def order(scores, priority):
    assert np.isfinite(scores).all() and scores.shape == priority.shape
    return np.lexsort((priority, -scores), axis=1)


def rank(scores):
    """Only scores and precommitted randomness. Every order is nested."""
    priority, random = assign(3012), assign(3011)
    ranks = {k:order(scores[k], priority)[None] for k in (*KEYS, 'Trigram')}
    ranks['Random'] = np.stack([np.roll(random, -j, axis=1) for j in range(8)])
    for k, seq in [('Fixed', [5, 4, 6, 3, 7, 2, 1, 0]), ('Recent', np.arange(8)[::-1])]:
        ranks[k] = np.tile(seq, (1, TOTAL, 1))
    for r in ranks.values():
        assert np.all(np.sort(r, axis=2) == np.arange(8))
    return dict(priority=priority, **{k:v.astype('u1') for k, v in ranks.items()})


def located(cues):
    """Labelled name diagnostic. Never used in the other selectors."""
    addresses = np.repeat(cues // 64, 2)
    return np.argsort(-(np.arange(8) + 8*(np.arange(8) == addresses[:, None])), axis=1)[None]


def scenarios(ranks, cues):
    for k, name, detail in [(0, 'Tail', 'Exact'), (8, 'Full', 'Exact'), (8, 'ReadAll', 'Read')]:
        yield name, np.sort(ranks['Recent'][:, :, :k], axis=2), detail
    for selector in (*SELECTORS, 'Located'):
        orders = located(cues) if selector == 'Located' else ranks[selector]
        for k in BUDGETS:
            addresses = np.sort(orders[:, :, :k], axis=2)
            for detail in DETAILS:
                yield f'{selector}{k}{detail}', addresses, detail


def assemble(blocks, tail, addresses):
    """Never pass the query bytes or an answer into the detail payload."""
    n, k = addresses.shape
    assert blocks.shape == (n, 8, 64) and tail.shape == (n, 32)
    assert np.all(addresses[:, 1:] > addresses[:, :-1])
    body = blocks[np.arange(n)[:, None], addresses].reshape(n, k*64)
    return np.concatenate([body, tail], axis=1)


def crossed(addresses):
    """Keep the actual payload, borrow the selected SET from the other version."""
    return addresses[np.arange(len(addresses)) ^ 1]


def rate(k):
    """At the two endpoints no query or index is needed. Count caches and fetches separately."""
    assert k in (0, 1, 2, 4, 8)
    query = 1024 if k in BUDGETS else 0
    archive = 8 if k else 0
    return dict(positions=32+64*k, exact_bytes=56+112*k, read_bytes=56+1024*k,
                keys_scanned=8*query, query=query, both_exact_cache=56+archive*(query+112),
                both_read_cache=56+archive*(query+1024), root_fetch=1024*k)


def opening(source, predicted, cues):
    """Measure fidelity of each block and changes elsewhere inside a renamed block."""
    same = source == predicted
    renamed = predicted[TEXT:].reshape(PAIRS, 2, 512)
    changed = renamed[:, 0] != renamed[:, 1]
    affected = np.arange(512)//64 == cues[:, None]//64
    assert not (changed & ~affected).any()
    rest = changed & (np.arange(512) != cues[:, None])
    copied = same[TEXT:].reshape(PAIRS, 2, 512)[np.arange(PAIRS), :, cues]
    def quality(a):
        return dict(token=float(a.mean()), block=float(a.all(-1).mean()),
                    slots=a.mean((0, 2)).tolist())
    summary = dict(text=quality(same[:TEXT]), names=quality(same[TEXT:]),
                   cue_each=copied.mean(0).tolist(), cue_both=int(copied.all(1).sum()),
                   extra_changes=int(rest.sum()), pairs_with_extra=int(rest.any(1).sum()),
                   lost_difference=int((~changed.any(1)).sum()))
    return summary, copied


def interventions(names, cross):
    """Rows are [view, pair, actual history, candidate]. A history keeps its content."""
    def odds(y):
        return y[..., 0]-y[..., 1]
    a, b = odds(names).transpose(2, 0, 1)
    ba, ab = odds(cross).transpose(2, 0, 1)
    address = ((a-ba)+(ab-b))/4
    content = ((a-ab)+(ba-b))/4
    influence = (a-b)/2
    np.testing.assert_allclose(address+content, influence, rtol=0, atol=1e-12)
    return (a > 0) & (b < 0), influence, address, content


def record(output, selected, targets, cues, true_cue, full):
    """All random views are averaged within the original case before inference."""
    views, n, k = selected.shape
    choices = selected[:, -2*PAIRS:].reshape(views, PAIRS, 2, k)
    hit = (choices == (cues//64)[None, :, None, None]).any(-1)
    both = hit.all(-1)
    switched = (choices[:, :, 0] != choices[:, :, 1]).any(-1)
    assert np.array_equal(switched, hit[..., 0] ^ hit[..., 1])
    same_cue = (hit & true_cue[None]).all(-1)
    wins, influence, address, content = interventions(output['names'], output['cross'])
    assert np.all(address[~switched] == 0) and np.all(influence[~hit.any(-1)] == 0)
    clean = wins & same_cue & ~switched
    preserved = clean & full[None]
    def describe(mask):
        def count(x):
            return float(x[:, mask].sum()/views)
        return dict(n=int(mask.sum()), full=int(full[mask].sum()), paired=count(wins),
                    retained=count(wins & full[None]), copied_retained=count(preserved),
                    cue_both=count(both), switched=count(switched))
    pos = {str(j):describe(cues//64 == j) for j in range(8)}
    macro = {key:float(np.mean([r[key]/r['n'] for r in pos.values() if r['n']]))
             for key in ('paired', 'cue_both', 'retained', 'copied_retained', 'switched')}
    groups = {g:describe((np.arange(PAIRS) >= i) & (np.arange(PAIRS) < j))
              for g, i, j in [('medium', 0, 128), ('far', 128, 256), ('transfer', 256, 512)]}
    stats = describe(np.ones(PAIRS, dtype=bool))
    def freq(x):
        return (np.bincount(x.ravel(), minlength=8)/np.prod(x.shape[:2])).tolist()
    stats.update(k=k, views=views, by_block=pos, macro=macro, groups=groups,
                 retained_fraction=stats['retained']/stats['full'],
                 copied_fraction=stats['copied_retained']/stats['full'],
                 cue_each=hit.mean((0, 1)).tolist(), copied_both=float(same_cue.sum()/views),
                 paired_copied=float(clean.sum()/views), new=float((wins & ~full).sum()/views),
                 paired_switched=float((wins & switched).sum()/views),
                 reversed=float(((output['names'][..., 0, 0] < output['names'][..., 0, 1]) &
                                 (output['names'][..., 1, 1] < output['names'][..., 1, 0])).sum()/views),
                 name_frequency=freq(selected[:, -2*PAIRS:]),
                 median=float(np.median(influence.mean(0))), mean=float(influence.mean()),
                 addressing=float(address.mean()), content=float(content.mean()),
                 absolute_addressing=float(np.abs(address).mean()))
    outcomes = dict(names=wins.mean(0), cue_both=both.mean(0), copied_retained=preserved.mean(0))
    if n == TOTAL:
        assert output['cost'].shape == output['pred'].shape == (views, TEXT, 32)
        stats.update(bits=float(output['cost'].mean()), first=float(output['cost'][:, :, 0].mean()),
                     accuracy=float((output['pred'] == targets).mean()),
                     text_frequency=freq(selected[:, :TEXT]))
        outcomes['bits'] = -output['cost'].mean((0, 2))
    return stats, outcomes


def bootstrap(differences):
    """Share F293 draws across metrics, in bounded memory."""
    matrix = np.column_stack(list(differences.values()))
    n, width = matrix.shape
    rng = np.random.default_rng(2931)
    estimates = np.empty((5000, width))
    for i in range(0, 5000, 200):
        drawn = rng.integers(n, size=(200, n))
        counts = np.bincount((drawn+np.arange(200)[:, None]*n).ravel(), minlength=n*200)
        estimates[i:i+200] = (counts.reshape(200, n) @ matrix)/n
    bounds = np.quantile(estimates, [.025, .975], axis=0)
    return {key:dict(estimate=float(v.mean()), ci95=bounds[:, j].tolist())
            for j, (key, v) in enumerate(differences.items())}


def contrasts(outcomes):
    tables, diffs = {}, {TEXT:{}, PAIRS:{}}
    for k in BUDGETS:
        for detail in DETAILS:
            arm = f'Both{k}{detail}'
            names = ['Tail', 'Full', 'ReadAll', f'Recent{k}Exact', f'Both{k}Exact', f'Both{k}Read']
            names += [f'{x}{k}{detail}' for x in (*SELECTORS, 'Located')]
            tables[arm] = {}
            for ref in dict.fromkeys(names):
                if ref == arm:
                    continue
                tables[arm][ref] = {}
                for key, value in outcomes[ref].items():
                    diffs[len(value)][arm, ref, key] = outcomes[arm][key]-value
    for group in diffs.values():
        for (arm, ref, key), values in bootstrap(group).items():
            tables[arm][ref][key] = values
    return tables


def verdicts(stats, paired):
    full = stats['Full']
    gap = stats['Tail']['bits']-full['bits']
    assert gap > 0 and full['paired'] >= PAIRS/2
    assert stats['Tail']['paired'] == 0 and stats['Tail']['mean'] == 0
    checks = {}
    for k in BUDGETS:
        for detail in DETAILS:
            arm = f'Both{k}{detail}'
            def better(field, ref):
                return paired[arm][ref][field]['ci95'][0] > 0
            refs = [f'Random{k}{detail}', f'Recent{k}{detail}', f'Recent{k}Exact']
            natural = (stats['Tail']['bits']-stats[arm]['bits'] >= .5*gap and
                       all(better('bits', r) for r in ['Tail', *refs]))
            recall = (stats[arm]['copied_retained']*2 >= full['paired'] and
                      all(better('names', r) for r in refs))
            stronger = recall and all(better(key, f'Fixed{k}{detail}') for key in ('names', 'cue_both'))
            checks[arm] = dict(cost=natural, recall=recall, beyond_fixed=stronger,
                               decision='success' if natural and recall else 'negative')
    return dict(verdicts=checks, decision=checks['Both2Read']['decision'])
