"""F421. Compare matched retrieval and read budgets on strict name edits."""
import numpy as np

import fallback_probe as previous
import twotrees_index as tree

PANELS = ('400', '413')
MODES = ('Walk', 'Filler')


def chronological(keys, address):
    # A physical lookup index points back to the original arrival time.
    # Sort the *stored* keys by this time then put all leaves in physical coordinates.
    inverse = np.argsort(address).astype('i4')
    np.testing.assert_array_equal(address[inverse], np.arange(tree.SIZE))
    layout, summary = tree.build(keys[inverse], 'Time', 0)
    return inverse[layout], summary


def costs(name):
    record = tree.bytes_per_bank(name)
    # The two extra rows pad walks from the first two records. One original
    # address map takes any selected physical row back to the time axis.
    mapping = tree.SIZE * 4
    padding = 2 * 64 * 2
    assert previous.cost('400', 'Walk', '160', np.zeros(1, dtype=bool), 'Soft') == 1368
    return dict(store=record['total'] + mapping + padding,
                node=1022, record=192, pricing=920, recent=160, walk=288, logical=1368)


def classify(effect, retention, shuffle=None):
    if retention < .95 or effect['mean'] < (.05 if shuffle is None else .03):
        return 'negative'
    if shuffle is not None and shuffle['mean'] <= 0:
        return 'negative'
    if effect['ci'][0] <= 0 or (shuffle is not None and shuffle['ci'][0] <= 0):
        return 'inconclusive'
    return 'success'


def summarize(x):
    group = x['cue']//64
    n = len(group)
    recent = previous.win(x['Recent'])
    assert not recent[group < 2].any()
    target = x['home'][np.arange(n), group]
    out = {}

    def count(flags):
        return [int(flags[group == i].sum()) for i in (2, 1, 0)]

    for name in tree.ARMS:
        k = name+'-'
        entry = out[name] = {}
        visits = x[k+'leaf']
        open_ids = x['address'][visits]
        entry['duplicates'] = int((np.diff(np.sort(visits), axis=1) == 0).sum())
        entry['visited'] = count((open_ids == target[:, None]).any(1))
        entry['priced'] = count((x[k+'top'] == target[:, None]).any(1))
        chosen = x[k+'time']
        entry['anchor'] = count(chosen == target)
        entry['sameStory'] = count((x['home'] == chosen[:, None]).any(1))
        entry['accepted'] = count(x[k+'accepted'])
        entry['padded'] = int((chosen < 2).sum())
        for m in MODES:
            found = (x[k+m+'Path'] == target[:, None]).any(1)
            wins = previous.win(x[k+m])
            assert not (wins & ~found & (group < 2)).any()
            entry[m] = dict(found=count(found), wins=count(wins), retained=int((wins & recent).sum()))
    return dict(controls={key: count(previous.win(x[key])) for key in ('Suffix', 'Recent', 'Full', 'Located')},
                methods=out)


def evaluate(panels):
    reports = {p: summarize(panels[p]) for p in PANELS}
    fields = ['cue', 'Recent'] + [k+'-'+m for k in tree.ARMS for m in MODES]
    data = {k: np.concatenate([panels[p][k] for p in PANELS]) for k in fields}
    # Older pairs are sampled within each distance in each panel.
    rng = np.random.default_rng(4211)
    groups = []
    origin = 0
    for p in PANELS:
        band = panels[p]['cue']//64
        for j in (0, 1):
            rows = np.flatnonzero(band == j) + origin
            assert len(rows) == (128 if p == '400' else 64)
            groups.append(rng.choice(rows, (5000, len(rows))))
        origin += len(band)
    assert origin == 576
    draw = np.column_stack(groups)
    assert draw.shape == (5000, 384)
    recent = previous.win(data['Recent'])
    assert recent.sum() == 175
    wins = {name+'-'+m: previous.win(data[name+'-'+m]) for name in tree.ARMS for m in MODES}
    keep = {name: int((w & recent).sum()) for name, w in wins.items()}

    def difference(a, b):
        u, v = wins[a], wins[b]
        delta = u.astype('f8') - v
        old = delta[data['cue'] < 128]
        return dict(mean=float(old.mean()), ci=np.quantile(delta[draw].mean(1), [.025, .975]).tolist(),
                    gained=int((old > 0).sum()), lost=int((old < 0).sum()))

    effects = {name+'-Filler': difference(name+'-Walk', name+'-Filler') for name in tree.ARMS}
    for a, b in (('Dual', 'Grouped'), ('Dual', 'Shuffle'), ('Grouped', 'Time'), ('Dual', 'Time')):
        effects[a+'-'+b] = difference(a+'-Walk', b+'-Walk')
    main = classify(effects['Dual-Grouped'], keep['Dual-Walk']/175, effects['Dual-Shuffle'])
    secondary = classify(effects['Grouped-Filler'], keep['Grouped-Walk']/175)
    return dict(panels=reports, retained=keep, wins={k: int(v.sum()) for k,v in wins.items()},
                effects=effects, costs={k: costs(k) for k in tree.ARMS},
                decision=main, secondary=secondary)
