"""F416. Separate availability, coverage, selection and useful prediction on paired waves."""
import numpy as np

from twotrees_index import ARMS, bytes_per_bank
from streambank_plan import GAPS, gaps, visibility
from hedge_probe import positions


def paired(frame, rotation, meta, choices, reads):
    """Called only after all predictions have been scored."""
    n = len(meta)
    labels, yes, no = visibility(frame, n)
    query = frame['query'].ravel()[yes]
    assert np.array_equal(query, frame['query'].ravel()[no])
    rows = dict(story=query, gap=gaps(meta, rotation)[query], delay=meta[query, 2],
                age=frame['bank'].shape[1] - 1 - labels[yes])
    for name in ARMS:
        v = choices[name]
        hit = (v['ranked'][:, :2] == labels[:, None]).any(1)
        correct = v['winner'] == labels
        assert not hit[no].any() and not (correct & ~hit).any()
        use = v['accepted']
        trials = (reads['suffix'] - reads[name+'-mix']).mean(1)
        offered = (v['leaf'][yes] == labels[yes, None])
        paths = offered.any(1)
        assert not (hit[yes] & ~paths).any()
        detail = dict(offered=paths, covered=hit[yes], won=correct[yes],
                      right=(use & correct)[yes], wrong=(use & ~correct)[yes], opened=use[no],
                      present=trials[yes], missing=trials[no])
        if len(ARMS[name]) == 2:
            a, b = offered.reshape(len(yes), 2, 96).any(2).T
            detail.update(first=a, second=b, uniqueSecond=b & ~a,
                          fromSecond=b & ~a & hit[yes], wonSecond=b & ~a & correct[yes])
        rows.update({name+'-'+k: x for k, x in detail.items()})
    return rows


def order(batches):
    assert len(batches) == 18
    values = {k: np.concatenate([b[k] for b in batches]) for k in sorted(batches[0])}
    seq = np.lexsort((values['story'], values['gap']))
    table = {k: v[seq].reshape(3, 3840) for k, v in values.items()}
    np.testing.assert_array_equal(table['story'], np.tile(np.arange(3840), (3, 1)))
    np.testing.assert_array_equal(table['gap'], np.repeat(GAPS, 3840).reshape(3, 3840))
    for tag in ('age', 'delay'):
        np.testing.assert_array_equal(table[tag], np.tile(table[tag][0], (3, 1)))
    for delay in (0, 2):
        assert ((table['delay'] == delay).sum(1) == 1920).all()
    return table


def check(effects, material=True):
    present, missing = effects['present'], effects['missing']
    if (present['estimate'] < .001 if material else present['estimate'] <= 0) or missing['estimate'] <= -.001:
        return 'negative'
    if present['ci95'][0] <= 0 or missing['ci95'][0] <= -.001:
        return 'inconclusive'
    return 'success'


def verdict(results):
    return next(k for k in ('negative', 'inconclusive', 'success') if k in results)


def summarize(a, duplicate):
    def group(mask):
        out = {}
        for name in ARMS:
            row = {}
            for field, v in a.items():
                if not field.startswith(name+'-'):
                    continue
                col = v[mask]
                key = field.split('-')[1]
                row[key] = int(col.sum()) if v.dtype == bool else float(col.mean())
            out[name] = row
        return out

    # 3,840 resampling units. This preserves correlation across rotations,
    # both bank assignments and all methods for each story.
    rng = np.random.default_rng(4162)
    counts = np.stack([np.bincount(rng.integers(3840, size=3840), minlength=3840)
                       for _ in range(5000)]).astype('f8')

    def interval(x):
        story = x.mean(0)
        assert story.shape == (3840,) and np.isfinite(x).all()
        est = counts @ story / len(story)
        return dict(estimate=float(story.mean()), ci95=np.quantile(est, [.025, .975]).tolist())

    comparisons = {}
    for first, second in [('Dual', 'Grouped'), ('Dual', 'Shuffle'), ('Grouped', 'Time'), ('Dual', 'Time')]:
        contrast = {}
        for k in ['present', 'missing', 'offered', 'covered', 'won']:
            u = a[first+'-'+k]
            v = a[second+'-'+k]
            stat = interval(u.astype('f8') - v)
            if u.dtype == bool:
                stat.update(added=int((u & ~v).sum()), lost=int((v & ~u).sum()))
            contrast[k] = stat
        comparisons[first+'-'+second] = contrast
    main = verdict([check(comparisons['Dual-Grouped']), check(comparisons['Dual-Shuffle'], False)])
    secondary = check(comparisons['Grouped-Time'])
    use = np.ones(23040, bool)
    return dict(decision=main, secondary=secondary, effects=comparisons,
                methods=group(np.ones_like(a['gap'], bool)),
                gaps={str(k): group(a['gap'] == k) for k in GAPS},
                delay={str(k): group(a['delay'] == k) for k in (0, 2)},
                duplicates=duplicate, positions=positions(use, 'Soft'),
                costs={k: bytes_per_bank(k) for k in ARMS})
