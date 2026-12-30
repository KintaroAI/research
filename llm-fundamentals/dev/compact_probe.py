"""F304. Score search and detail from the same selected compact record."""
import numpy as np

import bridge_probe as bridge
import neighbor_probe as animal
import synopsis_gallery as gallery

MAPS = ('Raw', *bridge.FITS)
STORY = (*MAPS, 'QueryFP16')
REFERENCES = ('Mean', 'Trigram', 'Words', 'Aligned', 'Frequency', 'FixedNext', 'FixedSynopsis', 'FixedShift')


def accuracy(ids, read, pos=None):
    """Greedy text from the record at its actual address, and from a wrong one."""
    assert ids.shape == read.shape and ids.ndim == 2 and len(ids) % 2 == 0
    assert np.all((read >= 0) & (read < 10000))
    ok = ids == read
    result = dict(token=float(ok.mean()), leaf=float(ok.reshape(-1, 8).all(1).mean()),
                  exact=float(ok.all(1).mean()), donor=float((np.roll(read, len(ids)//2, 0) == ids).mean()),
                  positions=ok.mean(0).tolist())
    if pos is not None:
        marker = ok[np.arange(len(ok)), pos]
        result.update(marker=float(marker.mean()),
                      other=float((ok.sum()-marker.sum())/(15*len(marker))))
    return result


def interval(x):
    """The input already averages equally many decisions per whole gallery."""
    assert x.ndim == 1
    return dict(estimate=float(x.mean()), episodes=x.tolist(),
                ci95=np.quantile(x[gallery.draws(len(x))].mean(1), [.025, .975]).tolist())


def joint(votes, truth, fractions, width):
    """Per-episode share of correctly addressed AND restored target IDs."""
    assert truth.shape == votes.shape[:2] == fractions.shape
    assert votes.shape[2] == 4 and width in (2, 4)
    vote = np.take_along_axis(votes, truth[..., None], 2)[..., 0]
    restored = np.take_along_axis(fractions, truth, axis=1)
    available = restored.mean(1)
    score = (vote * restored).mean(1)
    return dict(returned=interval(score), uniform=float(available.mean()/width),
                gain=interval(score-available/width))


def returns(choices, labels, ids, read):
    """Keep 64-ID forward destinations and 16-ID reverse destinations separate."""
    t = labels['truth']
    a = (read['pp'].reshape(ids['passage'].shape) == ids['passage']).mean(2)
    b = (read['qp'].reshape(ids['query'].shape) == ids['query']).mean(2)
    result = {}
    for key, width in [('four', 4), ('two', 2)]:
        if key+'_votes' not in choices:
            continue
        v = choices[key+'_votes']
        result[key] = dict(forward=joint(v[:, 0], t, a, width),
                           backward=joint(v[:, 1], t.argsort(1), b, width))
    return result


def comparisons(views, old, lexical, gains, prior_gains):
    """Every estimate is new arm minus comparator. Inputs in original episode order."""
    paired, detail = {}, {}
    for split in bridge.SPLITS:
        scores = {k:v['key'] for k, v in views[split].items()}
        scores.update({'Mean'+k:v['key'] for k, v in old[split].items()})
        scores['Trigram'] = lexical[split]['trigram']
        paired[split] = {m:{k:gallery.paired(scores[m], v) for k, v in scores.items() if m != k}
                         for m in ('Synopsis', 'Next')}
        def rows(r, kind, d):
            return np.asarray(r[kind][d]['returned']['episodes'])
        detail[split] = {}
        for kind in gains[split]['Synopsis']:
            by_dir = detail[split][kind] = {}
            for d in ('forward', 'backward'):
                x = rows(gains[split]['Synopsis'], kind, d)
                refs = dict(MeanSynopsis=prior_gains[split], Raw=gains[split]['Raw'],
                            Shift=gains[split]['Shift'], QueryFP16=gains[split]['QueryFP16'])
                by_dir[d] = {k:interval(x-rows(v, kind, d)) for k, v in refs.items()}
    return paired, detail


def decision(views, paired, fidelity, gains):
    arm = views['hard']['Synopsis']['key']['two']
    def beats(k, margin=0.):
        return paired['hard']['Synopsis'][k]['two']['ci95'][0] > margin
    passage = fidelity['hard']['passage']
    spread = [s for k in ('Raw', 'Synopsis') for s in views['hard'][k]['spread'].values()]
    gates = dict(rate=arm['estimate'] >= .55, lower=arm['ci95'][0] > .5,
                 directions=min(arm['forward'], arm['backward']) > .5,
                 raw=beats('Raw'), shift=beats('Shift'), spread=not any(s['collapsed'] for s in spread),
                 direct=passage['token'] >= .8, donor=passage['token'] >= passage['donor']+.30,
                 joint=gains['hard']['Synopsis']['two']['forward']['gain']['ci95'][0] > 0)
    strict = arm['estimate'] > .60 and gates['directions'] and beats('Trigram') and beats('MeanRaw')
    return dict(checks=gates, retained=beats('MeanSynopsis', -.05), lexical_target=strict,
                decision='success' if all(gates.values()) else 'negative')


def marker(scores, restored):
    """Credit for the actual animal of the true opposite-side destination only."""
    ok = restored.reshape(-1, 2, 4)[:, ::-1]
    w = animal.vote(scores).diagonal(axis1=2, axis2=3)
    assert w.shape == ok.shape
    return dict(joint=animal.interval(w*ok), uniform=float(ok.mean()/4),
                gain=animal.interval((w-.25)*ok))


def transfer(views, references):
    refs = {k:v['full']['intact'] for k, v in views.items()}
    refs.update({k:references[k]['full']['intact'] for k in REFERENCES})
    paired, checks = {}, {}
    for k in ('Next', 'Synopsis'):
        p = paired[k] = {name:animal.delta(refs[k], r) for name, r in refs.items() if k != name}
        result = views[k]['full']
        row = result['intact']
        checks[k] = dict(rate=row['estimate'] >= .40, lower=row['ci95'][0] > .25,
                         directions=min(row['directions']) > .25, orientations=min(row['orientations']) > .25,
                         pool=result['pool']['p5']['estimate'] > .25,
                         spread=not (views[k]['spread']['collapsed'] or views['Raw']['spread']['collapsed']),
                         neutral=result['over_neutral']['ci95'][0] > 0,
                         marker=views[k]['marker']['gain']['ci95'][0] > 0,
                         **{r:p[r]['ci95'][0] > 0 for r in ('Shift', 'Mean', 'Trigram')})
    return dict(checks=checks, paired=paired, views=views,
                decision='success' if all(checks['Next'].values()) else 'negative')
