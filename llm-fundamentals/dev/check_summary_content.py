"""F160 CPU review. Audit held identities, row pairing and scores from block sums."""
import math
from pathlib import Path
import sys

import numpy as np

from crossed_graph import digest, write
import summary_content as study

ORDER = ('intact', 'erased', 'donor')
PAIRS = ((2, 0), (1, 0), (2, 1))
POSITIONS = (0, 256, 512, 1024, 2048, 4096, 8192)


def paired(diff):
    """One delta per corresponding 8192-byte target chunk. Two sensitivity views."""
    assert diff.shape == (1024,) and np.isfinite(diff).all()
    report = diff.reshape(128, 8).mean(1)
    donors = np.random.default_rng(160).permutation(64)
    grouped = diff.reshape(16, 64).mean(0)[donors.argsort()]

    def interval(groups, seed):
        rng = np.random.default_rng(seed)
        samples = rng.integers(len(groups), size=(2000, len(groups)))
        return np.percentile(groups[samples].mean(1), [2.5, 97.5]).tolist()

    return dict(bpb=float(diff.mean()), report_ci95=interval(report, 146), donor_ci95=interval(grouped, 160))


def decision(long):
    assert len(long) == 2
    content, generic = [], []
    for row in long:
        contrast = row['donor_minus_intact']
        intervals = [contrast[k] for k in ('report_ci95', 'donor_ci95')]
        content.append(contrast['bpb'] >= .005 and all(lo > 0 for lo, _ in intervals))
        generic.append(row['erased_minus_intact']['bpb'] >= .005 and
                       all(-.001 <= lo <= hi <= .001 for lo, hi in intervals))
    return ('matched content' if all(content) else 'generic summaries sufficient here'
            if all(generic) else 'inconclusive')


def score(nats, hits, ids, width):
    # Expand the first 64 donor chunks into byte offsets, independently of the runner.
    rows = 8388608//width
    assert width in (2048, 8192)
    assert ids.shape == (rows,) and ids.dtype == np.int64
    donors = np.random.default_rng(160).permutation(64)
    offset = np.arange(rows)*width
    donor_start = donors[(offset//8192) % 64]*8192 + offset % 8192
    assert np.array_equal(ids*width, donor_start)
    assert np.array_equal(np.bincount(ids), np.full(524288//width, 16))
    assert nats.shape == hits.shape == (3, 65536, 2)
    assert nats.dtype == np.float64 and hits.dtype == np.uint8
    assert np.isfinite(nats).all() and nats.min() >= 0 and (hits <= [16, 112]).all()
    bits = nats.reshape(3, rows, width//128, 2)/math.log(2)
    correct = hits.reshape(bits.shape)
    for data in (bits, correct):
        assert (data[:, :, :2] == data[0:1, :, :2]).all()

    def group(loss, found, count):
        assert count > 0
        stats = {arm: dict(bpb=float(loss[i].sum()/count), accuracy=float(found[i].sum()/count))
                 for i, arm in enumerate(ORDER)}
        return dict(count=count, conditions=stats,
                    donor_minus_intact=stats['donor']['bpb']-stats['intact']['bpb'])

    edges = {name: group(bits[..., i], correct[..., i], 65536*size)
             for i, (name, size) in enumerate((('first16', 16), ('rest', 112)))}
    positions = {}
    for start, stop in zip(POSITIONS, POSITIONS[1:]):
        if stop <= width:
            blocks = slice(start//128, stop//128)
            positions[f'{start}-{stop-1}'] = group(bits[:, :, blocks], correct[:, :, blocks], rows*(stop-start))
    assert sum(s['count'] for s in edges.values()) == sum(s['count'] for s in positions.values()) == 8388608
    chunks = bits.reshape(3, 1024, 64, 2).sum(axis=(2, 3))/8192
    contrasts = {ORDER[i]+'_minus_'+ORDER[j]: paired(chunks[i]-chunks[j]) for i, j in PAIRS}
    totals = group(bits, correct, 8388608)
    assert abs(contrasts['donor_minus_intact']['bpb']-totals['donor_minus_intact']) < 1e-12
    return dict(overall=totals, contrasts=contrasts, edges=edges, positions=positions), chunks[2]-chunks[0]


def review(out, info, record):
    assert record['setup'] == digest(out/'setup.json') and info['device'] == record['device']
    assert 0 < record['seconds'] <= 480-info['seconds']
    assert set(record['fits']) == {f'F{n}-{s}' for n in (156, 157) for s in (1461, 1462)}
    fits, differences, long = {}, {}, []
    for seed in (1461, 1462):
        effects = {}
        for n, width in ((156, 2048), (157, 8192)):
            name = f'F{n}-{seed}'
            prior = info['priors'][str(n)]['fits'][f'Cross-{seed}']
            item = record['fits'][name]
            assert abs(item['validation']-prior['validation']) <= .0001
            path = out/(name+'.npz')
            assert item['archive'] == digest(path)
            with np.load(path, allow_pickle=False) as saved:
                fit, effects[n] = score(saved['nats'], saved['hits'], saved['ids'], width)
            losses = [fit['overall']['conditions'][k]['bpb'] for k in ORDER]
            np.testing.assert_allclose(losses, item['bpb'], rtol=0, atol=1e-12)
            errors = [losses[0]-prior['intact'], losses[1]-prior['erased'], losses[1]-losses[0]-prior['delta']]
            np.testing.assert_allclose(errors, item['archive_errors'], rtol=0, atol=1e-12)
            assert max(map(abs, errors)) <= .0001
            fits[name] = dict(**fit, archive_errors=errors, archive=item['archive'])
            print(name, losses, fit['contrasts'])
            if n == 157:
                long.append(fit['contrasts'])
        differences[str(seed)] = paired(effects[157]-effects[156])
    return dict(fits=fits, long_minus_short=differences, verdict=decision(long),
                setup=record['setup'], device=record['device'], seconds=record['seconds']+info['seconds'])


def verify(out, cache, roots):
    info = study.read(out/'setup.json')
    expected, _ = study.inputs(cache, roots)
    study.admitted(info, expected)
    result = review(out, info, study.read(out/'measurement.json'))
    result.update(measurement=digest(out/'measurement.json'), verifier=digest(Path(__file__)))
    print('Donor penalty at 8192 minus 2048', result['long_minus_short'])
    print('Verdict', result['verdict'])
    write(out/'verified.json', result)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F160 requires Python assertions enabled')
    verify(Path(sys.argv[1]), Path(sys.argv[2]), {156: Path(sys.argv[3]), 157: Path(sys.argv[4])})
