"""F413. Synthetic balanced edits, exclusion rules, chronology, mixtures and thresholds."""
import numpy as np
import freshnames_probe as p


if __name__ == '__main__':
    assert __debug__
    p.controls()
    assert p.verdict(55, 57, 5, 9, .06, .01) == 'success'
    assert p.verdict(54, 57, 5, 9, .06, .01) == 'negative'
    assert p.verdict(55, 57, 4, 9, .06, .01) == 'negative'
    a = p.schedule()
    a['cue'] = np.repeat([128, 64, 0], 64)
    y = np.tile([[-1., -4.], [-4., -1.]], (p.N, 1, 1))
    neutral = np.full_like(y, -3.)
    a['Recent'] = np.where((a['cue'] == 128)[:, None, None], y, neutral)
    a['Full'] = a['Located'] = y
    a['Suffix'] = neutral
    t = np.tile(a['home'][:, 2], (2, 1))
    for name in p.frozen.SEARCHES:
        a[name+'AnchorTime'] = t
        a[name+'Accept'] = np.ones_like(t, bool)
        a[name+'Top'] = np.stack((t, t-1), axis=-1)
        paths = p.walk.paths(t[0], a['sample'])
        for mode in p.frozen.MODES:
            long = y if mode == 'Walk' else a['Recent']
            a[name+mode+'Path'] = np.stack([paths[mode]]*2)
            a[name+mode] = np.stack([long]*2)
    report = p.score(a)
    assert report['decision'] == 'success'
    assert report['tests']['Tree']['recovered'] == 128
    assert report['tests']['Rare']['retained'] == 64
    assert report['tests']['Tree']['older']['Unrelated']['mean'] == 1.
    assert report['result']['Tree']['Walk']['160']['Soft']['positions'] == 1368
    assert report['old'] == [0, 64, 64]
    print('Checked chronological placement, paired edits, fixed and live routes, costs and thresholds')
