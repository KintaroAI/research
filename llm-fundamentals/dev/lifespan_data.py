"""F442. Pin all three saved archives, reconstruction panels and training schedules."""
from pathlib import Path

import numpy as np

from audit257 import digest, load
from subword_common import fingerprint, cosine, stream
from subword_recursion import panel
from subword_slots import schedule as leaf_offsets
from subword_recursion import schedule as archive_offsets
import sibling_tree
import scale_heads
import generation_probe
import longpiece_probe

SOURCES = {
    257: ('corpus', '3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b'),
    259: ('slots', '8ce558de50a0f46385a43b8570c4c4245c1efe4c14cb993088cdc9622ad7397b'),
    314: ('dose', 'db0775326205317ccf5e7adc855777a3341dd918228b6d8a07f746eee47a0908'),
    348: ('gap', '0b9abcd0dede19beadf3ef80247f58836729442419c48634763493b5cc19b64b'),
    354: ('relative', '2f7274b16184ecf6c157edd7236715b54860e41fc803fdb31ae5d8e6d993edbd'),
    359: ('ordering', '00a767b8e527f9ec2c0ff93ee8e652a22d76118d939fdc69f130846dbb50bf72'),
    371: ('longpieces', '8dda252a05df94f53b225271a0b24704f387ddad549432717754cb76a97b174d'),
    373: ('scales', 'b423c11a3a3f46c4d14854c4f11404730dfd5757e87fc8e623db854420d8bf16'),
    396: ('stableforecast', '4fd69201b3e249bc7c80782684fd888720c8a05d498fedc85eb699ee24438788'),
    403: ('generations', '2d1759da8a0c42eab8db60504d809121a9d92fa22af59f93fba0308906e71a5e'),
    411: ('pairpractice', '0400babbae207f79c61962cbd438fbe2cc3ee12f9afad6498164200e7b9f5f0f'),
}
EARLIER = ('Split', 'Practice', 'Pair')
PREVIOUS = ('old', 'middle', 'new')
WIDTH = {259: 8, 314: 64, 354: 64, 396: 128, 411: 128}
STEPS = 6000
WINDOWS = STEPS*16
eq = np.testing.assert_array_equal


def pinned(root):
    paths, setups, reports = {}, {}, {}
    for key, (name, expected) in SOURCES.items():
        p = paths[key] = root/f'exp_{key:05d}'/('001_'+name)
        assert digest(p/'verified.json') == digest(p/'scores.json') == expected
        r = reports[key] = load(p/'verified.json')
        assert digest(p/'setup.json') == r['setup']
        cfg = setups[key] = load(p/'setup.json')
        if key != 257:
            assert cfg['f257'] == SOURCES[257][1]
    for cfg in setups.values():
        for key, (_, sha) in SOURCES.items():
            assert cfg.get('f'+str(key), sha) == sha
    for k in ('train', 'validation', 'report'):
        assert digest(paths[257]/(k+'.bin')) == reports[257]['splits'][k]['sha']
    assert digest(paths[257]/'pieces.json') == setups[257]['artifacts']['pieces.json']
    for name, checksum in setups[411]['code'].items():
        assert digest(Path(__file__).with_name(name+'.py')) == checksum
    weights = {}
    for i, (key, arm) in enumerate(zip((354, 396, 411), EARLIER)):
        path = weights[i] = paths[key]/(arm+'.pt')
        assert digest(path) == reports[key]['training'][arm]['weights']
        assert digest(paths[key]/(arm+'.npz')) == reports[key]['raw'][arm]
    assert reports[411]['decision'] == 'success' and reports[411]['training']['Pair']['steps'] == 12288
    return paths, setups, reports, weights


def archives(paths, cfg, reports):
    with np.load(paths[411]/'Pair.npz') as z:
        ar = {k: z[k] for k in ('ids', 'oldwire', 'middlewire', 'wire', *PREVIOUS,
                                'ShortContiguous', 'LongContiguous')}
    eq(ar['ids'], panel(paths[257], 'report'))
    for key, arm, name in [(354, 'Split', 'oldwire'), (396, 'Practice', 'middlewire')]:
        with np.load(paths[key]/(arm+'.npz')) as z:
            eq(z['ids'], ar['ids'])
            eq(z['wire'], ar[name], strict=True)
    prev = reports[411]['results']['Pair']
    for name in PREVIOUS:
        count = np.equal(ar[name], ar['ids']).all(1).sum()
        assert count == prev['read'][name]['exact']
    assert digest(paths[359]/'Contiguous.npz') == reports[359]['raw']['Contiguous']
    with np.load(paths[359]/'Contiguous.npz') as z:
        low = dict(z)
    for k, v in low.items():
        assert fingerprint(v) == cfg[359]['panels']['Contiguous'][k]
    assert digest(paths[348]/'source.json') == cfg[348]['source']
    assert digest(paths[348]/'panel.npz') == load(paths[348]/'source.json')['panels']['source']
    with np.load(paths[348]/'panel.npz') as z:
        windows = z['windows'][z['arrival'].ravel()[512:]]
    assert windows.shape[0] == len(low['ids']) == 8192
    high = longpiece_probe.prepare(windows, low['perm'], 0)
    assert fingerprint(high['ids']) == cfg[371]['parts']['Contiguous']
    eq(high['perm'], low['perm'])
    for data, step in ((low['ids'], 16), (high['ids'], 32)):
        given = np.take_along_axis(data, low['perm'].argsort(1)[:, :, None], axis=1)
        eq(given.reshape(8192, -1), windows[:, 32:32+4*step])
    norm = stream(paths[257], 'validation')[:65536].reshape(4096, 16)
    assert fingerprint(norm) == cfg[359]['validation'] == cfg[371]['validation']
    val = panel(paths[257], 'validation')
    return dict(ids=ar['ids'], prior=ar, perm=low['perm'], val=val,
                norm=norm, Short=low['ids'], Long=high['ids'])


def ancestors(train, vocab, cfg, reports):
    assert reports[259]['updates']['Mean']['steps'] == 10000
    starts = {259: leaf_offsets(len(train), 10000, 2591)[0].ravel(),
              314: archive_offsets(len(train))[0].ravel()}
    assert fingerprint(starts[314]) == cfg[314]['starts']
    starts[354], x, _ = sibling_tree.schedule(train)
    assert fingerprint(x) == cfg[354]['schedule']
    starts[396], x, _ = scale_heads.schedule(train, vocab)
    assert fingerprint(starts[396]) == cfg[373]['starts']
    assert fingerprint(x) == cfg[373]['data'] == cfg[396]['data']
    starts[411], x = generation_probe.schedule(train, vocab, starts[396])
    assert fingerprint(starts[411]) == cfg[403]['starts']
    assert fingerprint(x) == cfg[403]['data'] == cfg[411]['data']
    return starts


def delimiters(train, vocab):
    """Exclude even a token at one side of a double newline."""
    result = np.empty(len(train), bool)
    internal = np.array([b'\n\n' in t for t in vocab])
    last = np.array([t.endswith(b'\n') for t in vocab])
    first = np.array([t.startswith(b'\n') for t in vocab])
    for i in range(0, len(train), 2**22):
        j = min(len(train), i+2**22)
        x = train[max(0, i-1):min(j+1, len(train))]
        hit = internal[x]
        split = last[x[:-1]] & first[x[1:]]
        hit[1:] |= split
        hit[:-1] |= split
        offset = int(i > 0)
        result[i:j] = hit[offset:offset+j-i]
    return result


def overlap(starts, size, old, width):
    """A prior interval intersects a new one if its start is in [s-width+1, s+size)."""
    x = np.sort(old)
    lo = np.searchsorted(x, starts-width+1)
    hi = np.searchsorted(x, starts+size)
    return hi > lo


def exposures(starts, old, separators):
    selected = np.searchsorted(separators, starts)
    info = [{} for _ in range(3)]
    def update(label, source, width, stages):
        touch = overlap(starts, 128, source, width)
        same = np.isin(starts, source)
        lo = np.searchsorted(separators, source, side='right')
        hi = np.searchsorted(separators, source+width-1)
        hit = np.bincount(lo, minlength=len(separators)+2)-np.bincount(hi+1, minlength=len(separators)+2)
        share = hit.cumsum()[selected] > 0
        for j in stages:
            info[j][label] = dict(shared=int(touch[j].sum()), same=int(same[j].sum()),
                                  story=int(share[j].sum()))
    for key, prior in old.items():
        update('F'+str(key), prior, WIDTH[key], range(3))
    for j in range(2):
        update('G'+str(3+j), starts[j], 128, range(j+1, 3))
    assert all(g['shared'] == 0 for row in info for k, g in row.items() if k not in ('F259', 'F314'))
    return info


def data(train, vocab, prior, checking):
    used = delimiters(train, vocab)
    separators = np.flatnonzero(used)
    for k in (354, 396, 411):
        for part in np.array_split(prior[k], 16):
            used[part[:, None]+np.arange(WIDTH[k])] = True
    rng = np.random.default_rng(4421)
    accepted = []
    while len(accepted) < 3*WINDOWS:
        for start in rng.integers(len(train)-127, size=32768):
            if not used[start:start+128].any():
                used[start:start+128] = True
                accepted.append(start)
                if len(accepted) == 3*WINDOWS:
                    break
    del used
    starts = np.asarray(accepted).reshape(3, WINDOWS)
    assert np.diff(np.sort(starts.ravel())).min() >= 128
    counts = exposures(starts, prior, separators)
    rows = train[starts.ravel()[:, None]+np.arange(128)]
    if checking:
        assert all(scale_heads.complete(x, vocab).all() for x in np.array_split(rows, 24))
    clean = rows.reshape(-1, 64)
    rng = np.random.default_rng(4422)
    slots = np.concatenate([rng.random(x.shape, dtype='f4').argsort(1)[:, :8].copy()
                            for x in np.array_split(clean, 12)]).astype('u1')
    labels = rng.integers(10000, size=slots.shape, dtype='<u2')
    changed = clean.copy()
    np.put_along_axis(changed, slots, labels, axis=1)
    assert (np.diff(np.sort(slots, axis=1).astype(int), axis=1) > 0).all()
    eq(np.take_along_axis(changed, slots, axis=1), labels)
    if checking:
        restored = changed.copy()
        np.put_along_axis(restored, slots, np.take_along_axis(clean, slots, axis=1), axis=1)
        eq(restored, clean)
    batches = np.column_stack((clean, changed)).reshape(3, STEPS, 32, 128)
    rate = cosine(STEPS, 256, .00005)
    count = int(np.count_nonzero(changed != clean))
    traces = dict(starts=starts, slots=slots, labels=labels, rate=rate)
    meta = dict(earlier={str(k): fingerprint(v) for k, v in prior.items()},
                stream={k: fingerprint(v) for k, v in traces.items()},
                schedule=fingerprint(batches), overlap=counts, replacements=count)
    return batches, traces, meta
