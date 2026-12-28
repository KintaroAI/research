"""F120 CPU audit. Rebuild decisions without the training or reporting routines."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from math import log, sqrt
from statistics import mean, variance

import numpy as np
import torch

from tiny_experts import Model
import shift_text
from verify_protect import fingerprint, load
from verify_spelling import discovery, check_map, alphabet, IDENTITY

KINDS = ['Plain', 'io', 'rs', 'Both', 'Reverse', 'Partial', 'jq']
RULES = ['Stable', 'Gain', 'Fixed', 'Residual']
LOG = log(2)


def read(path):
    return json.loads(path.read_text())


def fields(x, y):
    if isinstance(x, dict):
        assert set(x) == set(y), (x.keys(), y.keys())
        for key in x:
            fields(x[key], y[key])
    elif isinstance(x, float):
        assert abs(x-y) < 1e-10, (x, y)
    else:
        assert x == y, (x, y)


def slices(row):
    row = bytes(row)
    return {row[p:p+48] for p in range(82)}


def material(base, info, observed):
    forms = shift_text.render(base)
    assert list(observed.shape) == [8, 7, 1024, 129] and observed.dtype == np.uint8
    assert info['sha256'] == sha256(observed.tobytes()).hexdigest()
    with np.load(base/'data.npz') as z:
        earlier = [z['test'], z['train'][:32768]]
    seen = set()
    for arr in earlier+[values[65536+shift_text.held_indices()] for values in forms.values()]:
        for row in arr:
            seen.update(slices(row))
    accepted, skip = [], []
    for i in range(32768, max(info['indices'])+1):
        p, rev = (forms[k][i].tobytes() for k in ('Plain', 'Reverse'))
        def swap(x, y, z=p):
            return z.translate(bytes.maketrans(x, y))
        rs = swap(b'rs', b'sr')
        values = [p, swap(b'io', b'oi'), rs, swap(b'iors', b'oisr'), rev,
                  swap(b'rs', b'sr', rev), swap(b'jq', b'qj')]
        current = set.union(*map(slices, values))
        if current & seen:
            skip.append(i)
            continue
        seen.update(current)
        window, j = divmod(len(accepted), 1024)
        if (j+1) % 4:
            values[5] = rs
        assert values == [row.tobytes() for row in observed[window, :, j]]
        accepted.append(i)
    assert accepted == info['indices'] and skip == info['omitted']


@torch.inference_mode()
def samples(model, rows, recorded, entire=False):
    x = torch.tensor(rows, dtype=torch.long)
    logits = model.double()(x[:, :-1])[0]
    p = logits.gather(-1, x[:, 1:, None]).squeeze(-1)
    predicted = ((logits.logsumexp(-1)-p)/LOG).numpy()
    if not entire:
        predicted = predicted[:, 32:].mean(1)
    np.testing.assert_allclose(predicted, recorded, atol=6e-5 if entire else 5e-6, rtol=2e-5 if entire else 0)


def inspect(model, directory, data, stored, kind, ref, plain):
    raw = data[KINDS.index(kind), 256:]
    with np.load(directory/(kind+'.npz')) as z:
        assert set(z.files) == {'128', '144', '160', 'continuous', 'base', 'control', 'future'}
        assert all(np.isfinite(z[k]).all() for k in z.files)
        baseline = z['base'].reshape(160, 128)
        lock = discovery(z, baseline*LOG)
        fields(stored['lock'], lock)
        assert z['control'].shape == (2, 256) and z['future'].shape == (2, 352)
        idx = [0, 127, 143, 159]
        samples(model, raw[idx], baseline[idx], True)
        check_map(model, z, raw, kind)
        perm = lock['permutation']
        ok = bool(lock['accepted'] and perm != IDENTITY and np.array_equal(np.asarray(perm)[perm], IDENTITY))
        mapped = alphabet(lock)[raw] if ok else raw
        for period, region in [('control', slice(160, 416)), ('future', slice(416, 768))]:
            idx = [0, 81, -1]
            samples(model, raw[region][idx], z[period][0, idx])
            samples(model, mapped[region][idx], z[period][1, idx])
            if not ok:
                np.testing.assert_array_equal(z[period][0], z[period][1])
        u, v = (x.tolist() for x in z['control'])
        gain = mean(u)-mean(v)
        gap = mean(v)-mean(ref)
        allowance = sqrt((variance(v)+variance(ref))/64)
        allow = ok and gain >= .03
        accept = dict(Stable=ok, Gain=allow, Fixed=allow and gap <= .03,
                      Residual=allow and gap <= allowance+.03)
        fields(stored['decision'], dict(gain=gain, gap=gap, allowance=allowance, choices=accept))
        a, b = map(lambda x: mean(x.tolist()), z['future'])
        want = mean(plain.tolist())
        served = {k: (b if vote else a) for k, vote in accept.items()}
        fields(stored['evaluation'], dict(ordinary=want, raw=a, mapped=b, useful=a-b >= .03,
                                         sufficient=a-b >= .03 and b-want <= .03, served=served))
        goal = list(IDENTITY)
        for i, j in dict(io=[(9, 15)], rs=[(18, 19)], Both=[(9, 15), (18, 19)],
                         jq=[(10, 17)]).get(kind, []):
            goal[i], goal[j] = goal[j], goal[i]
        right = kind not in ('Reverse', 'Partial') and lock['accepted'] and perm == goal
        assert stored['correct'] == right
        if right:
            np.testing.assert_array_equal(z['future'][1], plain)


def audit(base, single, root):
    metadata = read(root/'summary.json')
    observed = np.load(root/'material.npy')
    material(base, metadata['data'], observed)
    assert len(metadata['records']) == 16
    for order in ('SG', 'GS'):
        folder = single/order/'32768'
        state = load(folder/'Most.pt')
        stamp = fingerprint(state)
        assert stamp == read(folder/'state.json')['arms']['Most']['fingerprints']
        model = Model(200, 0).eval()
        model.load_state_dict(state[0]['model'])
        records = [x for x in metadata['records'] if x['order']==order]
        assert [x['window'] for x in records] == list(range(8))
        counts = {k: dict.fromkeys(['clean', 'wrong', 'false', 'rare', 'harmful', 'incomplete', 'missed'], 0)
                  for k in RULES}
        for i, row in enumerate(records):
            assert row['stamp'] == stamp and list(row['cases']) == KINDS
            directory = root/f'{order}-{i}'
            prior = np.load(directory/'before.npy')
            samples(model, observed[i, 0, [0, 141, 255]], prior[[0, 141, 255]])
            with np.load(directory/'Plain.npz') as z:
                plain = z['future'][0]
            for kind, record in row['cases'].items():
                inspect(model, directory, observed[i], record, kind, prior.tolist(), plain)
                e = record['evaluation']
                for policy, picked in record['decision']['choices'].items():
                    tally = counts[policy]
                    if picked:
                        if kind in ('io', 'rs', 'Both'):
                            tally['clean' if record['correct'] else 'wrong'] += 1
                        else:
                            tally['rare' if kind == 'jq' else 'false'] += 1
                        tally['harmful'] += int(e['raw'] < e['mapped'])
                        tally['incomplete'] += int(not e['sufficient'])
                    elif e['useful']:
                        tally['missed'] += 1
        a, b = counts['Gain'], counts['Residual']
        tests = dict(exact=b['clean']/24 >= .9 and b['wrong'] == 0, safe=not b['false'],
                     improved=a['false'] > b['false'], preserved=a['clean']-b['clean'] <= 1)
        assert metadata['score'][order] == dict(table=counts, tests=tests, passed=all(tests.values()),
                                               inconclusive=not a['false'])
        print(order, 'verified all 56 locks, confirmation decisions and unseen scores.')
    page = Path(__file__).with_name('map_residual.html.in').read_text()
    assert (root/'comparison.html').read_text() == page.replace(
        '@DATA@', json.dumps({k: metadata[k] for k in ('records', 'score')}))
    print('Inputs, exclusions, source order, weight fingerprints and FP64 forecast samples passed.')


def compare(a, b):
    files = {p.relative_to(a) for p in a.rglob('*') if p.is_file()}
    assert files == {p.relative_to(b) for p in b.rglob('*') if p.is_file()} and len(files) == 131
    for f in sorted(files):
        if f.suffix == '.npz':
            with np.load(a/f) as u, np.load(b/f) as v:
                assert set(u.files) == set(v.files)
                for k in u.files:
                    np.testing.assert_array_equal(u[k], v[k], strict=True)
        else:
            assert (a/f).read_bytes() == (b/f).read_bytes()
    print('All 131 logical files, including comparison.html, reproduce exactly.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    assert __debug__ and not torch.cuda.is_available()
    if sys.argv[1]=='--compare':
        compare(*map(Path, sys.argv[2:]))
    else:
        audit(*map(Path, sys.argv[1:]))
