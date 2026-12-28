"""F120. Test a repair on fresh incoming text before accepting it as sufficient."""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np
import torch

import lock_map as maps
import shift_text as text
from shared_spelling import translate
from tiny_experts import Model
from verify_protect import fingerprint, load

ORDERS = ('SG', 'GS')
CONDITIONS = ('Plain', 'io', 'rs', 'Both', 'Reverse', 'Partial', 'jq')
CLEAN = ('io', 'rs', 'Both')
NEGATIVE = ('Plain', 'Reverse', 'Partial')
POLICIES = ('Stable', 'Gain', 'Fixed', 'Residual')
EPS = .03
N = 32768
ALPHABET = maps.SYMBOLS
IDENTITY = list(range(27))


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def spell(blob, key):
    return blob.translate(bytes.maketrans(key[::2]+key[1::2], key[1::2]+key[::2]))


def alternatives(renderings, i):
    plain = renderings['Plain'][i].tobytes()
    r = renderings['Reverse'][i].tobytes()
    return (plain, renderings['io'][i].tobytes(), renderings['rs'][i].tobytes(),
            spell(plain, b'iors'), r, spell(r, b'rs'), spell(plain, b'jq'))


def chunks(rows):
    for row in rows:
        for j in range(len(row)-47):
            yield row[j:j+48]


def data(base):
    forms = text.render(base)
    with np.load(base/'data.npz') as z:
        old = z['test']
    blocked = set(chunks(map(bytes, old)))
    for form in forms.values():
        blocked.update(chunks(map(bytes, form[2*N+text.held_indices()])))
    blocked.update(chunks(map(bytes, forms['Plain'][:N])))
    indices, omitted, selected = [], [], []
    for i in range(N, 2*N):
        rows = alternatives(forms, i)
        unique = set(chunks(rows))
        if not blocked.isdisjoint(unique):
            omitted.append(i)
            continue
        blocked.update(unique)
        if len(indices) % 4 != 3:
            rows = (*rows[:5], rows[2], rows[6])
        selected.append(np.frombuffer(b''.join(rows), np.uint8).reshape(len(rows), 129))
        indices.append(i)
        if len(indices) == 8192:
            break
    assert len(indices) == 8192
    array = np.stack(selected).reshape(8, 1024, 7, 129).transpose(0, 2, 1, 3).copy()
    return array, dict(indices=indices, omitted=omitted, sha256=digest(array))


def candidate(lock):
    p = lock['permutation']
    return bool(lock['accepted'] and p != IDENTITY and all(p[p[i]] == i for i in IDENTITY))


def decide(eligible, prior, raw, mapped):
    """Only the previous reference and the next 256 completed confirmations."""
    assert all(x.shape == (256,) and np.isfinite(x).all() for x in (prior, raw, mapped))
    gain = float((raw-mapped).mean())
    gap = float(mapped.mean()-prior.mean())
    margin = float(2*np.sqrt((prior.var(ddof=1)+mapped.var(ddof=1))/256))
    helpful = eligible and gain >= EPS
    votes = dict(Stable=eligible, Gain=helpful, Fixed=helpful and gap <= EPS,
                 Residual=helpful and gap <= EPS+margin)
    return dict(gain=gain, gap=gap, allowance=margin, choices=votes)


def grade(chosen, normal, raw, proposed):
    """All next rows were held until after the decision. The ordinary counterpart is audit-only."""
    assert all(x.shape == (352,) and np.isfinite(x).all() for x in (normal, raw, proposed))
    baseline, same, relabeled = (float(x.mean()) for x in (normal, raw, proposed))
    useful = same-relabeled >= EPS
    sufficient = useful and relabeled-baseline <= EPS
    return dict(ordinary=baseline, raw=same, mapped=relabeled, useful=useful, sufficient=sufficient,
                served={k: relabeled if yes else same for k, yes in chosen.items()})


def trial(parent, rows, prior, folder):
    """Keep discovery, confirmation and held data separate. No condition goes to the optimizer."""
    model = maps.Trial(maps.bs.Branch(parent, 'map'), .01)
    continuous = model.advance(rows[:160], 0).numpy()
    base = maps.bs.evaluate(parent, rows[:160])
    lock = maps.choose_lock(model.states, base, continuous)
    selected = candidate(lock)
    lookup = torch.as_tensor(translate(lock) if selected else np.arange(256), dtype=torch.long)

    def both(x):
        def query(values):
            return maps.bs.evaluate(parent, values).reshape(-1, 128)[:, 32:].mean(1)
        u = query(x)
        v = query(lookup[x]) if selected else u.copy()
        return u, v

    control = both(rows[160:416])
    verdict = decide(selected, prior, *control)
    future = both(rows[416:])
    coeff = {str(n): model.states[str(n)]['mapping'].numpy() for n in maps.READS}
    np.savez(folder, **coeff, continuous=continuous, base=base, control=np.stack(control), future=np.stack(future))
    return dict(lock=lock, decision=verdict), future


def example(order, i, single, source, out):
    torch.set_num_threads(1)
    torch.manual_seed(2701)
    began = process_time()
    state = load(single/order/str(N)/'Most.pt')
    stamp = fingerprint(state)
    meta = json.loads((single/order/str(N)/'state.json').read_text())
    assert stamp == meta['arms']['Most']['fingerprints']
    parent = Model(200, 0).eval()
    parent.load_state_dict(state[0]['model'])
    before = maps.bs.tensors_hash(parent.named_parameters())
    directory = out/f'{order}-{i}'
    directory.mkdir()
    raw = torch.tensor(source, dtype=torch.long)
    prior = maps.bs.evaluate(parent, raw[0, :256]).reshape(256, 128)[:, 32:].mean(1)
    np.save(directory/'before.npy', prior)
    entries, after = {}, {}
    for kind, shifted in zip(CONDITIONS, raw[:, 256:], strict=True):
        entries[kind], after[kind] = trial(parent, shifted, prior, directory/(kind+'.npz'))
        assert before == maps.bs.tensors_hash(parent.named_parameters())
    for kind, (row, above) in zip(CONDITIONS, zip(entries.values(), after.values()), strict=True):
        row['evaluation'] = grade(row['decision']['choices'], after['Plain'][0], *above)
        key = {'io': b'io', 'rs': b'rs', 'Both': b'iors', 'Plain': b'', 'jq': b'jq'}.get(kind)
        answer = [ALPHABET.index(z) for z in spell(ALPHABET, key)] if key is not None else None
        row['correct'] = answer == row['lock']['permutation'] and row['lock']['accepted']
        if row['correct']:
            np.testing.assert_array_equal(after['Plain'][0], above[1])
    print(order, i, 'finished in', round(process_time()-began, 1), 'CPU seconds', flush=True)
    return dict(order=order, window=i, stamp=stamp, cases=entries)


def summarize(records):
    out = {}
    for order in ORDERS:
        cases = [(kind, entry) for rec in records if rec['order'] == order
                 for kind, entry in rec['cases'].items()]
        assert len(cases) == 56
        table = {}
        for policy in POLICIES:
            yes = [(k, r) for k, r in cases if r['decision']['choices'][policy]]
            table[policy] = dict(clean=sum(k in CLEAN and r['correct'] for k, r in yes),
                                 wrong=sum(k in CLEAN and not r['correct'] for k, r in yes),
                                 false=sum(k in NEGATIVE for k, r in yes),
                                 rare=sum(k == 'jq' for k, r in yes),
                                 harmful=sum(r['evaluation']['mapped'] > r['evaluation']['raw'] for k, r in yes),
                                 incomplete=sum(not r['evaluation']['sufficient'] for k, r in yes),
                                 missed=sum(r['evaluation']['useful'] and not r['decision']['choices'][policy]
                                            for k, r in cases))
        g, r = table['Gain'], table['Residual']
        tests = dict(exact=r['clean'] >= 22 and r['wrong'] == 0, safe=r['false'] == 0,
                     improved=r['false'] < g['false'], preserved=r['clean'] >= g['clean']-1)
        out[order] = dict(table=table, tests=tests, passed=all(tests.values()), inconclusive=g['false']==0)
    return out


def main(base, single, out, workers):
    assert __debug__ and not torch.cuda.is_available()
    material, meta = data(base)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out/'material.npy', material)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(example, order, i, single, material[i], out)
                for i, order in product(range(8), ORDERS)]
        records = [job.result() for job in jobs]
    table = summarize(records)
    payload = dict(data=meta, records=records, score=table, torch=str(torch.__version__))
    (out/'summary.json').write_text(json.dumps(payload, indent=2, allow_nan=False)+'\n')
    template = Path(__file__).with_suffix('.html.in').read_text()
    brief = dict(records=records, score=table)
    (out/'comparison.html').write_text(template.replace('@DATA@', json.dumps(brief, allow_nan=False)))
    print('Source rows skipped', len(meta['omitted']), flush=True)
    print(table, flush=True)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:4]), int(sys.argv[4]))
