"""F00042 post-hoc diagnostic on saved predictions. No new training or evaluation.

Repeated test positions are weighted separately. Suffix frequency, difficulty
and traffic differ across groups, so these are associations, not causal effects.
An unseen answer means absent for that exact eight-character context in G train.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import matched_text


def windows(raw):
    alphabet = np.full(256, -1, dtype=np.int64)
    alphabet[list(b' abcdefghijklmnopqrstuvwxyz')] = np.arange(27)
    values = alphabet[np.frombuffer(raw, dtype=np.uint8)]
    assert (values >= 0).all()
    return np.lib.stride_tricks.sliding_window_view(values, 9)


def code(rows, width):
    return rows[:, 8-width:8] @ (27 ** np.arange(width-1, -1, -1, dtype=np.int64))


def recount(out):
    report = json.loads((out/'summary.json').read_text())
    train, held, meta = matched_text.corpora()
    assert meta == report['data']
    train = {k: windows(train[k]) for k in 'SG'}
    probe = windows(held['S'])
    assert len(probe) == 65529
    table = np.random.default_rng(report['seed']).permutation(27**4) % 20000
    assert hashlib.sha256(table.tobytes()).hexdigest() == report['table']
    routes = {k: table[code(x, 4)] for k, x in train.items()}
    loss = {}
    for n in (200, 20000):
        with np.load(out/f'{n}.npz', allow_pickle=False) as records:
            for k, ids in routes.items():
                count = np.bincount(ids // (20000//n), minlength=n)
                np.testing.assert_array_equal(count, records['counts-'+k])
            for t in ('S4', 'G4'):
                values = records[t+'-S']
                assert values.shape == (len(probe),) and np.isfinite(values).all()
                assert abs(values.mean()-report['arms'][str(n)]['checks'][t]['S']) < 1e-12
                loss[n, t] = values

    g = train['G']
    s4, s8, g8 = code(probe, 4), code(probe, 8), code(g, 8)
    active = np.bincount(routes['G'], minlength=20000)[table[s4]] > 0
    same = np.isin(s4, code(g, 4))
    context = np.isin(s8, g8)
    answer = np.isin(27*s8 + probe[:, -1], 27*g8 + g[:, -1])
    assert np.all(answer <= context) and np.all(context <= same) and np.all(same <= active)
    np.testing.assert_array_equal(loss[20000, 'S4'][~active], loss[20000, 'G4'][~active])

    def describe(mask):
        result = dict(positions=int(mask.sum()), fraction=float(mask.mean()))
        for n in (200, 20000):
            before, after = loss[n, 'S4'][mask], loss[n, 'G4'][mask]
            result[str(n)] = dict(S4=float(before.mean()), G4=float(after.mean()),
                                  damage=float((after-before).mean()),
                                  contribution=float((after-before).sum()/len(probe)))
        result['damage_reduction'] = result['200']['damage'] - result['20000']['damage']
        result['final_gain'] = result['200']['G4'] - result['20000']['G4']
        return result

    groups = dict(no_G_update=~active, hash_collision_only=active & ~same,
                  same_four_unseen_eight=same & ~context,
                  same_eight_unseen_answer=context & ~answer, same_eight_seen_answer=answer)
    assert np.all(np.stack(list(groups.values())).sum(axis=0) == 1)
    result = dict(all=describe(np.ones(len(probe), bool)), same_four=describe(same),
                  partition={k: describe(mask) for k, mask in groups.items()})
    for n in ('200', '20000'):
        total = sum(row[n]['contribution'] for row in result['partition'].values())
        assert abs(total-result['all'][n]['damage']) < 1e-12
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', required=True, type=Path, help='Existing F00042 archive')
    print(json.dumps(recount(cli.parse_args().out), indent=2, allow_nan=False))
