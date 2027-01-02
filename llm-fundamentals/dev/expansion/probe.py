"""F678. Qualify the role readout before training an S4 parent."""
import sys
from pathlib import Path

import numpy as np
import torch

from event_memory import panel
from event_memory.common import classify, configure, dump, gate, known, sha, undo
from .base import (FILES, binary, cosine, decode, encode, gpu, host, leaves, load,
                   recover, role_counts, source, splice)
from .role import Probe, make


def controls(y):
    messages = known(y)
    assert messages[0].nbytes == 1024
    direct = undo(messages)
    permuted = undo(messages[np.arange(len(y)) ^ 3])
    fx = classify(np.tile([1, 2, 3], (4, 1)),
                  np.array([[1, 2, 3], [3, 2, 1], [1, 0, 3], [0, 2, 3]]))
    return [('exact', 'known', len(y), (direct == y).all(1).mean()),
            ('exact', 'reversed', len(y), (permuted == y).all(1).mean()),
            ('correct', 'fixture', 4, np.array_equal(
                np.stack([fx[k] for k in ('exact', 'swapped', 'wrong_object', 'other_names')]),
                np.eye(4, dtype=bool)))]


def check(out, spec, codec, row, cfg):
    sets = [set(panel.pairs(k)) for k in ('train', 'study', 'confirm')]
    assert list(map(len, sets)) == [320, 96, 80]
    target = leaves(gpu(row['x']))
    clean = encode(codec, target)
    ok = decode(codec, clean) == target
    assert torch.isfinite(clean).all() and clean.half().float().equal(clean)
    assert np.array_equal(row['y'][np.arange(len(target)) ^ 3], row['y'][:, ::-1])
    measures = [('verified', 'assets', len(FILES), 1),
                ('separate', 'pairs', 496, len(set.union(*sets)) == 496)]
    measures += [('token', f'S{i+1}', len(target), ok[:, i].float().mean().item()) for i in range(3)]
    gate(out, spec, measures + controls(row['y']))
    dump(out/'setup.json', dict(cfg, files=FILES, spec=sha(spec),
                                 qualification=sha(out/'qualification.json')))


def fit(codec, tok, out, row):
    data = make(tok, 'train')
    true = encode(codec, gpu(data['x'][:, 4:12]))
    valid = encode(codec, gpu(row['x'][:, 4:12]))
    labels, tmpl = gpu(data['y']), gpu(data['template'])
    assert len(true) == 20480 and len(valid) == 12288
    torch.manual_seed(678)
    probe = Probe().cuda()
    opt = torch.optim.AdamW(probe.parameters(), lr=.001, weight_decay=.01)
    trace = {}
    for step in range(1, 3001):
        ix = torch.randint(len(true), (256,), device='cuda')
        opt.zero_grad(set_to_none=True)
        loss = probe.loss(true[ix], labels[ix], tmpl[ix])
        loss.backward()
        opt.step()
        if step in (500, 3000):
            with torch.no_grad():
                acc = (host(probe.predict(valid)) == row['y']).all(1)
            trace[step] = dict(loss=loss.item(), familiar=float(acc[row['family'] < 2].mean()))
            print(step, trace[step])
    dump(out/'trace.json', trace)
    torch.save(probe.state_dict(), out/'reader.pt')
    return probe.eval()


def reopen(path):
    probe = Probe()
    probe.load_state_dict(torch.load(path, weights_only=True, map_location='cpu'))
    return probe.eval().requires_grad_(False).cuda()


@torch.no_grad()
def evaluate(codec, probe, panel_data):
    original = encode(codec, leaves(gpu(panel_data['x'])))
    middle = original[:, 1]
    ends = original[:, [0, 2]]
    packet = binary(codec, ends)
    assert packet.dtype == torch.float16 and packet.shape == (len(middle), 2, 256)
    # A fresh allocation simulates reopening a standalone root.
    restored = recover(codec, torch.from_numpy(host(packet).copy()).cuda())
    payload = dict(panel_data)
    report = {}

    def add(key, x):
        ids = host(decode(codec, x))
        roles = host(probe.predict(x))
        payload[key + '_ids'] = ids.astype('<u2')
        payload[key + '_roles'] = roles.astype('u1')
        report[key] = role_counts(panel_data, ids, roles)
        report[key]['cosine'] = cosine(x, middle).double().mean().item()
        print(key, report[key]['familiar'], round(report[key]['cosine'], 4))

    add('original', middle)
    ix = torch.arange(len(middle), device=middle.device)
    add('reverse', middle[ix ^ 3])  # same first-mentioned person, opposite roles
    add('mention_swap', middle[ix ^ 2])
    for name, e in [('', ends), ('binary_', restored)]:
        add(name+'splice', splice(e))
        predicted_ids = decode(codec, e).flatten(1)
        payload[name+'ends'] = host(predicted_ids).astype('<u2')
        add(name+'rewrite', encode(codec, predicted_ids[:, 4:12]))
    f = report['original']['familiar']
    report['passed'] = (f['exact'] >= .95*f['n'] and 4*f['quartets'] >= .90*f['n']
                        and report['reverse']['familiar']['exact'] <= .05*f['n'])
    return report, payload


def main(mode, root, out, spec):
    out.mkdir(exist_ok=True, parents=True)
    cfg = configure(678)
    codec, tok = source(root)
    row = make(tok, 'study')
    if mode == 'check':
        return check(out, spec, codec, row, cfg)
    setup = load(out/'setup.json')
    assert setup['spec'] == sha(spec) and setup['qualification'] == sha(out/'qualification.json')
    assert mode in ('fit', 'audit')
    reader = fit(codec, tok, out, row) if mode == 'fit' else reopen(out/'reader.pt')
    result, rows = evaluate(codec, reader, row)
    result['reader'] = sha(out/'reader.pt')
    if mode == 'fit':
        np.savez_compressed(out/'answers.npz', **rows)
        dump(out/'results.json', result)
    else:
        from .check_probe import check as recount
        with np.load(out/'answers.npz') as saved:
            assert set(saved) == set(rows)
            for k in rows:
                np.testing.assert_array_equal(saved[k], rows[k])
            assert recount(saved, result)
        assert load(out/'results.json') == result
        dump(out/'verified.json', result)
        print('Verified all rows, scores and qualified =', result['passed'])


if __name__ == '__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
