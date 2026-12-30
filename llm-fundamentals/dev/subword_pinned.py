"""F402. Fix the latest piece before searching and charge F258 for predicting the continuation."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE, bind, digest, fingerprint, load, observations, write
import subword_ordercost as ref
import audit399
import audit402
import pinned_probe as probe

SPEC = HERE.parent/'tasks/00390-subword-pinned.json'
MODULES = ref.MODULES+['subword_pinned', 'pinned_probe', 'audit402', 'test_subword_pinned']
SOURCE = '4c8fcfc822d4bb9db105f8e38556d2127d7e3e646de05b71b9b765b7bcccf178'
eq = np.testing.assert_array_equal


def inputs(root):
    cfg = bind(root/'exp_00257/001_corpus', SPEC, MODULES)
    base, active, layout, previous, full, lm, _ = ref.inputs(root)
    folder = root/'exp_00399/001_ordercost'
    assert digest(folder/'verified.json') == digest(folder/'scores.json') == SOURCE
    report = load(folder/'verified.json')
    assert digest(folder/'setup.json') == report['setup']
    origin = load(folder/'setup.json')
    assert origin.pop('pilot') and all(g['value'] == 0 for g in origin.pop('observations'))
    assert base == origin
    cfg.update({k: base[k] for k in ['f258', 'f386', 'f390', 'frozen']}, f399=SOURCE)
    # F399 input checks verified F386 source windows, F390 randomization and Touch hash.
    with np.load(root/'exp_00390/001_reassemble/Touch.npz') as z:
        edges, rank, ids = z['child'], z['rank'], z['ids']
    eq(rank, layout[256:])
    prior = previous['Child']
    paths, ties = probe.select(edges, np.argmax(rank, axis=1), prior)
    paths['True'] = rank.argsort(1).astype('u1')
    paths['TruePair'] = paths['True'][:, -2:]
    text = probe.read(ids, paths)
    cfg.update(prefixes={k: fingerprint(x) for k, x in text.items()},
               paths={k: fingerprint(x) for k, x in paths.items()},
               ties={k: fingerprint(x) for k, x in ties.items()})
    saved = audit399.checked(folder, report, 'prefixes')
    assert set(full) == set(saved)
    for k, v in full.items():
        eq(v, saved[k], strict=True)
    for k in probe.FIXED:
        eq(text[k], saved[k], strict=True)
    # All selectable histories are fixed before reading any following targets.
    windows = active[256:]
    eq(text['TruePair'], windows[:, 176:208])
    eq(windows[:, 208:240], audit399.checked(folder, report, 'targets')['labels'])
    costs = {k: audit399.checked(folder, report, k) for k in probe.FIXED}
    return cfg, windows, rank, paths, ties, text, lm, edges, prior, costs


def qualify(cfg, windows, rank, paths, ties, text, lm, edges, prior, costs):
    probe.controls()
    n = len(rank)
    expected, _ = audit402.optimum(edges)
    eq(expected, prior)
    check, total = audit402.constrained(edges[:32], rank[:32].argmax(1))
    eq(check, paths['Search'][:32])
    eq(total, ties['optima'][:32])
    # Keep shuffled inputs fixed, relabel all earlier ranks, and alter every future token.
    altered = windows.copy()
    altered[:, 208:] = (altered[:, 208:]+379) % 10000
    shuffled = np.take_along_axis(altered[:, 80:208].reshape(n, 8, 16), rank[:, :, None], 1)
    changed = np.where(rank == 7, 7, (rank+1) % 7)
    assert np.count_nonzero(changed != rank) == n*7
    other, counts = probe.select(edges, changed.argmax(1), prior)
    assert set(other) == set(paths)-{'True', 'TruePair'}
    for k, v in probe.read(shuffled, other).items():
        eq(v, text[k])
        eq(other[k], paths[k])
    for k, v in counts.items():
        eq(v, ties[k])
    y = windows[:32, 208:240]
    for k in probe.FIXED:
        got = ref.price(lm, text[k][:32], y)
        for name, array in got.items():
            eq(array, costs[k][name][:32], strict=True)
    for key in ['True', 'TruePair', 'Latest']:
        x = np.column_stack([text[key][:32], y[:, :-1]])
        damaged = np.column_stack([text[key][:32], altered[:32, 208:239]])
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            scores = [ref.scoring.logits(lm, None, None, ref.gpu(h), 32) for h in [x, damaged]]
        assert torch.equal(scores[0][:, 0], scores[1][:, 0])
        assert not torch.equal(scores[0][:, 1:], scores[1][:, 1:])
    for k, packet in costs.items():
        audit399.read_cost(packet, windows[:, 208:240])
    gap = float((costs['TrueLast']['bits']-costs['True']['bits']).mean())
    passed = gap >= .02
    cfg['opportunity'] = gap
    cfg['observations'] = observations(SPEC, dict(
        pieces=(0, 8*n), paths=(0, n), opportunity=(int(not passed), n),
        replay=(0, 32), isolation=(0, n), solver=(0, len(check)), planted=(0, 8), decisions=(0, 8)))
    print('F399 remaining opportunity', gap, 'passed', passed)
    return passed


@torch.no_grad()
def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    args = inputs(root)
    cfg, windows, rank, paths, ties, text, lm, _, _, costs = args
    setup = out/'setup.json'
    if mode == 'preflight':
        passed = qualify(*args)
        assert ref.frozen(lm) == cfg['frozen']
        write(setup, cfg)
        assert passed, 'Insufficient opportunity'
        return
    previous = load(setup)
    assert previous.pop('opportunity') >= .02
    assert all(g['value'] == 0 for g in previous.pop('observations'))
    assert cfg == previous
    verify = mode == 'verify'
    raw, current, times = {}, {}, {}
    def save(name, values):
        raw[name] = ref.store(out, name, values, verify)[0]
    save('paths', paths)
    save('ties', ties)
    save('prefixes', text)
    y = windows[:, 208:240]
    save('targets', dict(labels=y))
    for k, history in text.items():
        begin = time.monotonic()
        packet = ref.price(lm, history, y)
        times[k] = time.monotonic()-begin
        if k in costs:
            for name, old in costs[k].items():
                eq(packet[name], old, strict=True)
        save(k, packet)
        current[k] = packet['bits']
        print(k, float(current[k].mean()), round(times[k], 2), 's', flush=True)
    assert ref.frozen(lm) == cfg['frozen']
    result = probe.compare(current, paths, ties, rank)
    result.update(raw=raw, setup=digest(setup))
    if verify:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(times=times, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if verify else 'scores.json'), result)
    print('Search', result['primary'], 'Walk', result['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
