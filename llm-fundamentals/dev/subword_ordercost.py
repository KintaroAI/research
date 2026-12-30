"""F399. Price a real continuation with the frozen reader after F390 reordered the prefix."""
from pathlib import Path
import math
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_model import Reader
from subword_countwords import store
import prefix_adapter as scoring
import ordercost_probe as probe

SPEC = HERE.parent/'tasks/00387-subword-ordercost.json'
MODULES = ['subword_ordercost', 'ordercost_probe', 'audit399', 'test_subword_ordercost',
           'prefix_adapter', 'subword_countwords']
SOURCES = {
    258: ('dense', '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'),
    386: ('confirm', '879bf2f82a379ea64bd62047551407f6908c31fbf7bf0cbc51a38d29ec3b8593'),
    390: ('reassemble', '133a8bf1377d5c4cc7128b6e105b9d66ba857367734a31d9ef9c25f332318ab2')}
eq = np.testing.assert_array_equal


def frozen(lm):
    assert not lm.training and not any(p.requires_grad or p.grad is not None for p in lm.parameters())
    return fingerprint(torch.cat([x.flatten() for x in (*lm.parameters(), *lm.buffers())]).cpu().numpy())


def inputs(root):
    cfg = bind(root/'exp_00257/001_corpus', SPEC, MODULES)
    assert '4090' in cfg['device']
    p, reports, setup = {}, {}, {}
    for n, (label, sha) in SOURCES.items():
        folder = p[n] = root/f'exp_{n:05d}'/('001_'+label)
        assert digest(folder/'verified.json') == digest(folder/'scores.json') == sha
        cfg['f'+str(n)] = sha
        r = reports[n] = load(folder/'verified.json')
        assert digest(folder/'setup.json') == (r['training'] if n == 258 else r)['setup']
        setup[n] = load(folder/'setup.json')
        assert setup[n]['f257'] == cfg['f257']
    assert setup[390]['f386'] == cfg['f386']
    assert digest(p[386]/'source.json') == setup[386]['source']
    src = load(p[386]/'source.json')
    assert digest(p[386]/'panel.npz') == src['panel'] and digest(p[386]/'rows.json') == src['rows']
    assert digest(p[386]/'references.npz') == reports[386]['raw']['references']
    rows = load(p[386]/'rows.json')['active']
    assert len(rows) == len({r['doc'] for r in rows}) == 4096
    with np.load(p[386]/'panel.npz') as z:
        active = z['active']
    assert active.shape == (4096, 288) and fingerprint(active) == setup[390]['pieces']
    layout = np.random.default_rng(3901).permuted(np.tile(np.arange(8, dtype='u1'), (4096, 1)), axis=1)
    assert fingerprint(layout) == setup[390]['rank']
    path = p[390]/'Touch.npz'
    assert digest(path) == reports[390]['raw']['Touch']
    with np.load(path) as z:
        ids, rank, chosen = [z[k] for k in ('ids', 'rank', 'choices')]
    eq(rank, layout[256:])
    paths = probe.source_paths(ids, rank, chosen, reports[390]['panels']['Touch']['methods'],
                               active[256:, 80:208])
    # Lock all thirteen text prefixes before extracting any next-token labels.
    text = probe.prepare(ids, paths, rank)
    eq(text['True'], active[256:, 80:208])
    cfg.update(prefixes={k: fingerprint(a) for k, a in text.items()},
               orders={k: fingerprint(x) for k, x in paths.items()})
    assert digest(p[258]/'terminal.pt') == reports[258]['training']['weights']
    lm = Reader()
    lm.load_state_dict(torch.load(p[258]/'terminal.pt', weights_only=True, map_location='cpu'))
    lm = lm.cuda().eval().requires_grad_(False)
    cfg['frozen'] = frozen(lm)
    assert cfg['frozen'] == setup[386]['frozen'][0]
    return cfg, active, layout, paths, text, lm, p[386]


def gpu(ids):
    return torch.as_tensor(np.ascontiguousarray(ids), dtype=torch.long, device='cuda')


@torch.no_grad()
def price(lm, prefix, y):
    """F386 scoring plus independent FP64 partitions and two complete rows of BF16 logits."""
    assert y.shape == (len(prefix), 32) and len(prefix) % 32 == 0
    x = gpu(np.column_stack((prefix, y[:, :-1])))
    target = gpu(y)
    sums, golds, costs = [], [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for i in range(0, len(y), 32):
            z = scoring.logits(lm, None, None, x[i:i+32], 32)
            assert z.dtype == torch.bfloat16 and z.shape == (32, 32, 10000)
            if not i:
                sample = z[:2].contiguous().view(torch.uint16).cpu().numpy()
            t = target[i:i+32, :, None]
            scores = z.double()
            golds.append(scores.gather(-1, t).squeeze(-1))
            sums.append(torch.logsumexp(scores, dim=2))
            costs.append(-torch.log_softmax(scores, dim=-1).gather(-1, t).squeeze(-1)/math.log(2))
    a, b, cost = [torch.cat(v).cpu().numpy() for v in (sums, golds, costs)]
    np.testing.assert_allclose(cost, (a-b)/math.log(2), rtol=0, atol=1e-10)
    assert np.isfinite(cost).all()
    return dict(bits=cost, partition=a, gold=b, sample=sample)


def qualify(cfg, active, layout, paths, text, lm, archived):
    checks, rules = probe.controls()
    # The independent F386 alignment check is separate from the pilot opportunity decision.
    rows = active[256:288]
    with np.load(archived/'references.npz') as old:
        for k, offset in [('full', 0), ('suffix', 160)]:
            got = price(lm, rows[:, offset:256], rows[:, 256:])['bits']
            eq(got, old[k][:32])
    rank = layout[:256]
    def rearrange(block):
        return np.take_along_axis(block[:, 80:208].reshape(-1, 8, 16), rank[:, :, None], 1)
    pilot = active[:256]
    shuffled = rearrange(pilot)
    true = probe.prepare(shuffled, {}, rank)['True']
    eq(true, pilot[:, 80:208])
    damaged = active.copy()
    damaged[:, 208:] = (damaged[:, 208:]+379) % 10000
    eq(rearrange(damaged[:256]), shuffled)
    # Future changes cannot reach either the presentation pieces or any derived prefix.
    sequences = damaged[256:, 80:208].reshape(-1, 8, 16)
    second = probe.prepare(np.take_along_axis(sequences, layout[256:, :, None], axis=1),
                           paths, layout[256:])
    for k, v in text.items():
        eq(v, second[k])
    y = pilot[:, 208:240]
    rates = {}
    for k, prefix in [('True', true), ('Shuffle', shuffled.reshape(-1, 128))]:
        test = price(lm, prefix, y)['bits']
        # Change all future labels except the first. Compare both with the untouched run.
        altered = damaged[:32, 208:240].copy()
        altered[:, 0] = y[:32, 0]
        changed = price(lm, prefix[:32], altered)['bits']
        eq(test[:32, 0], changed[:, 0])
        assert np.all(test[:32, 1:] != changed[:, 1:], axis=1).any()
        rates[k] = float(test.mean())
    # Changing the first teacher-forced target in the input must not change the first distribution.
    for prefix in (true[:32], true[:32, -16:]):
        x = np.column_stack((prefix, y[:32, :-1]))
        alter = x.copy()
        alter[:, len(prefix[0]):] = damaged[:32, 208:239]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
            a, b = [scoring.logits(lm, None, None, gpu(row), 32) for row in (x, alter)]
        assert torch.equal(a[:, 0], b[:, 0]) and not torch.equal(a[:, 1:], b[:, 1:])
    good = rates['Shuffle']-rates['True'] >= .02
    cfg['pilot'] = rates
    cfg['observations'] = observations(SPEC, dict(
        fragments=(0, len(paths['Child'])*8), orders=(0, sum(map(len, paths.values()))),
        prior=(0, 32), causal=(0, 32), opportunity=(int(not good), len(pilot)),
        controls=(0, checks), decision=(0, rules)))
    print('Pilot', rates, 'passed', good)
    return good


@torch.no_grad()
def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    args = inputs(root)
    cfg, active, layout, paths, text, lm, _ = args
    setup = out/'setup.json'
    if mode == 'preflight':
        passed = qualify(*args)
        assert frozen(lm) == cfg['frozen']
        write(setup, cfg)
        assert passed, 'Insufficient pilot opportunity'
        return
    current = load(setup)
    assert current.pop('pilot') and all(e['value'] == 0 for e in current.pop('observations'))
    assert current == cfg
    verify = mode == 'verify'
    raw, costs, times = {}, {}, {}
    def save(k, values):
        raw[k] = store(out, k, values, verify)[0]
    save('prefixes', text)
    y = active[256:, 208:240]
    save('targets', dict(labels=y))
    for k, history in text.items():
        begin = time.monotonic()
        results = price(lm, history, y)
        times[k] = time.monotonic()-begin
        save(k, results)
        costs[k] = results['bits']
        print(k, float(costs[k].mean()), round(times[k], 2), 's', flush=True)
    assert frozen(lm) == cfg['frozen']
    result = probe.summarize(costs, layout[256:], paths)
    result.update(raw=raw, setup=digest(setup))
    if verify:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(times=times, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if verify else 'scores.json'), result)
    print('Primary', result['decision'], 'earlier', result['earlier'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
