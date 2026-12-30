"""F425. Match a disjoint continuation to unchanged roots and predict subsequent subwords."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import indirect_probe as probe
import subword_datecal as parent
import subword_keydrift as pinned
from subword_common import HERE, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_open import reader


SPEC = HERE.parent/'tasks/00413-subword-indirect.json'
DENSE = '01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4'
MODULES = pinned.MODULES+['subword_indirect', 'indirect_probe', 'test_subword_indirect', 'audit425']
eq = np.testing.assert_array_equal


def inputs(root):
    cfg, ids, raw, _ = parent.inputs(root)
    source = root/'exp_00257/001_corpus'
    dense = root/'exp_00258/001_dense'
    writer = root/'exp_00411/001_pairpractice/Pair.pt'
    archive = root/'exp_00417/001_vintages'
    assert digest(dense/'verified.json') == digest(dense/'scores.json') == DENSE
    run = load(dense/'verified.json')['training']
    assert run['setup'] == digest(dense/'setup.json') and run['weights'] == digest(dense/'terminal.pt')
    assert load(dense/'setup.json')['f257'] == cfg['f257']
    assert digest(writer) == load(archive/'setup.json')['versions']['Pair']
    assert digest(source/'pieces.json') == load(source/'setup.json')['artifacts']['pieces.json']
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg.update(f258=DENSE, writer=digest(writer), device=torch.cuda.get_device_name(),
               spec_sha256=digest(SPEC), torch=str(torch.__version__))
    assert '4090' in cfg['device']
    cfg['code'].update({name: digest(HERE/(name+'.py')) for name in MODULES})
    vocab = [bytes.fromhex(x) for x in load(source/'pieces.json')]
    panel = probe.panel(stream(source, 'report'), vocab, ids)
    cfg['inputs'] = {k: fingerprint(v) for k, v in panel.items()}
    return cfg, panel, ids, raw, writer, dense


def extract(m, panel, ids, raw, check):
    batch = np.zeros((8192, 16), ids.dtype)
    obs = panel['observed'].reshape(-1, 16)
    batch[:len(obs)] = obs
    batch[2048:4096] = ids[:, :16]
    children = pinned.standalone(m, batch)
    projected = pinned.project(m, children)
    x = probe.unit(projected[2048:4096])
    y = probe.unit(raw['Pair']['query'][::4])
    match = (x*y).sum(1)
    if check:
        batch[1::2] = (batch[1::2]+911) % 10000
        changed = pinned.standalone(m, batch)
        eq(children[::2], changed[::2], strict=True)
        assert np.any(children[1::2] != changed[1::2], axis=1).all()
    query = projected[:len(obs)].reshape(len(obs)//2, 2, 128)
    return query, dict(mean=float(match.mean()), minimum=float(match.min()))


def logits(lm, features):
    """Float32 target logit and log partition from 32 causal predictions."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        z = lm(features[:, :-1], select=(slice(None), slice(-32, None))).float()
    chosen = z.gather(-1, features[:, -32:, None]).squeeze(-1)
    return z, torch.stack([z.logsumexp(-1), chosen], dim=2)


def price(lm, history, targets):
    assert history.shape[0] == targets.shape[0] and targets.shape[1] == 32
    x = np.hstack([history, targets]).astype('i8')
    v = torch.as_tensor(np.pad(x, ((0, -len(x) % 32), (0, 0))), device='cuda')
    out = torch.cat([logits(lm, batch)[1] for batch in v.split(32)])
    assert torch.isfinite(out).all()
    return out.cpu().numpy()[:len(x)]


def causal(lm, x):
    batch = torch.as_tensor(x, device='cuda', dtype=torch.long)
    z, log = logits(lm, batch)
    expected = torch.nn.functional.cross_entropy(z.flatten(0, 1), batch[:, -32:].flatten(),
                                                 reduction='none').reshape(32, 32)
    torch.testing.assert_close(expected, log[:, :, 0]-log[:, :, 1], atol=3e-5, rtol=1e-5)
    rows = torch.arange(32, device='cuda')
    other = batch.clone()
    later = rows[:, None] <= rows
    other[:, -32:][later] = (other[:, -32:][later]+101) % 10000
    alt = logits(lm, other)[0]
    # Row j changed the current target j and the entire remaining future.
    unchanged = rows[:, None] >= rows
    assert torch.equal(z[unchanged], alt[unchanged])
    assert (z[~unchanged] != alt[~unchanged]).any()


def reference(lm, a, pair, raw):
    loc = a['loc']
    q, target = a['observed'], a['future']
    a['Recent'] = price(lm, q, target)
    for label, selected in [('Located', loc), ('Wrong', (loc//1024)*1024+(loc+1) % 1024)]:
        a[label] = np.stack([price(lm, np.hstack([probe.mix(pair['old'], pair['middle'], j)[selected], q]),
                                   target) for j in (0, 1)])
    idx = probe.lookup(raw, 'Fresh', 0, a['query'], q, a['letters'])
    a['FreshList'] = np.stack([idx, idx])
    return probe.opportunity(a)


def evaluate(lm, a, raw):
    pair = raw['Pair']
    q = a['observed']
    tiled = q.repeat(8, axis=0)
    # Only observed query costs can choose the winning record.
    for method in probe.METHODS:
        if method != 'Fresh':
            a[method+'List'] = np.stack([probe.lookup(raw, method, j, a['query'], q, a['letters'])
                                        for j in (0, 1)])
        prices, choices = [], []
        for j in (0, 1):
            bank = probe.mix(pair['old'], pair['middle'], j)
            idx = a[method+'List'][j]
            value = price(lm, bank[idx.ravel()], tiled).reshape(len(q), 8, 32, 2)
            prices.append(value)
            choices.append(probe.best(idx, value))
        a[method+'Price'], a[method+'Choice'] = np.stack(prices), np.stack(choices)
        print(method, 'winner fixed', flush=True)
    for method in probe.METHODS:
        losses = []
        for j in (0, 1):
            bank = probe.mix(pair['old'], pair['middle'], j)
            chosen = bank[a[method+'Choice'][j]]
            losses.append(price(lm, np.hstack([chosen, q]), a['future']))
        a[method] = np.stack(losses)


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(exist_ok=True, parents=True)
    pilot, replay = mode == 'preflight', mode == 'verify'
    setup = out/'setup.json'
    cfg, a, ids, raw, path, dense = inputs(root)
    writer = pinned.model(path)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    state = lambda: [pinned.base.state(m) for m in (writer, lm)]
    cfg['state'] = state()
    assert all(not m.training and not any(p.requires_grad for p in m.parameters()) for m in (writer, lm))
    a['query'], cfg['projection'] = extract(writer, a, ids, raw, pilot)
    cfg['inputs']['query'] = fingerprint(a['query'])
    proj = cfg['projection']['minimum'] >= .995 and cfg['projection']['mean'] > .9999
    if pilot:
        probe.controls()
        x = ids[a['loc'][:32]]
        y, z = a['observed'][:32], a['future'][:32]
        for data in (np.hstack([x, y]), np.hstack([x, y, z]), np.hstack([y, z])):
            causal(lm, data)
    cfg['controls'], search, predict = reference(lm, a, raw['Pair'], raw)
    print(cfg['projection'], cfg['controls'], flush=True)
    assert cfg['state'] == state()
    if pilot:
        cfg['observations'] = observations(SPEC, dict(
            records=(0, 2048), queries=(0, len(a['loc'])), projection=(int(not proj), 2048),
            opportunity=(int(not search), len(a['loc'])), reader=(int(not predict), 2),
            causal=(0, 32), rules=(0, 5)))
        write(setup, cfg)
        assert proj and search and predict, 'Stop before mixed-date retrieval'
        return
    initial = load(setup)
    assert all(v['value'] == 0 for v in initial.pop('observations'))
    assert initial == cfg and proj and search and predict
    start = time.monotonic()
    evaluate(lm, a, raw)
    elapsed = time.monotonic()-start
    assert state() == cfg['state']
    report = probe.assess(a, raw['Pair'], ids)
    report.update(raw=store(out, 'records', a, replay)[0], setup=digest(setup))
    if replay:
        assert load(out/'scores.json') == report
    else:
        write(out/'resources.json', dict(main=elapsed, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), report)
    print('Access', report['decision'], 'prediction', report['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
