"""F243. Budget branch searches by the evidence for remote detail in each head."""
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch

import audit243
import forest_paths as search
import path_fidelity as fid
from crossed_graph import digest, write

frozen, shift, path = search.frozen, search.shift, search.path
SPEC = frozen.HERE.parent / 'tasks/00231-path-gate.json'
GATES = {'Peak': (0, .90), 'Mass': (1, .90), 'Entropy': (2, .90),
         'Peak5': (0, .95), 'Peak25': (0, .75)}


def positions(row):
    """Sample across the whole prompt. Access to a target requires q < 8191."""
    groups = np.arange(512)
    pos = groups*16 + (row*11 + groups*3 + 5) % 16
    return pos[pos < 8191]


def features(bank, base):
    z = bank.z.double()
    logits = (z + bank.l.double() * np.log(2.)).masked_fill(bank.l < 0, -torch.inf)
    peak = z.masked_fill(bank.l <= 0, -torch.inf).amax(-1) - logits.logsumexp(-1)
    mass = (logits.softmax(-1) * (bank.l > 0)).sum(-1)
    logp = base.double().log_softmax(-1)
    entropy = -(logp.exp()*logp).sum(-1)
    return torch.stack([peak.view(-1, 4), mass.view(-1, 4),
                        entropy[:, None].expand(-1, 4)]).cpu().numpy()


def thresholds(scores):
    values = scores[:, np.isfinite(scores[0, :, 0])]
    return {name: np.quantile(values[i], p, axis=0).tolist()
            for name, (i, p) in GATES.items()}


def masks(scores, cuts):
    eligible = np.isfinite(scores[0])
    choices = {name: eligible & (scores[i] > cuts[name]) for name, (i, _) in GATES.items()}
    choices['Rotate'] = np.roll(choices['Peak'], 2, axis=1)
    choices['Base'] = np.zeros_like(eligible)
    choices['Key4'] = eligible
    assert np.array_equal(choices['Rotate'].sum(1), choices['Peak'].sum(1))
    return choices


def calibrate(model, passages):
    values = []
    for i, tokens in enumerate(passages):
        x, z = path.layers(model, tokens[None].long().cuda())
        for pos in np.array_split(positions(i), 4):
            bank = path.Archive(z, np.zeros_like(pos), pos)
            base = path.logits(model, x[0, pos], bank.read('Base')[0])
            values.append(features(bank, base))
    values = np.concatenate(values, axis=1)
    return thresholds(values), values


def route(m, bank, x, cuts, check=None):
    # Full and always-open reads measure alternatives. The decisions depend
    # only on the unrefined state. Mix heads before the residual projection.
    y0 = bank.read('Base')[0]
    base = path.logits(m, x, y0)
    vals = features(bank, base)
    choices = masks(vals, cuts)
    if check is not None:
        direct = audit243.features(bank.z.cpu().numpy(), bank.l.cpu().numpy(),
                                   base.cpu().numpy())
        check['feature'].extend(np.max(abs(vals-direct), axis=(0, 2)).tolist())
        check['budget'].extend((choices['Peak'].sum(1) != choices['Rotate'].sum(1)).tolist())
    y1, _, l = bank.read('Key4')
    splits = ((l >= 0).sum(1)-(bank.l >= 0).sum(1)).view(-1, 4).cpu().numpy()
    assert (splits >= 0).all() and np.array_equal(splits > 0, choices['Key4'])
    logits = {}
    for arm, selected in choices.items():
        use = torch.as_tensor(selected, device=x.device)
        y = torch.where(use[:, :, None], y1.view(-1, 4, 64), y0.view(-1, 4, 64))
        logits[arm] = path.logits(m, x, y.flatten(1))
    logits['Full'] = path.logits(m, x, bank.read('Full')[0])
    return logits, choices, splits


def probes(model, pilots, cuts, facts):
    rows, ids = pilots
    q = np.repeat([r['target']-1 for r in rows], 2)
    tokens = ids[:, :, 0].flatten(0, 1).long().cuda()
    b = np.arange(len(q))

    def read(u):
        bank, x, _ = search.setup_bank(model, u, b, q)
        return route(model, bank, x, cuts, facts)[:2]

    outputs, decisions = read(tokens)
    mask = torch.arange(8192, device='cuda')[None] > torch.as_tensor(q, device='cuda')[:, None]
    edited = torch.where(mask, (tokens+137)%256, tokens)
    after, same = read(edited)
    edited[b, q] ^= 15
    visible, _ = read(edited)
    for arm, y in outputs.items():
        facts['future'].append(float((y-after[arm]).abs().max()))
        if arm in same:
            assert np.array_equal(same[arm], decisions[arm])
    facts['visible'].append(float((after['Base']-visible['Base']).abs().max()))
    for arm in ('Base', 'Full'):
        diff = (fid.native(model, arm, tokens, q)-outputs[arm]).abs().amax(-1)
        facts['native'].extend(diff.tolist())


def bind(cache, archive, prior, front, scattered, paths):
    meta, cases, pilot, _ = search.bind(cache, archive, prior, front, scattered)
    assert digest(SPEC.with_suffix('.md')) == frozen.load(SPEC)['plan_sha256']
    assert digest(paths/'verified.json') == digest(paths/'scores.json') == fid.F236
    reference = frozen.load(paths/'verified.json')
    assert reference['setup'] == digest(paths/'setup.json')
    source = frozen.load(paths/'setup.json')
    assert source['code'] == frozen.sources(*source['code'])
    assert source['stream'] == meta['stream'] and source['weights'] == meta['weights']
    assert shift.admitted(frozen.load(search.SPEC), source['observations'])
    meta['code'].update(frozen.sources('path_gate', 'audit243', 'path_fidelity', 'audit239'))
    meta.update(spec_sha256=digest(SPEC), f236=fid.F236, validation=frozen.STREAM['validation'])
    cal = torch.from_numpy(frozen.inputs(cache, archive)[:16*8192].reshape(16, 8192))
    docs = torch.from_numpy(frozen.inputs(cache, archive, 'report')[256*8192:288*8192].reshape(32, 8192))
    return meta, cases, pilot, reference['results'], cal, docs


def preflight(archive, pilots, reference, calibration):
    facts, limits = defaultdict(list), {}
    for s, older in reference.items():
        model = search.tree.install(frozen.frozen(archive, int(s)), 'Recent')
        limits[s], vals = calibrate(model, calibration)
        facts['key_gain'].append(older['Key4']['both']-older['Base']['both'])
        facts['calibration'].extend((np.isfinite(vals[0]).sum(0)//10).tolist())
        for name, (i, p) in GATES.items():
            selected = vals[i, np.isfinite(vals[0, :, 0])]
            facts['thresholds'].extend(audit243.threshold_errors(selected, p, limits[s][name]))
        probes(model, pilots, limits[s], facts)
    return dict(observations=shift.observations(frozen.load(SPEC), facts), limits=limits)


def cost(result, choices, splits):
    for arm, active in choices.items():
        usage = result[arm]
        usage['opens'] += int(active.sum())
        usage['eligible'] += int(choices['Key4'].sum())
        usage['splits'] += int((splits*active).sum())
        usage['queries'] += len(active)
        usage['any'] += int(active.any(1).sum())


def names(m, cases, cuts, verify):
    rows, inputs = cases
    scores = defaultdict(list)
    costs = defaultdict(lambda: defaultdict(int))
    for i in range(0, len(rows), 2):
        tokens = inputs[i:i+2].flatten(0, 2).long().cuda()
        batch, q, _, _ = search.requests(rows[i:i+2])
        bank, x, _ = search.setup_bank(m, tokens, batch, q)
        logits, choices, splits = route(m, bank, x, cuts)
        cost(costs, choices, splits)
        labels = tokens[batch, np.array(q)+1]
        for arm, y in logits.items():
            scores[arm].append(search.reduce_scores(y, labels, batch, 2, verify))
    return {a: dict(costs[a], scores=np.concatenate(parts).tolist()) for a, parts in scores.items()}


def text(m, passages, cuts, verify):
    records = []
    for row, passage in enumerate(passages, 256):
        x, z = path.layers(m, passage[None].long().cuda())
        cols = defaultdict(list)
        costs = defaultdict(lambda: defaultdict(int))
        for pos in np.array_split(positions(row), 4):
            bank = path.Archive(z, np.zeros_like(pos), pos)
            all_logits, choices, splits = route(m, bank, x[0, pos], cuts)
            cost(costs, choices, splits)
            label = passage[pos+1].long()
            for arm, logits in all_logits.items():
                if verify:
                    arr = audit243.measures(logits.cpu().numpy(), all_logits['Full'].cpu().numpy(),
                                            label.numpy())
                else:
                    loss = -logits.double().log_softmax(-1).gather(1, label.cuda()[:, None])[:, 0]
                    js = fid.js(logits, all_logits['Full'])
                    agree = logits.argmax(-1) == all_logits['Full'].argmax(-1)
                    arr = torch.stack([loss/np.log(2.), js, agree], 1).cpu().numpy()
                cols[arm].append(arr)
        records.append({a: dict(costs[a], bpb=float(bpb), js=float(js), agree=float(agree))
                        for a, parts in cols.items()
                        for bpb, js, agree in [np.concatenate(parts).mean(0)]})
    return records


def analyze(docs, cases, rows, older):
    rng = np.random.default_rng(243)
    stories = rng.integers(0, len(rows), (5000, len(rows)))
    passages = rng.integers(0, len(docs), (5000, len(docs)))

    def values(a, k):
        return np.array([v[a][k] for v in docs])

    summary = {}
    for a, case in cases.items():
        s = np.array(case['scores'])
        if a in ('Key4', 'Base', 'Full'):
            np.testing.assert_allclose(s, older[a]['scores'], rtol=0, atol=.001)
            assert np.array_equal(audit243.wins(s), audit243.wins(older[a]['scores']))
        r = summary[a] = shift.describe(s, rows)
        r['vs'] = shift.paired(s, np.array(cases['Base']['scores']), stories)
        for k in ('bpb', 'js', 'agree'):
            r[k] = float(values(a, k).mean())
        for key, ctrl, metric in [('rotate_ci','Rotate','js'), ('base_ci','Base','js'),
                                  ('loss_ci','Base','bpb')]:
            delta = values(ctrl, metric)-values(a, metric)
            r[key] = np.percentile(delta[passages].mean(1), [2.5, 97.5]).tolist()
        if a!='Full':
            r['ordinary_share'] = float(values(a, 'opens').sum()/values(a, 'eligible').sum())
            r['ordinary_any'] = float(values(a, 'any').sum()/values(a, 'queries').sum())
            r['ordinary_dots'] = float(values(a, 'splits').sum()/(2*values(a, 'queries').sum()))
            r['name_share'] = case['opens']/case['eligible']
            r['name_dots'] = case['splits']/(2*case['queries'])
        print(a, r['both'], r.get('ordinary_share'), r['bpb'], r['js'], flush=True)
    peak, base, key = [summary[a] for a in ('Peak', 'Base', 'Key4')]
    checks = dict(budget=peak['ordinary_share']<=.125,
                  names=(key['both']>base['both'] and peak['vs']['ci'][0]>0 and
                         peak['both']-base['both']>=.7*(key['both']-base['both'])),
                  fidelity=(base['js']>key['js'] and peak['rotate_ci'][0]>0 and
                            base['js']-peak['js']>=.5*(base['js']-key['js'])),
                  loss=peak['bpb']-base['bpb']<=.005)
    audit243.check(docs, cases, summary, all(checks.values()))
    return dict(summary=summary, checks=checks, passages=docs, names=cases)


@torch.inference_mode()
def main(mode, out, cache, archive, *sources):
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    meta, cases, pilot, older, cal, docs = bind(cache, archive, *sources)
    out.mkdir(parents=True, exist_ok=True)
    spec = frozen.load(SPEC)
    setup = out/'setup.json'
    if mode=='preflight':
        stats = preflight(archive, pilot, older, cal)
        write(setup, dict(**meta, **stats))
        print(stats['observations'])
        return
    assert mode in ('run', 'verify')
    saved = frozen.load(setup)
    assert all(saved[k]==v for k, v in meta.items())
    assert shift.admitted(spec, saved['observations'])
    verify = mode=='verify'
    before = frozen.load(out/'scores.json') if verify else None
    results = {}
    for s, cuts in saved['limits'].items():
        m = search.tree.install(frozen.frozen(archive, int(s)), 'Recent')
        assert calibrate(m, cal)[0]==cuts
        passages = text(m, docs, cuts, verify)
        spells = names(m, cases, cuts, verify)
        if verify:
            old = before['results'][s]
            for new, ref in [*zip(passages, old['passages'], strict=True), (spells, old['names'])]:
                for arm, cell in ref.items():
                    for k, val in cell.items():
                        np.testing.assert_allclose(new[arm][k], val, rtol=0, atol=1e-6)
            passages, spells = old['passages'], old['names']
        results[s] = analyze(passages, spells, cases[0], older[s])
        print(s, results[s]['checks'], flush=True)
    ok = all(all(r['checks'].values()) for r in results.values())
    payload = dict(setup=digest(setup), results=results, decision='success' if ok else 'negative')
    if verify:
        assert payload==before
    write(out/('verified.json' if verify else 'scores.json'), payload)


if __name__=='__main__':
    main(sys.argv[1], *map(Path, sys.argv[2:]))
