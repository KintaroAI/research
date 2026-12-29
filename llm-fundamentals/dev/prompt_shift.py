"""F217. Replay F212 late in a real 8K history, with the original gap."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import math
import operator
import re
import sys
import time
from unittest.mock import patch

import numpy as np
import torch

import audit217
import prompt_retry as retry
from crossed_graph import digest, write

names, frozen = retry.names, retry.frozen
SPEC = frozen.HERE.parent / 'tasks/00205-prompt-shift.json'
T, SHIFT, FIRST = 8192, 6144, 512
SEEDS = ('1461', '1462')
MODES = ('Base', 'Ask', 'Stale')
ARMS = ('Dense', *(b + a for b in retry.BASES for a in MODES))
GAPS = {'medium': slice(0, 128), 'far': slice(128, 256)}


@contextmanager
def capacity(n):
    """The F212 reader and work counter consult retry.T at call time."""
    with names.normalized(capacity=n), patch.object(retry, 'T', n):
        yield


def move(rows, ids, report, start=FIRST):
    """No model sees the distractor counts or earlier mention locations."""
    n = len(rows)
    if ids.shape != (n, 2, 2, T-SHIFT) or ids.dtype != torch.uint8:
        raise ValueError('expected the F212 uint8 fixture')
    block = report[start*T:(start+n)*T].reshape(n, T)[:, :SHIFT].copy()
    block[:, -2:] = 10  # F146 story_corpus.prepare puts two newlines between stories.
    changed = []
    for i, r in enumerate(rows):
        previous = block[i].tobytes().lower()
        counts = [len(re.findall(rb'\b' + re.escape(word.lower().encode('ascii')) + rb'\b',
                                 previous)) for word in r['pair']]
        changed.append(dict(r, first=SHIFT+r['first'], target=SHIFT+r['target'],
                            report_row=start+i, prefix_counts=counts))
    prefix = torch.from_numpy(block)[:, None, None].expand(n, 2, 2, SHIFT)
    return changed, torch.cat([prefix, ids], -1)


def groups(rows):
    out = {}
    for gap, ix in GAPS.items():
        a, b = np.array([r['prefix_counts'] for r in rows[ix]], dtype=int).T
        out[gap] = dict(neither=int(((a == 0) & (b == 0)).sum()),
                        only_a=int(((a > 0) & (b == 0)).sum()),
                        only_b=int(((a == 0) & (b > 0)).sum()),
                        both=int(((a > 0) & (b > 0)).sum()),
                        occurrences=[int(a.sum()), int(b.sum())])
    return out


def bind(cache, archive, prior, recall, reference):
    meta, f195, original = retry.bind(cache, archive, prior, recall)
    source = frozen.load(reference/'setup.json')
    old = frozen.load(reference/'verified.json')
    assert all(source[k] == v for k, v in meta.items())
    assert old['setup'] == digest(reference/'setup.json')
    assert digest(reference/'scores.json') == digest(reference/'verified.json')
    assert frozen.load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    report = frozen.inputs(cache, archive, 'report')
    rows, ids = original
    assert len(rows) == 256 and all(r['group'] == i//128+2 for i,r in enumerate(rows))
    for s in SEEDS:
        for arm in ARMS:
            fit = old['results'][s][arm]
            x = np.array(fit['scores'])
            assert x.shape == (256, 2, 2) and np.isfinite(x).all()
            for group, sl in GAPS.items():
                assert names.measure(x[sl], rows[sl]) == fit[group]
    moved, packed = move(rows, ids, report)
    stream = sha256(packed.numpy()).hexdigest()
    # The upstream F195 check already rebuilt the unshifted data by two paths.
    checks = audit217.check_inputs(rows, ids.numpy(), moved, report, stream)
    meta.update(retry_spec=meta['spec_sha256'], spec_sha256=digest(SPEC),
                original=digest(reference/'verified.json'), stream=stream,
                fixture=digest(prior/'setup.json'), rows=moved, groups=groups(moved))
    meta['code'].update(frozen.sources('prompt_shift', 'audit217', 'crossed_graph'))
    return meta, f195, old, original, (moved, packed), checks


def reader(model, arm, rows, direct=False):
    if arm == 'Dense':
        return model
    if arm not in ARMS:
        raise ValueError(arm)
    base = next(b for b in retry.BASES if arm.startswith(b))
    return retry.Reader(model, base, arm[len(base):], rows, direct=direct)


def score(model, arm, rows, ids, independent=False):
    m = reader(model, arm, rows)
    device = model.embed.weight.device
    if independent:
        raw = names.audit.log_scores(m, rows, ids.numpy(), False, device)
    else:
        raw = names.probe.score(m, rows, ids, device=device)
    assert raw.shape == (len(rows), 2, 2) and np.isfinite(raw).all()
    if arm != 'Dense':
        assert m.index == 4*len(rows)
    return raw


def timed(model, arm, rows, ids):
    score(model, arm, rows[:2], ids[:2])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    raw = score(model, arm, rows, ids)
    torch.cuda.synchronize()
    return raw, dict(seconds=time.perf_counter()-start,
                     peak_mib=torch.cuda.max_memory_allocated()/2**20)


def capture(model, arm, rows, tokens):
    """External pilot diagnostics. Hooks collect earlier K/V but return nothing."""
    b, t = tokens.shape
    idx = torch.arange(b, device=tokens.device)[:, None]
    first = torch.tensor([r['first'] for r in rows], device=tokens.device).repeat_interleave(4)
    lengths = torch.tensor([len(r['pair'][0]) for r in rows], device=tokens.device).repeat_interleave(4)
    positions = first[:, None]+torch.arange(4, device=tokens.device)
    source, expected, errors = [], [], []
    instance = reader(model, arm, rows)
    extra = arm != 'Dense' and instance.size
    if extra:
        pos = instance.positions[:, None]+torch.arange(instance.size, device=tokens.device)

    def observe(_, args, projected):
        z = projected.unflatten(-1, (-1, 3, 64))
        values = z[idx, positions, :, 1:, :]
        valid = (positions < first[:, None]+lengths[:, None])
        source.append(values.masked_fill(~valid[:, :, None, None, None], 0))
        if extra:
            dummy = projected.new_zeros((b, t, model.width))
            y = retry.access(z, dummy, instance.positions, instance.size, direct=True)
            expected.append(y[idx, pos])

    def check(_, args):
        if extra:
            errors.append((args[0][idx, pos]-expected[-1]).abs().max())

    hooks = []
    try:
        for layer in model.layers:
            hooks.append(layer.qkv.register_forward_hook(observe))
            hooks.append(layer.out.register_forward_pre_hook(check))
        result = instance(tokens)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(source) == 4 and len(errors) == (4 if extra else 0)
    # Two stories, four candidate sequences, all layers and source positions.
    states = torch.stack(source, 1).unflatten(0, (len(rows), 4))
    return result, states, float(torch.stack(errors).max()) if errors else None


def pilots(rows, ids):
    def same(r):
        return r['pair'][0][0] == r['pair'][1][0]
    indexes = [next(i for i,r in enumerate(rows) if r['group'] == g and same(r) == flag)
               for g,flag in ((2,True), (3,False))]
    return [rows[i] for i in indexes], ids[indexes], indexes


def pilot_checks(model, rows, ids):
    """Check the scheduled calls at each layer and all legally scored logits."""
    device = model.embed.weight.device
    tokens = ids.flatten(0, 2).to(device=device, dtype=torch.long)
    target = torch.tensor([r['target'] for r in rows], device=device).repeat_interleave(4)
    width = torch.tensor([len(r['pair'][0]) for r in rows], device=device).repeat_interleave(4)
    offsets = torch.arange(4, device=device)
    scored = target[:, None] + torch.minimum(offsets, width[:, None]-1) - 1
    batch = torch.arange(len(tokens), device=device)
    positions = torch.arange(T, device=device)
    states, checks = {}, {}
    for arm in ARMS:
        logits, states[arm], direct = capture(model, arm, rows, tokens)
        info = checks[arm] = {}
        assert torch.isfinite(logits).all() and torch.isfinite(states[arm]).all()
        if arm == 'SearchBase':
            # F189 works one sequence at a time. Check both pilots.
            gaps = []
            for i in (0, 4):
                x = retry.search_transfer.forward(model, tokens[i], 'Key')
                gaps.append(float((x[scored[i]]-logits[i, scored[i]]).abs().max()))
            info['base'] = max(gaps)
        if direct is not None:
            reference = reader(model, arm, rows, direct=True)(tokens)
            ix = batch[:, None], scored
            info['retry'] = max(direct, float((reference[ix]-logits[ix]).abs().max()))
        before, after = [], []
        for location in (scored+1).T:
            edited = torch.where(positions >= location[:, None], (tokens+99) % 256, tokens)
            new = reader(model, arm, rows)(edited)
            d = (new[batch, location-1]-logits[batch, location-1]).abs().amax(1)
            e = (new[batch, location]-logits[batch, location]).abs().amax(1)
            before.append(float(d.max()))
            after.append(float(e.min()))
        info.update(future=max(before), visible=min(after))
        raw = score(model, arm, rows, ids)
        ref = score(model, arm, rows, ids, independent=True)
        info['score'] = float(np.max(abs(raw-ref)))
    for base in retry.BASES:
        baseline = states[base+'Base']
        diff = (baseline-states['Dense']).abs()
        # Each value covers both contexts and candidates in one pilot.
        checks[base+'Base']['initial'] = diff[:, :, 0].flatten(1).amax(1).tolist()
        checks[base+'Base']['changed'] = diff[:, :, 3].flatten(1).amax(1).tolist()
        for kind in ('Ask', 'Stale'):
            d = (states[base+kind]-baseline).abs()
            checks[base+kind]['untouched'] = d.flatten(1).amax(1).tolist()
    return checks


def observations(spec, samples):
    rules = spec['input'] + spec['control'] + spec['measurement']
    assert set(samples) == {r['group'] for r in rules}
    result = []
    for rule in rules:
        values = samples[rule['group']]
        assert np.isfinite(values).all()
        fn = {'errors':sum, 'max':max, 'min':min}[rule['metric']]
        result.append(dict(group=rule['group'], metric=rule['metric'],
                           value=float(fn(values)), count=len(values)))
    return result


def admitted(spec, obs):
    ops = {'<=':operator.le, '>=':operator.ge, '==':operator.eq, '>':operator.gt}
    for rule, fact in zip(spec['input']+spec['control']+spec['measurement'], obs, strict=True):
        if not (rule['group'] == fact['group'] and rule['metric'] == fact['metric']
                and fact['count'] >= rule['min_count'] and math.isfinite(fact['value'])
                and ops[rule['op']](fact['value'], rule['limit'])):
            return False
    return True


def preflight(out, archive, f195, old, original, shifted, inputs):
    from collections import defaultdict
    samples = defaultdict(list)
    # check_inputs in bind has already checked all four versions individually.
    samples['shift'] = inputs
    draws = np.random.default_rng(217).integers(0, 128, size=(5000, 128))
    probes, dense = {}, {}
    for s in SEEDS:
        model = frozen.frozen(archive, int(s))
        with capacity(2048):
            previous = score(model, 'Dense', *original)
            native = np.array(f195['fits']['Dense-'+s]['scores'])[256:512]
            samples['paired'].extend((retry.src.pairs(previous) != retry.src.pairs(native)).astype(int))
            samples['trim'].extend(abs(previous-native).max((1, 2)))
            short, x, ix = pilots(*original)
            for arm in ARMS:
                y = score(model, arm, short, x)
                expected = np.array(old['results'][s][arm]['scores'])[ix]
                samples['original'].extend(abs(y-expected).max((1, 2)))
                np.testing.assert_array_equal(retry.src.pairs(y), retry.src.pairs(expected))
        rows, ids = shifted
        small, x, selected = pilots(rows, ids)
        assert selected == ix
        probes[s] = pilot_checks(model, small, x)
        for diagnostic in probes[s].values():
            for key, values in diagnostic.items():
                samples[key].extend(values if isinstance(values, list) else [values])
        raw, timing = timed(model, 'Dense', rows, ids)
        ref = score(frozen.frozen(archive, int(s)), 'Dense', rows, ids, independent=True)
        samples['dense'].extend(abs(raw-ref).max((1, 2)))
        previous_fit = old['results'][s]['Dense']
        dense[s] = record(rows, raw, timing, previous_fit, draws)
        audit217.check_record(dense[s], previous_fit, rows, draws)
        medium = dense[s]['medium']
        samples['both'].append(medium['both'])
        samples['effect'].append(medium['median'])
        print('shifted Dense', s, medium['both'], dense[s]['far']['both'], medium['median'], flush=True)
    write(out/'dense.json', dense)
    return dict(observations=observations(frozen.load(SPEC), samples), pilots=selected,
                checks=probes, dense=digest(out/'dense.json'))


def describe(raw, rows):
    """Bits per complete candidate. Both changed and original contexts count."""
    if not len(rows):
        return {'n': 0}
    stats = names.measure(raw, rows)
    good = raw.diagonal(axis1=1, axis2=2)
    other = raw[:, :, ::-1].diagonal(axis1=1, axis2=2)
    return dict(stats, correct_bits=float(-good.mean()), other_bits=float(-other.mean()))


def paired(a, b, draws):
    aa, bb = map(retry.src.pairs, (a, b))
    diff = aa-bb
    ci = np.percentile(diff[draws].mean(1), [2.5, 97.5])
    return dict(gain=float(diff.mean()), ci=ci.tolist(),
                won=int((diff > 0).sum()), lost=int((diff < 0).sum()),
                shared=int((aa & bb).sum()))


def record(rows, scores, timing, old, draws):
    previous = np.asarray(old['scores'])
    r = dict(scores=scores.tolist(), timing=timing)
    for label, sl in GAPS.items():
        subset, raw = rows[sl], scores[sl]
        same = np.array([q['pair'][0][0] == q['pair'][1][0] for q in subset])
        prior = np.array([any(q['prefix_counts']) for q in subset])
        flags = {'same':same, 'different':~same, 'prior':prior, 'clear':~prior}
        split = {k:describe(raw[f], [q for q,v in zip(subset, f) if v]) for k,f in flags.items()}
        r[label] = dict(describe(raw, subset), splits=split,
                        unshifted=describe(previous[sl], subset),
                        versus_original=paired(raw, previous[sl], draws))
    return r


def comparison(records, base, draws):
    result = {}
    for gap, sl in GAPS.items():
        ask = records[base+'Ask']
        n = records['Dense'][gap]['both']
        count = ask[gap]['both']
        info = result[gap] = dict(fraction=count/n if n else None)
        for arm in ('Dense', base+'Base', base+'Stale'):
            info[arm] = paired(np.asarray(ask['scores'])[sl],
                               np.asarray(records[arm]['scores'])[sl], draws)
        if gap == 'medium':
            gates = dict(recall=5*count >= 4*n, effect=ask[gap]['median'] > 0,
                         base=info[base+'Base']['ci'][0] > 0, stale=info[base+'Stale']['ci'][0] > 0)
            info.update(gates=gates, passed=all(gates.values()))
    return result


def summary(results, draws):
    starts = {s:{b:comparison(results[s], b, draws) for b in retry.BASES} for s in SEEDS}
    def judge(base):
        ok = all(starts[s][base]['medium']['passed'] for s in SEEDS)
        return 'success' if ok else 'negative'
    return dict(starts=starts, decision=judge('Local'), search=judge('Search'))


def work(rows):
    if retry.T != T:
        raise RuntimeError('select the 8192-byte reader before counting work')
    regular = {b:retry.routine(b, T) for b in retry.BASES}
    regular['Dense'] = dict(legal=T*(T+1)//2, allocated=T*T, visited=0, rank_slots=0)
    extra = {a:dict(retry.extra(a, rows),
                    by_gap={g:retry.extra(a, rows[sl])['legal'] for g,sl in GAPS.items()})
             for a in MODES}
    return dict(regular=regular, retry=extra, cache_bytes=T*256*2*4*4,
                sequences=4*len(rows), batch=8, layers=4, heads=4)


@torch.inference_mode()
def main(mode, out, cache, archive, prior, recall, reference):
    if not __debug__:
        raise RuntimeError('checks required')
    out.mkdir(parents=True, exist_ok=True)
    meta, f195, old, original, shifted, inputs = bind(cache, archive, prior, recall, reference)
    gate = out/'setup.json'
    if mode == 'preflight':
        evidence = preflight(out, archive, f195, old, original, shifted, inputs)
        write(gate, dict(**meta, **evidence))
        print(evidence['observations'], flush=True)
        return
    assert mode in ('run', 'verify')
    setup = frozen.load(gate)
    assert all(setup[k] == v for k,v in meta.items())
    assert admitted(frozen.load(SPEC), setup['observations']), 'failed prerequisite'
    assert setup['dense'] == digest(out/'dense.json')
    dense = frozen.load(out/'dense.json')
    replay = mode == 'verify'
    saved = frozen.load(out/'scores.json') if replay else None
    if replay:
        assert saved['setup'] == digest(gate)
    rows, ids = shifted
    draws = np.random.default_rng(217).integers(0, 128, size=(5000, 128))
    results = {}
    for s in SEEDS:
        model = frozen.frozen(archive, int(s))
        records = results[s] = {}
        for arm in ARMS:
            if arm == 'Dense':
                # Already run, independently rescored and hashed at admission.
                raw, timing = np.asarray(dense[s]['scores']), dense[s]['timing']
            elif replay:
                original_fit = saved['results'][s][arm]
                raw, timing = np.asarray(original_fit['scores']), original_fit['timing']
                other = score(model, arm, rows, ids, independent=True)
                np.testing.assert_allclose(other, raw, atol=1e-6, rtol=0)
            else:
                raw, timing = timed(model, arm, rows, ids)
            r = record(rows, raw, timing, old['results'][s][arm], draws)
            records[arm] = r
            print(s, arm, r['medium']['both'], r['far']['both'],
                  round(r['medium']['correct_bits'], 4), round(timing['seconds'], 3), flush=True)
    result = dict(setup=digest(gate), results=results, work=work(rows), summary=summary(results, draws))
    if replay:
        assert saved == result
        check = audit217.audit(out, cache, prior, reference, original[1].numpy())
        write(out/'audit.json', check)
        write(out/'verified.json', result)
    else:
        write(out/'scores.json', result)
    print(mode, result['summary']['decision'], 'Search', result['summary']['search'], flush=True)


if __name__ == '__main__':
    with capacity(T):
        main(sys.argv[1], *map(Path, sys.argv[2:]))
