"""F105. Replay F100 Check with one or two consecutive failures before sleep."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

import access_backup as old

CONTROL = '9069abb8d5efec1a7bc3f81a15a528c06fdeca406f4eed4acefb10c2b5cb0492'
ARMS = {'one': 1, 'two': 2}
VISITS = ('online', *old.SKILLS)


@dataclass(frozen=True)
class State:
    prob: tuple
    blocks: int = 0
    awake: bool = False
    failures: int = 0


def play(state, phase, patience, raw, never, parent):
    """Changes apply after each completed check, including across return boundaries."""
    assert patience in (1, 2) and phase in old.PHASES
    assert len(raw) == len(never) and len(raw) % 8 == 0
    clock = state.blocks + np.arange(len(raw)//8) - phase//8
    checks = (clock >= 0) & (clock % 4 == 0)
    base = never.reshape(-1, 8)[checks]
    sample = raw[:, 2].reshape(-1, 8)[checks]
    gains = (base - sample).mean(1)
    assert np.isfinite(gains).all()
    awake, failures = state.awake, state.failures
    decisions = [awake]
    for gain in gains:
        if gain > old.LIMIT:
            awake, failures = True, 0
        elif awake:
            failures += 1
            if failures >= patience:
                awake, failures = False, 0
        decisions.append(awake)
    active = np.asarray(decisions)[np.cumsum(checks) - checks]
    losses, prob = old.route(state.prob, raw, active, parent)
    return (State(prob, state.blocks + len(clock), awake, failures),
            dict(active=active, check=checks, loss=losses))


def inputs(source, item):
    parent = item['arms']['reference']['parent']
    raw = source['reference_bits'].reshape(-1, 3)
    early = raw[:old.OFFSET]
    _, prior = old.route((*source['prior'], 0.), early, np.zeros(len(early)//8, bool), parent)
    stream = old.ordered(raw[old.OFFSET:], parent)
    never, final = old.route(prior, stream, np.zeros(len(stream)//8, bool), parent)
    old.check(never, source['share_online'].ravel()[old.OFFSET:])
    visits = {}
    for skill in old.SKILLS:
        rows = source['reference_test_H'][:4096] if skill == 'H' else source['reference_ret_'+skill]
        rows = old.ordered(rows.reshape(32, 128, 3), parent)
        baseline = [old.route(final, row, np.zeros(16, bool), parent)[0] for row in rows]
        visits[skill] = list(zip(rows, baseline, strict=True))
    return State(prior), stream, never, visits, parent


def replay(data, patience):
    initial, stream, never, visits, parent = data
    runs = []
    for phase in old.PHASES:
        state, online = play(initial, phase, patience, stream, never, parent)
        trace = {'online_'+k: v for k, v in online.items()}
        for skill, rows in visits.items():
            results = [play(state, phase, patience, row, base, parent)[1] for row, base in rows]
            for field in online:
                trace[skill+'_'+field] = np.stack([r[field] for r in results])
        runs.append(trace)
    return {k: np.stack([r[k] for r in runs]) for k in runs[0]}


def compare_reference(trace, old_trace, control):
    for i, phase in enumerate(old.PHASES):
        arm = 'check'+str(phase)
        for visit in VISITS:
            name = arm + '_' + ('' if visit == 'online' else visit+'_')
            old.check(trace[visit+'_loss'][i], old_trace[name+'cost'])
            np.testing.assert_array_equal(trace[visit+'_active'][i], old_trace[name+'active'])
            if visit == 'online':
                np.testing.assert_array_equal(trace['online_check'][i], old_trace[name+'check'])
            else:
                paid = (trace[visit+'_active'][i] | trace[visit+'_check'][i]).sum()*8
                assert paid == control['arms'][arm][visit+'_paid']


def summarize(trace, always, prefix):
    gaps, by_phase, paid, means = {}, {}, {}, {}
    for visit in VISITS:
        start = (prefix-16)*128 if visit == 'online' else 0
        costs = trace[visit+'_loss'][..., start:]
        active, checks = (trace[visit+'_'+k][..., start//8:] for k in ('active', 'check'))
        target = always['always_'+('' if visit == 'online' else visit+'_')+'cost'][..., start:]
        delta = (costs-target).reshape(len(old.PHASES), -1).mean(1)
        by_phase[visit] = delta.tolist()
        gaps[visit] = float(delta.mean())
        paid[visit] = ((active | checks).reshape(len(old.PHASES), -1).sum(1)*8).tolist()
        if visit != 'online':
            means[visit] = [float(costs[..., :k].mean()) for k in old.CUTS]
        else:
            assert costs.shape == (4, 512*128)
            means[visit] = float(costs.mean())
    paid_fraction = sum(paid['online'])/(4*512*128)
    g = np.repeat(trace['G_active'], 8, axis=-1)
    seen = np.maximum.accumulate(g, axis=-1)
    extra = trace['G_loss'] - always['always_G_cost']
    parts = [float((extra*mask).mean()) for mask in (~seen, g, seen & ~g)]
    old.check(sum(parts), gaps['G'])
    return dict(gaps=gaps, by_phase=by_phase, costs=means, paid=paid, paid_fraction=paid_fraction,
                passed=max(gaps.values()) <= old.LIMIT and paid_fraction <= .5,
                first=np.where(seen[..., -1], g.argmax(-1), -1).ravel().tolist(),
                interrupted=int((seen & ~g).any(axis=-1).sum()), parts=parts)


def checked(root, expected):
    manifest = root/'SHA256SUMS'
    assert old.digest(manifest) == expected
    hashes = {name: h for h, name in (line.split() for line in manifest.read_text().splitlines())}

    def verified(name):
        assert old.digest(root/name) == hashes[name], name
        return root/name
    return verified


def totals(cases, arm):
    all_rows = [case[arm] for case in cases.values()]
    conflicts = [case[arm] for case in cases.values() if case['change'] == 'io']
    assert len(all_rows) == 12 and len(conflicts) == 4
    first = np.array([r['first'] for r in conflicts])
    return dict(passed=sum(r['passed'] for r in all_rows),
                quality=sum(max(r['gaps'].values()) <= old.LIMIT for r in all_rows),
                budget=sum(r['paid_fraction'] <= .5 for r in all_rows),
                paid=sum(sum(r['paid']['online']) for r in all_rows),
                swap_G=np.mean([r['costs']['G'] for r in conflicts], axis=0).tolist(),
                swap_G_paid=sum(sum(r['paid']['G']) for r in conflicts),
                swap_online_paid=sum(sum(r['paid']['online']) for r in conflicts),
                voted=int((first >= 0).sum()), immediate=int((first == 0).sum()),
                median_wait=float(np.median(first[first >= 0])),
                interrupted=sum(r['interrupted'] for r in conflicts),
                parts=np.mean([r['parts'] for r in conflicts], axis=0).tolist())


def run(source, control, out):
    f98, f100 = checked(source, old.MANIFEST), checked(control, CONTROL)
    initial = json.loads(f98('summary.json').read_text())
    prior = json.loads(f100('backup/summary.json').read_text())
    assert initial['seed'] == 2701 and prior['source'] == old.MANIFEST and prior['eligible']
    assert initial['cases'].keys() == prior['cases'].keys()
    folder = out/'traces'
    folder.mkdir(parents=True, exist_ok=False)
    cases = {}
    for key, item in initial['cases'].items():
        case = cases[key] = dict(change=item['change'])
        base = prior['cases'][key]
        with np.load(f98(key+'.npz')) as z:
            data = inputs(z, item)
        with np.load(f100('backup/'+key+'.npz')) as z:
            ref = dict(z)
        if item['change'] == 'io':
            assert (ref['never_G_cost']-ref['always_G_cost']).mean() > old.LIMIT
        records = {}
        for arm, length in ARMS.items():
            trace = replay(data, length)
            if arm == 'one':
                compare_reference(trace, ref, base)
            case[arm] = summarize(trace, ref, item['prefix'])
            if arm == 'one':
                for k, v in base['stats']['check']['gaps'].items():
                    old.check(case[arm]['gaps'][k], v)
                old.check(case[arm]['paid_fraction'], base['stats']['check']['paid_fraction'])
                assert case[arm]['passed'] == base['passed']['check']
            records.update({arm+'_'+k: v for k, v in trace.items()})
        np.savez_compressed(folder/(key+'.npz'), **records)
        print(key, case['two']['gaps'], case['two']['paid_fraction'], case['two']['passed'])
    counts = {arm: totals(cases, arm) for arm in ARMS}
    assert counts['one']['passed'] == 8 and counts['one']['interrupted'] == 226
    adopt = counts['two']['passed'] == 12 and counts['two']['swap_G'][-1] < counts['one']['swap_G'][-1]
    result = dict(cases=cases, totals=counts, adopt=adopt, seed=initial['seed'], cuts=old.CUTS,
                  phases=old.PHASES, source=old.MANIFEST, control=CONTROL,
                  files={p.name: old.digest(p) for p in (Path(__file__), Path(old.__file__))})
    print(counts, 'adopt', adopt)
    (out/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('source', 'control', 'out'):
        parser.add_argument('--'+arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
