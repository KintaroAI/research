"""F172. Reconstruct both paired decisions from CPU-readable timing logs."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


SEEDS = (1461, 1462)
ARMS = ('Dense512', 'Dense768', 'Dense1024', 'Cycle256x2048')
ORDER = tuple(f'{arm}-{seed}' for seed in SEEDS for arm in ARMS)
OPS = ('prefill', 'decode')


def check_trials(trials):
    assert set(trials) == set(ORDER)
    for name, trial in trials.items():
        arm = name.split('-')[0]
        d = 2048 if arm == 'Cycle256x2048' else int(arm[5:])
        assert trial['kv_bytes'] == 4*2*512*d*2
        assert 0 < trial['changed'] < math.inf and 0 < trial['ablation'] < math.inf
        assert 0 <= trial['max_probability'] <= .05 and 0 <= trial['variation'] <= .05
        assert 0 <= trial['graph'] <= 1e-5


def analyze(timing):
    assert tuple(timing['order']) == ORDER and len(timing['rounds']) == 8
    assert type(timing['replays']) is int and timing['replays'] == 32
    samples = {name: {op: [] for op in OPS} for name in ORDER}
    for i, row in enumerate(timing['rounds']):
        assert tuple(row['order']) == ORDER[i:]+ORDER[:i]
        assert set(row['times']) == set(ORDER)
        for name, ops in row['times'].items():
            assert set(ops) == set(OPS)
            for op, values in ops.items():
                assert len(values) == 5
                assert all(type(x) in (int, float) and 0 < x < math.inf for x in values)
                samples[name][op].append(values)
    # Values are means for one replay. Pool 40 per operation for absolute times.
    times = {}
    all_ms = []
    for name, model in samples.items():
        times[name] = {}
        for op, blocks in model.items():
            pooled = [v for group in blocks for v in group]
            assert len(pooled) == 40
            times[name][op] = median(pooled)
            all_ms.extend(pooled)
    assert len(all_ms) == 640
    pairs = []
    ratios = {}
    for seed in SEEDS:
        baseline, candidate = samples[f'Dense768-{seed}'], samples[f'Cycle256x2048-{seed}']
        ratios[str(seed)] = {}
        for op in OPS:
            per_round = [median(a)/median(b) for a, b in zip(baseline[op], candidate[op], strict=True)]
            assert all(0 < v < math.inf for v in per_round)
            ratios[str(seed)][op] = per_round
        prefix, cached = ratios[str(seed)]['prefill'], ratios[str(seed)]['decode']
        pairs.append(dict(seed=seed, prefill=median(prefix), decode=median(cached),
                          wins=sum(x > 1 for x in cached), losses=sum(x < 1 for x in cached)))
    decision = 'unresolved'
    if all(p['decode'] >= 1.10 and p['wins'] >= 7 for p in pairs):
        decision = 'faster'
    elif all(p['decode'] <= 1/1.10 and p['losses'] >= 7 for p in pairs):
        decision = 'slower'
    return dict(summary=dict(decision=decision, pairs=pairs), times=times, by_round=ratios,
                rounds=8, groups=len(all_ms), replays=len(all_ms)*32,
                event_ms=math.fsum(all_ms)*32)


def verify(out):
    setup_bytes = (out/'setup.json').read_bytes()
    timing_bytes = (out/'timing.json').read_bytes()
    setup, timing = json.loads(setup_bytes), json.loads(timing_bytes)
    assert timing['setup'] == sha256(setup_bytes).hexdigest()
    assert timing['device'] == setup['device'] and setup['device']
    assert type(timing['seconds']) in (int, float) and 0 < timing['seconds'] <= 120
    check_trials(setup['trials'])
    check_trials(timing['checks'])
    result = analyze(timing)
    assert result['summary'] == timing['summary'], 'inconsistent driver summary'
    assert result['event_ms'] <= 1000*timing['seconds'], 'event totals exceed elapsed time'
    result.update(setup=timing['setup'], timing=sha256(timing_bytes).hexdigest(),
                  device=setup['device'])
    target = out/'verified.json'
    tmp = target.with_suffix('.partial')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.replace(target)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F172 requires Python assertions enabled')
    report = verify(Path(sys.argv[1]))
    for name, times in report['times'].items():
        print(name, 'ms', times)
    print(report['summary'])
