"""F171 CPU review. Rebuild the seven paired latency rounds from event times."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


ORDER = ('Dense2048', 'Cycle2048', 'Fixed2048', 'Butterfly2048', 'Dense512',
         'Cycle256x2048', 'Layer256x2048')
OPERATIONS = ('prefill', 'decode')
BASELINES = ('Dense2048', 'Dense512')


def events(timing):
    """Each stored observation is already a 32-replay group mean in milliseconds."""
    assert tuple(timing['order']) == ORDER
    assert type(timing['replays']) is int and timing['replays'] == 32
    assert len(timing['rounds']) == 7
    for r, row in enumerate(timing['rounds']):
        assert tuple(row['order']) == ORDER[r:] + ORDER[:r], r
        assert set(row['times']) == set(ORDER)
        for name in row['order']:
            measurements = row['times'][name]
            assert set(measurements) == set(OPERATIONS)
            for op in OPERATIONS:
                values = measurements[op]
                assert len(values) == 5, (r, name, op)
                assert all(type(v) in (int, float) and 0 < v < math.inf for v in values)
                yield name, op, values


def paired(baseline, candidate):
    ratios = [a/b for a, b in zip(baseline, candidate, strict=True)]
    assert len(ratios) == 7 and all(0 < v < math.inf for v in ratios)
    return dict(median=median(ratios), by_round=ratios,
                faster=sum(v > 1 for v in ratios), slower=sum(v < 1 for v in ratios))


def summarize(timing):
    series = {(name, op): [] for name in ORDER for op in OPERATIONS}
    for name, op, values in events(timing):
        series[name, op].append(values)
    per_round = {key: [median(block) for block in blocks] for key, blocks in series.items()}
    models = {}
    groups = 0
    for name in ORDER:
        width = 512 if name == 'Dense512' else 2048
        # Four layers of K and V, each 512 positions times width in BF16.
        models[name] = dict(kv_bytes=4*2*512*width*2)
        for op in OPERATIONS:
            pooled = [value for block in series[name, op] for value in block]
            groups += len(pooled)
            times = per_round[name, op]
            ratios = {base: paired(per_round[base, op], times) for base in BASELINES}
            models[name][op] = dict(ms=median(pooled), by_round_ms=times, ratios=ratios)
    assert groups == 490
    primary = models['Cycle2048']['decode']['ratios']['Dense2048']
    decision = 'unresolved'
    if primary['median'] >= 1.10 and primary['faster'] >= 6:
        decision = 'faster'
    elif primary['median'] <= 1/1.10 and primary['slower'] >= 6:
        decision = 'slower'
    return dict(models=models, decision=decision, rounds=7,
                groups=groups, replays=groups*timing['replays'])


def check_trials(trials, models):
    """Check both the admitted graph and the fresh capture used for timing."""
    assert set(trials) == set(ORDER)
    for name, trial in trials.items():
        assert trial['kv_bytes'] == models[name]['kv_bytes']
        assert 0 < trial['changed'] < math.inf and 0 < trial['ablation'] < math.inf
        assert 0 <= trial['max_probability'] <= .05
        assert 0 <= trial['variation'] <= .05 and 0 <= trial['graph'] <= .00001


def verify(out):
    setup_bytes = (out/'setup.json').read_bytes()
    timing_bytes = (out/'timing.json').read_bytes()
    setup, timing = json.loads(setup_bytes), json.loads(timing_bytes)
    assert timing['setup'] == sha256(setup_bytes).hexdigest()
    assert timing['device'] == setup['device'] and setup['device']
    assert type(timing['seconds']) in (int, float) and 0 < timing['seconds'] <= 120
    summary = summarize(timing)
    assert summary == timing['summary'], 'driver and independent summary disagree'
    if 'trials' in setup or 'checks' in timing:
        check_trials(setup['trials'], summary['models'])
        check_trials(timing['checks'], summary['models'])
    # All groups ran serially and synchronization happened at the group boundaries.
    event_ms = math.fsum(v for _, _, values in events(timing) for v in values)*timing['replays']
    assert event_ms <= 1000*timing['seconds'], 'event totals exceed elapsed time'
    result = dict(summary=summary, setup=timing['setup'], timing=sha256(timing_bytes).hexdigest(),
                  device=setup['device'])
    target = out/'verified.json'
    temp = target.with_suffix('.partial')
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    temp.replace(target)
    return result


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F171 requires Python assertions enabled')
    summary = verify(Path(sys.argv[1]))['summary']
    for name, model in summary['models'].items():
        print(name, 'prefill ms', model['prefill']['ms'], 'decode ms', model['decode']['ms'])
    print('Cycle2048 decode vs Dense2048', summary['decision'],
          summary['models']['Cycle2048']['decode']['ratios']['Dense2048'])
