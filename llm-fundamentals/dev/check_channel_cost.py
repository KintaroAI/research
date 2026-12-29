"""F165 CPU audit of the full-attention timing records."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


WIDTHS = (256, 512, 1024, 2048)
# random.Random(165).sample(('Dense', 'Butterfly', 'Cycle', 'Fixed'), 4)
ORDER = ('Dense', 'Fixed', 'Butterfly', 'Cycle')
B, T = 4, 512
UPDATES = 8 + 5*16


def counts(width, arm):
    """Logical forward MACs for a full batch, excluding elementwise operations."""
    assert width in WIDTHS and arm in ORDER
    # QKV, output and the two feedforward maps have fan multipliers 3, 1, 4, 4.
    # Each extra stage adds one width-preserving product per map.
    stages = (width//64).bit_length()-1 if arm == 'Butterfly' else 1
    fan = width if arm == 'Dense' else 128
    weights = 4*width*fan*(12 + 4*(stages-1))
    # Nine affine LayerNorms and a single tied byte table.
    parameters = weights + (9*2 + 256)*width
    projection = B*T*weights
    attention = 4*B*2*width*(T*(T+1)//2)
    readout = B*T*width*256
    return dict(parameters=parameters, projection_parameters=weights,
                projection_macs=projection, attention_macs=attention,
                readout_macs=readout, forward_macs=projection+attention+readout)


def replay_inputs():
    """Regenerate 64 fresh starts and four byte streams without the timing driver."""
    import torch
    from channel_model import Reader
    from crossed_graph import flat
    from normalized_cost import signature

    torch.set_num_threads(2)
    expected = {}
    rates = signature(torch.tensor([.0003*i/1000 for i in range(1, UPDATES+1)],
                                   dtype=torch.float32))
    for r in range(4):
        rng = torch.Generator().manual_seed(1591+r)
        x = torch.randint(256, (UPDATES, B, T+1), dtype=torch.uint8, generator=rng)
        batches = signature(x)
        for width in WIDTHS:
            embeddings = set()
            for arm in ORDER:
                torch.manual_seed(1461+r)
                model = Reader(arm, width)
                embeddings.add(signature(model.embed.weight))
                parameters = counts(width, arm)['parameters']
                assert sum(p.numel() for p in model.parameters()) == parameters
                expected[r, width, arm] = dict(
                    seed=1461+r, byte_seed=1591+r, parameters=parameters,
                    initial=signature(flat(model)), rates=rates, batches=batches)
                del model
            assert len(embeddings) == 1
            assert expected[r, width, 'Cycle']['initial'] == expected[r, width, 'Fixed']['initial']
    return expected


def audit(record, setup, expected):
    """Reject partial, reordered and malformed records before computing ratios."""
    assert record['device'] == setup['device']
    assert all(type(info['seconds']) in (int, float) for info in (record, setup))
    assert 0 < setup['seconds'] < 720 and 0 < record['seconds'] <= 720-setup['seconds']
    starts = {(row['width'], row['arm']): row['initial'] for row in setup['rows']}
    assert len(starts) == len(setup['rows']) == 16
    keys = [(r, d, arm) for r in range(4) for d in WIDTHS for arm in ORDER[r:]+ORDER[:r]]
    assert len(keys) == len(record['rows']) == len(expected) == 64
    results, elapsed = {}, 0
    for key, row in zip(keys, record['rows'], strict=True):
        r, width, arm = key
        assert all(type(row[k]) is int for k in
                   ('round', 'width', 'seed', 'byte_seed', 'parameters', 'peak_bytes', 'steps'))
        assert (row['round'], row['width'], row['arm']) == key and row['shape'] == [B, T]
        assert all(row[k] == v for k, v in expected[key].items()), key
        if r == 0:
            assert starts[width, arm] == row['initial']
        assert row['peak_bytes'] > 16*row['parameters']
        assert row['steps'] == len(row['meter']) == UPDATES
        for pair in row['meter']:
            assert len(pair) == 2 and all(type(x) in (int, float) and math.isfinite(x) and x > 0
                                          for x in pair)
        assert len(row['sample_ns']) == 5
        times = [row['startup_ns'], *row['sample_ns']]
        assert all(type(t) is int and t > 0 for t in times)
        elapsed += sum(times)
        results[key] = row
    assert elapsed < record['seconds']*1e9
    return results


def verdict(ratios):
    assert len(ratios) == 4
    return 'pass' if min(ratios) >= 1.25 else 'miss' if max(ratios) < 1.25 else 'inconclusive'


def aggregate(results):
    widths = {}
    for width in WIDTHS:
        arms, samples = {}, {}
        for arm in ORDER:
            rows = [results[r, width, arm] for r in range(4)]
            samples[arm] = [median(row['sample_ns']) for row in rows]
            # Five 16-update batches per round. Pool all 20 for the headline median.
            ms = median(t for row in rows for t in row['sample_ns'])/16e6
            arms[arm] = dict(ms=ms, by_round_ms=[ns/16e6 for ns in samples[arm]],
                             targets_per_second=B*T*1000/ms, **counts(width, arm),
                             startup_ms=median(row['startup_ns'] for row in rows)/1e6,
                             peak_MiB=max(row['peak_bytes'] for row in rows)/2**20)
        ratios = {}
        for label in ('Dense/Butterfly', 'Dense/Cycle', 'Dense/Fixed', 'Cycle/Fixed'):
            left, right = label.split('/')
            paired = [x/y for x, y in zip(samples[left], samples[right], strict=True)]
            ratios[label] = dict(overall=arms[left]['ms']/arms[right]['ms'], by_round=paired)
        widths[str(width)] = dict(targets=B*T, arms=arms, ratios=ratios)
    wide = widths['2048']['ratios']
    primary, alternative = wide['Dense/Butterfly']['by_round'], wide['Dense/Cycle']['by_round']
    return dict(widths=widths, primary=primary, verdict=verdict(primary),
                alternative=alternative, alternative_verdict=verdict(alternative))


def verify(out):
    import channel_cost
    from crossed_graph import digest, write

    setup_bytes = (out/'setup.json').read_bytes()
    setup = json.loads(setup_bytes)
    channel_cost.admitted(setup)
    timing_bytes = (out/'timing.json').read_bytes()
    setup_hash, timing_hash = sha256(setup_bytes).hexdigest(), sha256(timing_bytes).hexdigest()
    record = json.loads(timing_bytes)
    assert record['setup'] == setup_hash
    report = aggregate(audit(record, setup, replay_inputs()))
    assert digest(out/'setup.json') == setup_hash and digest(out/'timing.json') == timing_hash
    report.update(setup=setup_hash, timing=timing_hash,
                  verifier=digest(Path(__file__)), observations=setup['observations'],
                  device=setup['device'], seconds=setup['seconds']+record['seconds'])
    write(out/'verified.json', report)
    for width, group in report['widths'].items():
        print(width, 'ms', {a: round(v['ms'], 3) for a, v in group['arms'].items()},
              'speed ratios', {k: round(v['overall'], 3) for k, v in group['ratios'].items()})
    print('Butterfly vs Dense, 2048', report['primary'], report['verdict'])
    print('Cycle vs Dense, 2048', report['alternative'], report['alternative_verdict'])
    return report


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('F165 requires Python assertions enabled')
    verify(Path(sys.argv[1]))
