"""F348. Hold each observed suffix and continuation fixed while moving the record."""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import audit348
import gap_panel as panel
import gap_probe as probe
import resume_probe as base
import subword_resume as prior
import subword_suffix as old
from subword_common import bind, digest, load, observations, write

MODULES = sorted(set(prior.MODULES) | set(panel.code()) |
                 {'subword_gap', 'audit348', 'gap_probe', 'test_subword_gap'})
eq = np.testing.assert_array_equal


def inputs(out, data, cache):
    panel.inputs(data, cache)
    source = load(out/'source.json')
    assert source['code'] == panel.code() and source['spec'] == digest(panel.SPEC)
    assert source['rows'] == digest(out/'rows.json')
    assert source['panels']['source'] == digest(out/'panel.npz')
    packets = {}
    for name in panel.CONDITIONS:
        f = out/name/'panel.npz'
        assert digest(f) == source['panels'][name]
        packets[name] = prior.core.unpack(f)
    paths = panel.recent.paths(data)
    cfg = bind(paths[257], panel.SPEC, MODULES)
    assert '4090' in cfg['device'] and torch.get_float32_matmul_precision() == 'highest'
    ref, _, _, _, lm, models, pieces = old.inputs(paths[325], data, cache)
    cfg.update(source=digest(out/'source.json'), f325=panel.recent.prev.F325,
               f329=panel.recent.F329, frozen=ref['frozen'], parameters=ref['parameters'])
    lex = panel.recent.prev.Words(*panel.recent.prev.tables(paths[257]))
    assert lex.surface == pieces and cfg['frozen'] == load(paths[325]/'setup.json')['frozen']
    return cfg, paths, lm, models, lex, packets


def queryfree(lm, packet, pilot, price):
    """Audit the cost of the first observed ID with no query tokens in the model."""
    k = slice(0, 128) if pilot else slice(128, None)
    index = packet['arrival'][k]
    source = packet['windows'][index]
    bank = torch.as_tensor(source[:, :, :64].astype('i8'), device='cuda')
    # The evaluator uses first IDs as output indices only, after selection.
    first = source[:, :, 64]
    cost = np.empty((len(bank), 4, 4), dtype='f8')
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for i, batch in enumerate(bank.split(8)):
            rows = slice(8*i, 8*i+8)
            x = torch.nn.functional.pad(batch.flatten(0, 1), (0, 31))
            logits = lm(x, (slice(None), slice(63, 95)))[:, 0]
            loss = -logits.double().log_softmax(-1)/math.log(2)
            y = loss.cpu().numpy().reshape(8, 4, 10000)
            for address in range(4):
                cost[rows, :, address] = y[np.arange(8)[:, None], address, first[rows]]
    trial = packet['trials'][:512] if pilot else packet['trials'][512:]-512
    eq(cost[trial//4, trial%4], price[:, :, 0])
    return int(cost.size)


def pilot_condition(paths, lm, models, lex, packet):
    args, truth, _, center = prior.arguments(packet, True, paths, models, {})
    address, resumed, groups = truth
    eq(np.bincount(address), np.full(4, 128))
    eq(base.fetch(args[0], args[1], address), resumed[:, :160])
    located = prior.read(lm, resumed[:, :160], resumed[:, 160:])
    signals, choices, features = prior.rank(lm, models, lex, center, {}, *args)
    nested = probe.route(signals)
    assert queryfree(lm, packet, True, signals['price']) == 2048
    answers = prior.readings(lm, args, choices, truth, {})
    for key in ('pred', 'cost'):
        recovered = np.stack([answers[k][key] for k in base.FIXED], axis=1)
        eq(recovered[np.arange(len(address)), address], located[key])
    ordinary = float(answers['Recent']['cost'].mean())
    full = float(located['cost'].mean())
    short = float(answers['Suffix']['cost'].mean())
    result = dict(located=full, recent=ordinary, suffix=short,
                  gain=ordinary-full, over_suffix=short-full)
    print('Pilot, 128 quartets', result, flush=True)
    # Move entire queries together, including all six subkeys.
    order = np.random.default_rng(3427).permutation(512)
    change = np.r_[np.arange(32), np.full(480, 32)]
    for index, keep in ((order, 512), (change, 32)):
        second = prior.rank(lm, models, lex, center, {}, *(x[index] for x in args))
        new = (*second, probe.route(second[0]))
        for original, other in zip((signals, choices, features, nested), new, strict=True):
            for k, v in original.items():
                eq(other[k].reshape(512, -1)[:keep], v.reshape(512, -1)[index[:keep]], err_msg=k)
    changed = resumed[:32, :-1].copy()
    changed[:, 160:] = (changed[:, 160:]+1) % 10000
    costs = old.scoring.predict(lm, None, None, old.old.gpu(changed),
                                old.old.gpu(resumed[:32, 160:]))['cost']
    eq(costs[:, 0], located['cost'][:32, 0])
    assert not np.array_equal(costs[:, 1:], located['cost'][:32, 1:])
    return result, answers['Suffix']['cost'], groups


def admission(cfg, out, paths, lm, models, lex, packets, qualification):
    matched = prior.reference(paths, lm, models)
    pilot = {}
    fixed = {}
    for k, packet in packets.items():
        print(k)
        pilot[k], suffix, groups = pilot_condition(paths, lm, models, lex, packet)
        fixed[k] = suffix, groups
    for a, b in zip(*fixed.values(), strict=True):
        eq(a, b)
    fail = int(not probe.passed(pilot))
    counts = dict(archives=(0, 9), pilots=(0, 512), report=(0, 8192), paired=(0, 8704),
                  opportunity=(fail, 256), prior=(0, matched), order=(0, 1024),
                  independence=(0, 64), causal=(0, 64), mixed=(0, 1024), positions=(0, 8),
                  thresholds=(0, base.limits()), queryfree=(0, 4096))
    cfg.update(pilot=pilot, observations=observations(panel.SPEC, counts), qualification=qualification)
    assert cfg['frozen'] == old.old.frozen((lm, *models))
    write(out/'setup.json', cfg)


def run_condition(directory, paths, lm, models, lex, packet, verify):
    timing = {}
    args, truth, wire, center = prior.arguments(packet, False, paths, models, timing)
    labels, _, groups = truth
    signals, choices, extra = prior.rank(lm, models, lex, center, timing, *args)
    nested = probe.route(signals)
    raw = {}

    def save(name, data):
        raw[name] = old.reader.store(directory, name, data, verify)
    save('features', dict(record=wire, **extra))
    save('signals', signals)
    save('choices', choices)
    save('nested', nested)
    # Selection is now fixed. Verify each first cost without a query in the forward.
    assert old.clock('queryfree', timing, queryfree, lm, packet, False, signals['price']) == 32768
    answers = prior.readings(lm, args, choices, truth, timing)
    for name, record in answers.items():
        save('results-'+name, record)
    merged = {**choices, **nested}
    result = base.evaluate(answers, merged, labels, groups)
    result.update(raw=raw, observed=probe.wins(signals['price'], labels))
    values = probe.scores(answers, merged, labels)
    print(directory.name, result['decision'], result['effects'])
    print('Conditional', result['observed'], 'times', timing)
    return result, timing, values, (labels, groups, answers['Suffix']['cost'])


@torch.no_grad()
def main(mode, out, data, cache):
    assert mode in ('preflight', 'run', 'verify')
    if mode == 'preflight':
        qualification = audit348.qualify(out, data, cache)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.30)
    cfg, paths, lm, models, lex, packets = inputs(out, data, cache)
    if mode == 'preflight':
        return admission(cfg, out, paths, lm, models, lex, packets, qualification)
    setup = load(out/'setup.json')
    assert all(row['value'] == 0 for row in setup.pop('observations'))
    assert probe.passed(setup.pop('pilot')) and setup.pop('qualification') and setup == cfg
    verify = mode == 'verify'
    result, values, timing, fixed = {}, {}, {}, {}
    for k, packet in packets.items():
        result[k], timing[k], values[k], fixed[k] = run_condition(
            out/k, paths, lm, models, lex, packet, verify)
    for a, b in zip(*fixed.values(), strict=True):
        eq(a, b)
    paired = probe.changes(values, fixed['Gap32'][1])
    assert cfg['frozen'] == old.old.frozen((lm, *models))
    record = dict(setup=digest(out/'setup.json'), conditions=result, change=paired,
                  decision=result['Gap32']['decision'])
    print('Decision', record['decision'])
    if verify:
        assert record == load(out/'scores.json')
        write(out/'verified.json', record)
    else:
        assert all(np.isfinite(z) and z > 0 for t in timing.values() for z in t.values())
        write(out/'timings.json', timing)
        write(out/'scores.json', record)


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 5
    main(sys.argv[1], *map(Path, sys.argv[2:]))
