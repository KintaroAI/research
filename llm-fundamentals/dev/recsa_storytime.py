"""F495. Can a frozen global layer reach the child's name across a complete story?"""
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import recsa_layerwise as previous
from recsa_layerwise import blocks, fast, length, prompt
from storytime_panel import ANCHORS, N, select
from storytime_result import ORDERS, checks, metrics, summarize
from subword_common import HERE, digest, fingerprint, load, observations, write

SPEC = HERE.parent/'tasks/00483-recsa-storytime.json'
MODULES = previous.MODULES+['recsa_storytime', 'storytime_panel', 'storytime_result',
                            'test_recsa_storytime', 'audit495']
eq = np.testing.assert_array_equal


def sources(args):
    f431, f433, f435, f480 = args[-4:]
    setup, panel, previous_models = fast.base.sources(SPEC, MODULES, *args[:-4])
    length.archives(setup, f431, f433)
    readers, anchors = {}, {}
    base, pools = previous_models['Learned']
    assert blocks.ORDERS == {k: ORDERS[k] for k in list(ORDERS)[2:]}
    for number, folder, names in ((435, f435, list(ORDERS)[:2]), (480, f480, list(ORDERS)[2:])):
        old = load(folder/'setup.json')
        scores = load(folder/'verified.json')
        assert scores == load(folder/'scores.json') and scores['setup'] == digest(folder/'setup.json')
        assert all(setup['code'][k] == v for k, v in old['code'].items())
        for key in ('device_id', 'f415', 'f420', 'f431', 'f433'):
            assert setup[key] == old[key]
        if number == 480:
            assert setup['f435'] == old['f435'] and scores['orders'] == blocks.ORDERS
        setup[f'f{number}'] = digest(folder/'verified.json')
        for name in names:
            ref = scores[name]
            path = folder/(name+'-16384.pt')
            raw = folder/(name+'.npz')
            assert digest(path) == ref['states'][-1] and digest(raw) == ref['raw']
            if name == 'DenseLong':
                model = fast.base.ev.load_reader(path)
            else:
                model = blocks.Split(base, pools, ORDERS[name])
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            assert not model.training and not any(p.requires_grad for p in model.parameters())
            model.rot = prompt.bench.rotations(1024, 'cuda')
            readers[name] = model
            with np.load(raw) as z:
                assert z['all_scores'].shape == (512, 2, 2)
                assert not blocks.outside(z['all_q'], z['all_cue']).any()
                anchors[name] = z['all_scores']
    return setup, panel, readers, anchors


def traced(model, x, q):
    """Same fused pass. Store only the parents opened at the answer query."""
    state = model.table(x)
    rows = torch.arange(len(x), device=x.device)
    seen = torch.full((len(x), 4, 4, 8), -1, device=x.device, dtype=torch.int32)
    for j, (layer, pool, rule) in enumerate(zip(model.layers, model.fixed, model.order, strict=True)):
        query, keys, values = blocks.qkv(layer, state)
        if rule == 'T':
            y, record = blocks.fused(query, keys, values, model.rot, pool, True)
            seen[:, j] = record[rows, :, q, -1, :]
        else:
            y = blocks.block_attention(query, keys, values, model.rot)
        state = blocks.update(layer, state, y)
    return model.read(model.norm(state)[rows, q]), seen


@torch.no_grad()
def score(model, case, change=False, trace=False):
    text = torch.as_tensor(case['text'].reshape(-1, 1024), device='cuda')
    q = torch.as_tensor(case['q'].repeat(2), device='cuda')
    ids = torch.as_tensor(case['labels'].repeat(2, axis=0), device='cuda')
    assert text.size(0) == q.size(0) == ids.size(0)
    if change:
        flag = torch.arange(1024, device='cuda') > q[:, None]
        text = torch.where(flag, (text+451) % 10000, text)
    values, slots = [], []
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for pos in range(0, len(text), 4):
            piece = slice(pos, pos+4)
            row = text[piece]
            index = torch.arange(len(row), device='cuda')
            logits = model(row, (index, q[piece]))
            if trace:
                check, opened = traced(model, row, q[piece])
                assert torch.equal(check, logits)
                slots.append(opened)
            values.append(logits.double().log_softmax(-1).gather(-1, ids[piece])/np.log(2))
    result = torch.cat(values).cpu().numpy().reshape(-1, 2, 2)
    assert np.isfinite(result).all()
    path = torch.cat(slots).cpu().numpy().reshape(-1, 2, 4, 4, 8) if trace else None
    return result, path


def positive_checks(readers, prior, anchors, data):
    from test_recsa_storytime import thresholds
    thresholds()
    _, ids, q, target, cue, _ = prior
    idx = np.r_[0:8, 128:136, 256:264]
    assert not blocks.outside(q, cue).any()
    source = dict(text=ids.cpu().numpy().reshape(512, 2, 1024)[idx],
                  q=q[::2].cpu().numpy()[idx], labels=target[::2].cpu().numpy()[idx])
    evidence = {k+field: v for k, x in data.items() for field, v in x.items()}
    controls = {}
    for name, model in readers.items():
        # Compare score and order against actual F435/F480 arrays.
        evidence[name+'Old'] = score(model, source)[0]
        eq(evidence[name+'Old'], anchors[name][idx])
        controls[name] = {}
        for condition in ANCHORS:
            row = data[condition]
            value, _ = score(model, row)
            sample = {k: v[:8] for k, v in row.items()}
            eq(score(model, sample, change=True)[0], value[:8])
            if condition == 'Blind':
                eq(value[:, 0], value[:, 1])
            evidence[name+condition] = value
            controls[name][condition] = metrics(value)
        print(name, {k: r['wins'] for k, r in controls[name].items()})
    if not all(checks(controls).values()):
        return evidence, controls, checks(controls)
    same = score(readers['LocalLong'], data['Long'])[0]
    eq(same[:, 0], same[:, 1])
    evidence['LocalLongLong'] = same
    return evidence, controls, checks(controls)


def compare_saved(path, data):
    with np.load(path) as z:
        assert set(z) == set(data)
        for k, v in data.items():
            eq(v, z[k])


def main(mode, out, *args):
    assert mode in ('preflight', 'run', 'verify')
    setup, prior, readers, anchors = sources(args)
    stats, panel = select(*args[:5])
    raw, controls, passed = positive_checks(readers, prior, anchors, panel)
    setup.update(panel=stats, controls=controls, checks=passed,
                 selected={k: fingerprint(row['text']) for k, row in panel.items()})
    out.mkdir(exist_ok=True, parents=True)
    if not all(passed.values()):
        print('Failed qualification', passed)
        if mode == 'preflight':
            np.savez(out/'blocked.npz', **raw)
            write(out/'blocked.json', setup)
        raise ValueError('The supplied clue or shorter story was insufficient')
    setup['observations'] = observations(SPEC, dict(archives=(0, 5), panel=(0, 2*N),
            reach=(0, N), anchors=(0, 5), blind=(0, 5), outcomes=(0, 4)))
    path = out/'setup.json'
    start = out/'control.npz'
    if mode == 'preflight':
        assert not start.exists() and not path.exists()
        np.savez(start, **raw)
        write(path, dict(setup, control=digest(start)))
        print('Five readers, short stories, nearby names and strict local blockade qualified.')
        return
    assert load(path) == dict(setup, control=digest(start))
    compare_saved(start, raw)
    for name, model in readers.items():
        if name != 'LocalLong':
            value, record = score(model, panel['Long'], trace='T' in ORDERS[name])
            raw[name+'Long'] = value
            if record is not None:
                raw[name+'Open'] = record
    result = summarize(raw)
    record = out/'answers.npz'
    if mode == 'run':
        assert not record.exists()
        np.savez(record, **raw)
    else:
        compare_saved(record, raw)
    result.update(setup=digest(path), raw=digest(record))
    print({k: v['wins'] for k, v in result['per_reader'].items()})
    print(result['decision'])
    write(out/('scores.json' if mode == 'run' else 'verified.json'), result)


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1], *map(Path, sys.argv[2:]))
