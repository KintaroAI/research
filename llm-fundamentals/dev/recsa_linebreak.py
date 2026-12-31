"""F500. A single preregistered separator change after F495 stopped."""
from pathlib import Path
import sys

import numpy as np
import torch
import triton

import recsa_pool as pool
import recsa_storytime as base
from linebreak_panel import select_again
from storytime_result import ANCHORS, ORDERS, checks, compare, draws, metrics, preferences, summarize
from subword_common import HERE, digest, fingerprint, load, write

SPEC = HERE.parent/'tasks/00488-recsa-linebreak.json'
MODULES = base.MODULES+['recsa_linebreak', 'linebreak_panel', 'audit500', 'test_recsa_linebreak']
eq = np.testing.assert_array_equal


def load_all(args):
    # Do not silently compare different devices. Replay all former controls here.
    cfg, panel, model = pool.inputs(SPEC, MODULES, *args[:5])
    cfg['triton'] = triton.__version__
    f495 = args[-1]
    old = load(f495/'blocked.json')
    assert old['spec_sha256'] == digest(base.SPEC)
    assert old['f257'] == cfg['f257'] and old['f258'] == cfg['f258']
    assert all(cfg['code'][k] == v for k, v in old['code'].items())
    for n, folder in zip((415, 423, 420, 431, 433, 435, 480, 495), args[5:], strict=True):
        cfg[f'f{n}'] = digest(folder/'verified.json')
        if n != 495:
            assert old[f'f{n}'] == cfg[f'f{n}']
        r = load(folder/'verified.json')
        assert r == load(folder/'scores.json') and r['setup'] == digest(folder/'setup.json')
    assert r['decision'] == 'blocked' and r['control'] == digest(f495/'blocked.json')
    assert r['raw'] == digest(f495/'blocked.npz') and not r['long_scored']
    assert r['controls'] == old['controls']
    with np.load(f495/'blocked.npz') as z:
        saved = dict(z)
    cfg['old_device'] = old['device']
    assert '4090' in cfg['device'] and '3090' in old['device']
    pools = pool.fit.fresh().requires_grad_(False)
    assert digest(args[5]/'phase2.pt') == load(args[5]/'verified.json')['stages'][1]
    pools.load_state_dict(torch.load(args[5]/'phase2.pt', map_location='cpu', weights_only=True))
    readers = {}
    rows = np.r_[0:8, 128:136, 256:264]
    _, ids, q, labels, cue, _ = panel
    assert not base.blocks.outside(q, cue).any()
    prior = dict(text=ids.cpu().numpy().reshape(512, 2, 1024)[rows],
                 q=q[::2].cpu().numpy()[rows], labels=labels[::2].cpu().numpy()[rows])
    for name, order in ORDERS.items():
        src = args[-3] if name in ('DenseLong', 'LearnedLong') else args[-2]
        weights = src/(name+'-16384.pt')
        score = load(src/'verified.json')[name]
        assert digest(weights) == score['states'][-1] and digest(src/(name+'.npz')) == score['raw']
        with np.load(src/(name+'.npz')) as z:
            eq(z['all_scores'][rows], saved[name+'Old'])
        if order == 'DDDD':
            reader = pool.ev.load_reader(weights)
        else:
            reader = base.blocks.Split(model, pools, order)
            reader.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        reader.rot = base.prompt.bench.rotations(1024, 'cuda')
        assert not reader.training and not any(x.requires_grad for x in reader.parameters())
        readers[name] = reader
    return cfg, prior, readers, saved


def replay(readers, prior, saved, original):
    raw, results = {}, {}
    for name, model in readers.items():
        records = dict(Old=prior, **{k: original[k] for k in ANCHORS})
        results[name] = {}
        for key, panel in records.items():
            values, _ = base.score(model, panel)
            if key == 'Blind':
                eq(values[:, 0], values[:, 1])
            wins, _ = preferences(values)
            reference, _ = preferences(saved[name+key])
            switched = int((wins != reference).sum())
            assert switched <= (1 if key == 'Old' else 2)
            if key == 'Short':
                assert not wins.any()
            raw[name+'Prior'+key] = values
            results[name][key] = dict(wins=int(wins.sum()), switched=switched)
        print(name, 'prior', results[name])
    return raw, results


def setup(readers, panel, raw):
    from test_recsa_storytime import thresholds
    thresholds()
    raw.update({name+field: value for name, r in panel.items() for field, value in r.items()})
    ix = draws()
    summary, changes = {}, {}
    for name, model in readers.items():
        controls, paired = {}, {}
        for key in ANCHORS:
            sample = {k: v[:8] for k, v in panel[key].items()}
            values = raw[name+key] = base.score(model, panel[key])[0]
            eq(base.score(model, sample, change=True)[0], values[:8])
            if key == 'Blind':
                eq(values[:, 0], values[:, 1])
            controls[key] = metrics(values)
            paired[key] = compare(preferences(values)[0], preferences(raw[name+'Prior'+key])[0], ix)
        summary[name] = controls
        changes[name] = paired
        print(name, 'single breaks', {k: v['wins'] for k, v in controls.items()})
    ok = checks(summary)
    if all(ok.values()):
        scores = raw['LocalLongLong'] = base.score(readers['LocalLong'], panel['Long'])[0]
        eq(scores[:, 0], scores[:, 1])
    return summary, changes, ok


def observations(ok):
    stats = dict(prior=(0, 5), panel=(0, 128), baseline=(0, 5),
                 anchors=(int(not ok['all_near'])+int(not ok['global_anchor']), 5),
                 blind=(int(not ok['blind']), 5), reach=(0, 64 if all(ok.values()) else 0),
                 outcomes=(0, 4))
    return [dict(group=k, metric='errors', value=v, count=n) for k, (v, n) in stats.items()]


def main(mode, out, *args):
    assert mode in ('preflight', 'run', 'verify')
    torch.cuda.set_per_process_memory_fraction(.15)
    cfg, prior, readers, saved = load_all(args)
    stats, before, panel = select_again(args, saved)
    raw, old = replay(readers, prior, saved, before)
    controls, paired, passed = setup(readers, panel, raw)
    cfg.update(panel=stats, old=old, controls=controls, changes=paired, checks=passed,
               selected={k: fingerprint(v['text']) for k, v in panel.items()},
               observations=observations(passed))
    path, archive = out/'setup.json', out/'controls.npz'
    out.mkdir(exist_ok=True, parents=True)
    if mode == 'preflight':
        assert not path.exists() and not archive.exists()
        np.savez(archive, **raw)
        write(path, dict(cfg, archive=digest(archive)))
    else:
        assert load(path) == dict(cfg, archive=digest(archive))
        base.compare_saved(archive, raw)
    if not all(passed.values()):
        assert mode != 'run'
        print('Qualification failed before Long', passed)
        result = dict(decision='blocked', control=controls, changes=paired, long_scored=False,
                      setup=digest(path), raw=digest(archive))
        write(out/('scores.json' if mode == 'preflight' else 'verified.json'), result)
        return
    if mode == 'preflight':
        print('Qualified the controls and strict local blockade.')
        return
    for name, reader in readers.items():
        if name == 'LocalLong':
            continue
        value, groups = base.score(reader, panel['Long'], trace='T' in ORDERS[name])
        raw[name+'Long'] = value
        if groups is not None:
            raw[name+'Open'] = groups
    result = summarize(raw)
    path_all = out/'answers.npz'
    if mode == 'run':
        assert not path_all.exists()
        np.savez(path_all, **raw)
    else:
        base.compare_saved(path_all, raw)
    result.update(setup=digest(path), raw=digest(path_all), changes=paired, long_scored=True)
    print(result['decision'])
    write(out/('scores.json' if mode == 'run' else 'verified.json'), result)


if __name__ == '__main__':
    assert __debug__
    main(sys.argv[1], *map(Path, sys.argv[2:]))
