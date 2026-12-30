"""F409. Learn a fixed quote coordinate change on training text only, then reopen F406."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

import keymap_probe as probe
import scale_heads
import subword_keydrift as ref
from subword_common import HERE, bind, digest, fingerprint, load, observations, stream, write

SPEC = HERE.parent/'tasks/00397-subword-keymap.json'
MODULES = ref.MODULES+['scale_heads', 'test_subword_keymap', 'subword_keymap', 'keymap_probe', 'audit409']
SOURCE = '7752426bb4b0c6d8daabae82708921fc2aa5b3e0dbb5e882566d88ef5fbd0391'
eq = np.testing.assert_array_equal


def source(root):
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus, SPEC, MODULES)
    paths, setups, reports = {}, {}, {}
    for n, (name, sha) in ref.SOURCES.items():
        folder = paths[n] = root/f'exp_{n:05d}'/('001_'+name)
        assert sha == digest(folder/'verified.json') == digest(folder/'scores.json')
        r = reports[n] = load(folder/'verified.json')
        assert r['setup'] == digest(folder/'setup.json')
        s = setups[n] = load(folder/'setup.json')
        assert all(s[k] == cfg[k] for k in ('f257', 'device')) and '3090' in cfg['device']
        cfg['f'+str(n)] = sha
    c = setups[373]
    assert cfg['f354'] == setups[396]['f354'] == c['f354']
    assert cfg['f373'] == setups[396]['f373']
    # Replay the original schedule, including altered views, but take only clean inputs.
    vocab = [bytes.fromhex(w) for w in load(corpus/'pieces.json')]
    starts, batch, lr = scale_heads.schedule(stream(corpus, 'train'), vocab)
    assert fingerprint(starts) == c['starts'] and fingerprint(lr) == c['rate']
    assert fingerprint(batch) == c['data'] == setups[396]['data']
    anchors = batch[:192, :, :64].reshape(-1, 16).copy()
    assert anchors.shape == (24576, 16)
    eq(anchors, stream(corpus, 'train')[starts[:3072, None]+np.arange(128)].reshape(-1, 16), strict=True)
    weights = {'Split': paths[354]/'Split.pt', 'Practice': paths[396]/'Practice.pt'}
    for k, n in [('Split', 354), ('Practice', 396)]:
        assert digest(weights[k]) == reports[n]['training'][k]['weights']
    cfg.update(anchors=fingerprint(anchors), schedule=c['data'], starts=c['starts'])
    return cfg, anchors, starts[:3072].copy(), weights


def fit(weights, ids, starts):
    """No lookup data. Use the exact 128-row quote batches and FP16 keys of F406."""
    raw = dict(ids=ids, starts=starts)
    for k, path in weights.items():
        m = ref.model(path)
        state = ref.base.state(m)
        q = []
        for part in np.split(ids, 3):
            q.append(ref.project(m, ref.standalone(m, part)))
        raw[k] = np.vstack(q)
        assert state == ref.base.state(m)
        del m
    x, y = raw['Practice'][:16384], raw['Split'][:16384]
    assert len(x) == len(y) == 16384
    maps = {name: probe.solve(name, x, y) for name in probe.MAPS}
    return raw, maps


def archive(root, cfg):
    path = root/'exp_00406/001_keydrift'
    assert SOURCE == digest(path/'verified.json') == digest(path/'scores.json')
    cfg['f406'] = SOURCE
    original = load(path/'verified.json')
    assert original['setup'] == digest(path/'setup.json')
    prior = load(path/'setup.json')
    inputs, records, weights = ref.inputs(root)
    assert all(k in prior and prior[k] == v for k, v in inputs.items())
    def previous(k):
        p = path/(k+'.npz')
        assert digest(p) == original['raw'][k]
        with np.load(p) as z:
            return {name: z[name] for name in z.files}
    raw = {k: previous(k) for k in ('Split', 'Practice')}
    for k, v in raw.items():
        assert {j: fingerprint(a) for j, a in v.items()} == prior['artifacts'][k]
        eq(v['old'], records[k]['old'], strict=True)
        eq(v['new'], records[k]['new'], strict=True)
    return records['Split']['ids'], raw, previous('ranks'), original, weights, records['Split']['wire']


def qualify(cfg, fit_data, archive_data, left):
    probe.controls()
    ids, raw, ranks, report, weights, roots = archive_data
    perm = np.roll(np.arange(16384), 8192)
    eq(np.sort(perm), np.arange(16384))
    assert np.all(perm != np.arange(16384))
    for k in ('Split', 'Practice'):
        model = ref.model(weights[k])
        q = ref.project(model, ref.standalone(model, ids.reshape(-1, 16)))
        eq(q, raw[k]['query'], strict=True)
        old, fresh = ref.refresh(model, roots)
        eq(old, raw[k]['old'], strict=True)
        eq(fresh, raw[k]['refresh'], strict=True)
        for batch in np.split(fit_data['ids'], 3):
            grouped = ref.base.reader.send(model.tree, batch.reshape(-1, 64), 16)[1]
            eq(grouped, ref.standalone(model, batch), strict=True)
        del model
    # Reproduce reference rankings only. No calibrated quotation is scored before admission.
    initial = probe.answers(raw, {})
    for key in probe.REFERENCES:
        name = key if key == 'Initial' else 'Practice'+key
        eq(initial[key], ranks[name], strict=True)
        eq(initial[key+'Ties'].reshape(-1, 4), ranks[name+'Ties'], strict=True)
    first = report['views']
    drop = first['Initial']['first']-first['PracticeSaved']['first']
    cfg['drop'] = drop
    cfg['observations'] = observations(SPEC, dict(
        anchors=(0, 16384), quotes=(0, 8192), references=(int(drop < .05), 4),
        absent=(0, int(left.sum())), shuffle=(0, len(perm)), maps=(0, 3), rules=(0, 8)))
    print('References exact. Initial loss', drop, 'absent', left.sum(), flush=True)
    return drop >= .05 and left.sum() >= 7500


@torch.no_grad()
def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.set_float32_matmul_precision('highest')
    setup = out/'setup.json'
    cfg, pieces, starts, weights = source(root)
    start = time.monotonic()
    data, maps = fit(weights, pieces, starts)
    fit_time = time.monotonic()-start
    cfg.update(keys={k: fingerprint(data[k]) for k in weights},
               transformations={k: fingerprint(v) for k, v in maps.items()})
    # All maps were fixed before opening the F406 queries, banks and readback labels.
    current = archive(root, cfg)
    ids, raw = current[:2]
    left = probe.absent(ids, pieces[:16384])
    cfg['left'] = fingerprint(left)
    if mode == 'preflight':
        passed = qualify(cfg, data, current, left)
        write(setup, cfg)
        assert passed, 'Insufficient opportunity or absent queries'
        return
    saved = load(setup)
    assert saved.pop('drop') >= .05 and all(g['value'] == 0 for g in saved.pop('observations'))
    assert saved == cfg
    start = time.monotonic()
    ranks = probe.answers(raw, maps)
    elapsed = time.monotonic()-start
    result = probe.assess(raw, maps, ranks, ids, left)
    for key in probe.REFERENCES:
        name = key if key == 'Initial' else 'Practice'+key
        eq(ranks[key], current[2][name], strict=True)
        view = current[3]['views'][name]
        assert view['count'] == result['views'][key]['first']
        assert view['joint'] == result['views'][key]['joint']
    replay = mode == 'verify'
    hashes = {k: ref.store(out, k, obj, replay)[0] for k, obj in
              [('anchors', data), ('maps', maps), ('ranks', ranks), ('membership', dict(absent=left))]}
    result.update(raw=hashes, setup=digest(setup), cosine=probe.validation(data, maps))
    if replay:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(fit=fit_time, ranking=elapsed, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), result)
    print('Top one', {k: round(v['first']/8192, 5) for k, v in result['views'].items()})
    print('Ridge', result['decision'], 'Reverse', result['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
