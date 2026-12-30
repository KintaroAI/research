"""F406. Cross the versions of a quotation writer and an immutable 64-subword archive."""
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

from subword_common import HERE, bind, digest, fingerprint, load, observations, write
from subword_countwords import store
from subword_recursion import panel
from relative_heads import Student
from subword_tree import Tree
import subword_sibling as base
import keydrift_probe as probe

SPEC = HERE.parent/'tasks/00394-subword-keydrift.json'
MODULES = base.MODULES+['subword_keydrift', 'test_subword_keydrift', 'audit406', 'keydrift_probe',
                       'shortcut_probe', 'relative_heads', 'twoside_loss', 'align_objectives',
                       'subword_countwords']
SOURCES = {
    354: ('relative', '2f7274b16184ecf6c157edd7236715b54860e41fc803fdb31ae5d8e6d993edbd'),
    373: ('scales', 'b423c11a3a3f46c4d14854c4f11404730dfd5757e87fc8e623db854420d8bf16'),
    396: ('stableforecast', '4fd69201b3e249bc7c80782684fd888720c8a05d498fedc85eb699ee24438788')}
eq = np.testing.assert_array_equal


def inputs(root):
    corpus = root/'exp_00257/001_corpus'
    cfg = bind(corpus, SPEC, MODULES)
    paths, setup, results = {}, {}, {}
    for i, (tag, sha) in SOURCES.items():
        p = paths[i] = root/f'exp_{i:05d}'/('001_'+tag)
        cfg['f'+str(i)] = sha
        assert digest(p/'verified.json') == digest(p/'scores.json') == sha
        r = results[i] = load(p/'verified.json')
        assert r['setup'] == digest(p/'setup.json')
        setup[i] = load(p/'setup.json')
        for k in ['device', 'f257']:
            assert setup[i][k] == cfg[k]
    assert setup[373]['f354'] == setup[396]['f354'] == cfg['f354']
    assert setup[396]['f373'] == cfg['f373'] and '3090' in cfg['device']
    def arrays(i, name, keys):
        path = paths[i]/(name+'.npz')
        assert digest(path) == results[i]['raw'][name]
        with np.load(path) as z:
            return {k: z[k] for k in keys}
    ids = panel(corpus, 'report').astype('<u2')
    assert ids.shape == (2048, 64)
    cfg.update(records=fingerprint(ids), versions={})
    original = arrays(354, 'Split', ['ids', 'wire', 'new'])
    eq(original['ids'], ids, strict=True)
    both = arrays(373, 'Both-Memory', ['ids', 'wire', 'new', 'split'])
    records = {}
    for k in probe.ARMS:
        a = records[k] = arrays(396, k, ['ids', 'wire', 'new', 'old', 'oldwire', 'original'])
        eq(a['ids'], ids, strict=True)
        eq(a['oldwire'], original['wire'], strict=True)
        eq(a['original'], original['new'], strict=True)
        for label, field in [('old', 'old'), ('new', 'new'), ('original', 'original')]:
            total = (a[field] == ids).all(1).sum()
            assert total == results[396]['results'][k]['read'][label]['exact']
    for k in ['ids', 'wire', 'new', 'split']:
        eq(both[k], records['Both']['old' if k == 'split' else k], strict=True)
    records['Split'] = dict(**original, old=original['new'])
    weights = {}
    for k, i in [('Split', 354), ('Both', 373), ('Practice', 396), ('Fixed', 396)]:
        path = weights[k] = paths[i]/(k+'.pt')
        h = cfg['versions'][k] = digest(path)
        assert h == results[i]['training'][k]['weights']
    return cfg, records, weights


def model(path):
    net = Student(Tree('Mean'))
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.cuda().eval().requires_grad_(False)


def project(m, packet):
    assert packet.shape == (8192, 1024) and packet.dtype == np.uint8
    x = m.key(base.gpu(base.values(packet))).half().cpu().numpy()
    assert np.isfinite(x).all()
    return x


def standalone(m, quotes):
    """One quote per row. Match the 128 independent child rows of a 32-record write.

    The legacy send(16) helper batches only 32 child rows. That changes BF16 arithmetic
    enough to fail the exact-equality prerequisite even when every input ID matches.
    """
    assert quotes.shape == (8192, 16)
    out = []
    q = torch.as_tensor(quotes, device='cuda', dtype=torch.long)
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION), torch.autocast('cuda', dtype=torch.bfloat16):
        for batch in q.split(128):
            leaves = m.tree.encode(batch.reshape(256, 8))
            out.append(m.tree.merge(leaves, 1))
    return base.reader.pack(torch.cat(out), 16)


def refresh(m, saved):
    """No source text or contemporaneous write enters this route."""
    old = base.reader.receive(m.tree, saved, 16, 3)[1]
    children = base.reader.send(m.tree, old, 16)[1]
    return old, project(m, children)


def collect(records, weights, check):
    raw = {}
    split = model(weights['Split'])
    initial = base.state(split)
    frozen = base.state(split.tree)
    root = records['Split']['wire']
    for k in ('Split', *probe.ARMS):
        m = split if k == 'Split' else model(weights[k])
        before = base.state(m)
        assert not m.training and not any(p.requires_grad or p.grad is not None for p in m.parameters())
        assert (base.state(m.tree) == frozen) == (k in ('Split', 'Fixed'))
        x = records[k]['ids']
        wire, children = base.reader.send(m.tree, x, 16)
        new = base.reader.receive(m.tree, wire, 16, 3)[1]
        eq(wire, records[k]['wire'], strict=True)
        eq(new, records[k]['new'], strict=True)
        old, rebuilt = refresh(m, root)
        eq(old, records[k]['old'], strict=True)
        # No position or document ID. Quotes are encoded with 16-ID inputs only.
        single = standalone(m, x.reshape(-1, 16))
        query = project(m, single)
        eq(query, project(m, children), strict=True)
        good = np.all(old == x, axis=1)
        eq(rebuilt.reshape(-1, 4, 128)[good], query.reshape(-1, 4, 128)[good], strict=True)
        if check:
            reversed_rows = x.reshape(-1, 16)[::-1].copy()
            eq(single, standalone(m, reversed_rows)[::-1], strict=True)
            # Replace three quarters of each record. Kept pieces must have identical messages.
            altered = x.copy().reshape(-1, 4, 16)
            keep = np.arange(2048) % 4
            change = np.arange(4) != keep[:, None]
            altered[change] = (altered[change]+127) % 10000
            other = base.reader.send(m.tree, altered.reshape(-1, 64), 16)[1]
            eq(children[~change.ravel()], other[~change.ravel()], strict=True)
            assert np.any(children[change.ravel()] != other[change.ravel()])
        a = raw[k] = dict(old=old, new=new, query=query, refresh=rebuilt)
        if k == 'Split':
            original = single
        else:
            a.update(tree=project(split, single), head=project(m, original))
            if k == 'Fixed':
                eq(original, single, strict=True)
                eq(a['tree'], raw['Split']['query'], strict=True)
                eq(a['head'], query, strict=True)
        assert before == base.state(m) and initial == base.state(split)
        print(k, int(good.sum()), 'old exact', flush=True)
        del m
    return raw


def qualify(cfg, raw, ids):
    probe.controls()
    only = {'Split': raw['Split']}
    pilot, _ = probe.rates(only, probe.rankings(only), ids)
    good = probe.gate(pilot)
    assert pilot['prior'] == 1870*4
    cfg['pilot'] = pilot
    cfg['observations'] = observations(SPEC, dict(
        records=(0, len(ids)), versions=(0, len(raw)), quotes=(0, len(ids)*4),
        refresh=(0, int((raw['Practice']['old'] == ids).all(1).sum())),
        fixed=(0, len(ids)), initial=(int(not good), pilot['queries']), ranking=(0, 2), rules=(0, 8)))
    print('Initial', pilot['views']['Initial'], 'cycled', pilot['views']['Cycled']['first'])
    return good


@torch.no_grad()
def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.12)
    setup = out/'setup.json'
    cfg, records, weights = inputs(root)
    ids = records['Split']['ids']
    start = time.monotonic()
    raw = collect(records, weights, mode == 'preflight')
    enc = time.monotonic()-start
    cfg['artifacts'] = {k: {j: fingerprint(v) for j, v in a.items()} for k, a in raw.items()}
    if mode == 'preflight':
        passed = qualify(cfg, raw, ids)
        write(setup, cfg)
        assert passed, 'Unqualified initial retrieval'
        return
    admitted = load(setup)
    pilot = admitted.pop('pilot')
    assert probe.gate(pilot) and all(x['value'] == 0 for x in admitted.pop('observations'))
    assert admitted == cfg
    replay = mode == 'verify'
    hashes = {k: store(out, k, a, replay)[0] for k, a in raw.items()}
    start = time.monotonic()
    ranks = probe.rankings(raw)
    elapsed = time.monotonic()-start
    hashes['ranks'] = store(out, 'ranks', ranks, replay)[0]
    for key in ('', 'Ties'):
        eq(ranks['Initial'+key], ranks['FixedTree'+key])
        eq(ranks['FixedHead'+key], ranks['FixedSaved'+key])
    report = probe.assess(raw, ranks, ids)
    for k, v in pilot['views'].items():
        assert v == report['views'][k]
    report.update(raw=hashes, setup=digest(setup))
    if replay:
        assert report == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(extraction=enc, ranking=elapsed,
                                         peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), report)
    print('Top one', {k: round(v['first'], 5) for k, v in report['views'].items()})
    print('Saved', report['decision'], 'Refresh', report['secondary'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
