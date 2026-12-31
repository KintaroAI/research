"""F457. Read frozen F442 archives using changing or independent address functions."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, fingerprint, load, observations, write
from subword_countwords import store
from subword_open import reader
from subword_trust import frozen, pinned, ref
from indirect_probe import bits
import subword_backtest as f437
import backoff_probe as calc
import reindex_panel as panel
import reindex_read as lookup
import reindex_score as score

SPEC = HERE.parent/'tasks/00445-subword-reindex.json'
PARENT = '622f531cc04e97c7d1049265a93648caf566924661196fe34b3ca0e5e6eaf2a1'
TRAINING = 'f2ec8036fa3642d367030ce5838359550c3e27eb37ea68888e38f99a70116486'
CODE = ('subword_reindex', 'reindex_panel', 'reindex_read', 'reindex_score', 'test_subword_reindex',
        'audit457', 'subword_common', 'subword_model', 'reindex_view')
eq = np.testing.assert_array_equal


def inputs(root):
    cfg, a, initial, dense = f437.inputs(root)
    parent = root/'exp_00437/001_backtest'
    assert digest(parent/'scores.json') == digest(parent/'verified.json') == PARENT
    old, setup = load(parent/'verified.json'), load(parent/'setup.json')
    assert old['setup'] == digest(parent/'setup.json') and old['raw'] == digest(parent/'records.npz')
    assert all(setup[k] == v for k, v in cfg.items())
    file = root/'exp_00430/001_trust'
    limits = load(file/'verified.json')['cutoffs']
    cuts = {k: limits[k]['bits'] for k in ('Learned', 'Lexical')}
    with np.load(file/'records.npz') as z:
        for k, v in cuts.items():
            assert calc.limits(z['Cal'+k+'Margin'])['Hard'] == v
    assert cuts['Lexical'] == cfg['cutoffs']['Lexical']['Hard']
    home = root/'exp_00442/001_lifespan'
    training, final = load(home/'setup.json'), load(home/'verified.json')
    assert digest(home/'scores.json') == digest(home/'verified.json')
    assert TRAINING == digest(home/'setup.json') == final['setup']
    assert training['device'] == cfg['device'] and training['torch'] == cfg['torch']
    paths, states = {}, {}
    for g, name in enumerate(['Split', 'Practice', 'Pair']):
        assert training['weights'][str(g)] == digest(initial[name])
        paths['G'+str(g)] = initial[name]
    for arm in panel.ARMS:
        for g in range(3, panel.H):
            k = panel.writer(arm, g)
            run = final['training'][k]
            states[k] = run['state']
            paths[k] = home/(k+'.pt')
            before = training['initial'] if g == 3 else states[panel.writer(arm, g-1)]
            assert run['initial'] == before and run['steps'] == 6000
            assert digest(paths[k]) == run['model']['sha']
    assert len(paths) == 15
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    cfg['code'].update({m: digest(HERE/(m+'.py')) for m in CODE})
    cfg.update(spec_sha256=digest(SPEC), f437=PARENT, f442=digest(home/'verified.json'),
               training=TRAINING, checkpoints={k: digest(p) for k, p in paths.items()},
               fixed_file=paths['G2'].stat().st_size, cuts=cuts)
    return cfg, a, paths, states, dense, parent, setup


def project(m, records):
    wire, children = pinned.base.reader.send(m.tree, records, 16)
    return wire, pinned.project(m, children).reshape(panel.M, 4, 128)


def query(m, seen, check):
    batch = np.zeros((8192, 16), seen.dtype)
    batch[:2*panel.N] = seen.reshape(-1, 16)
    packet = pinned.standalone(m, batch)
    x = pinned.project(m, packet)
    if check:
        batch[1::2] = (batch[1::2]+337) % 10000
        other = pinned.standalone(m, batch)
        eq(other[::2], packet[::2])
        eq(pinned.project(m, other)[::2], x[::2])
        assert (other[1::2] != packet[1::2]).any(1).all()
    return x[:2*panel.N].reshape(panel.N, 2, 128)


def base_panel(a, current, lm, check, parent, original):
    # Assemble the original panel explicitly. The working array map also
    # contains the six-date controls and posting lists at this stage.
    old = {k: a[k] for k in ('available', 'loc', 'starts', 'text', 'source', 'absent', 'letters')}
    old['wire'] = a['G0Wire'].copy()
    old['wire'][1::2] = a['G1Wire'][1::2]
    old['archive'] = pinned.base.reader.receive(current.tree, old['wire'], 16, 3)[1]
    old['keys'] = project(current, old['archive'])[1]
    old['query'] = a['G2Query']
    groups, gate = f437.qualify(lm, old, check)
    assert groups == original['groups'] and all(gate.values())
    assert {k: fingerprint(v) for k, v in old.items()} == original['inputs']
    with np.load(parent/'records.npz') as z:
        for k, v in old.items():
            eq(v, z[k])
        if check:
            lookup.qualification(lambda x, y: ref.price(lm, x, y), z, a['text'][:, 64:96], a['text'][:, 96:])
    a['Recent'] = old['Recent']
    return groups


def qualify(m, lm, a, arm):
    read = a[arm+'CurrentRead'] = pinned.base.reader.receive(m.tree, a[arm+'G5Wire'], 16, 3)[1]
    loc, obs, future = a['loc'], a['text'][:, 64:96], a['text'][:, 96:]
    ok = (read == a['source']).all(1)
    q, k = [panel.directions(a[arm+'G5'+name]) for name in ('Query', 'Keys')]
    ranked = panel.learned(q, k, False)
    prices = [bits(ref.price(lm, np.hstack((read[ids], obs)), future)) for ids in (loc, panel.wrong(loc))]
    direct, wrong = prices
    if arm == 'Bookends':
        calc.controls(bits(a['Recent'][:32]), direct[:32], np.arange(32) % 2 == 0)
    out = []
    for i in range(2):
        ask, bank = panel.parts(i, False)
        row = dict(bank=i, arm=arm, full=int(ok[bank].sum()), eligible=int(ok[loc[ask]].sum()),
                   recent=float(bits(a['Recent'][ask]).mean()), direct=float(direct[ask].mean()),
                   wrong=float(wrong[ask].mean()))
        for name, found in [('Current', ranked), ('Lexical', a['PresentLexical'])]:
            row[name] = int((found[ask] == loc[ask, None]).sum())
            row[name+'Shift'] = int((found[ask] == panel.wrong(loc[ask])[:, None]).sum())
        out.append(row)
    return out


def gates(rows):
    assert len(rows) == 8
    reads = sum(int(r['full']/panel.B < .85 or r['eligible']/panel.Q < .85
                    or r['recent']-r['direct'] < .10 or r['wrong']-r['direct'] < .20) for r in rows)
    ranks = sum(int(r['Current']/panel.Q < .10 or r['Lexical']/panel.Q < .40
                    or max(r['CurrentShift'], r['LexicalShift'])/panel.Q >= .05) for r in rows)
    return reads, ranks


def controls(cfg, lm, a, paths, states, check, parent, original):
    panel.controls()
    score.controls()
    a['age'] = panel.rotations(a['loc'])
    cfg['posting_work'] = panel.lexical_lists(a)
    cfg['posting_bytes'] = sum(a[key+str(b)].nbytes for key in ('ptr', 'ids') for b in range(2))
    cfg['states'], cfg['current'] = {}, []
    for k, path in paths.items():
        m = pinned.model(path)
        state = cfg['states'][k] = frozen(m)
        if k in states:
            assert state == states[k]
        if k[-1] in '0125':
            a[k+'Wire'], a[k+'Keys'] = project(m, a['source'])
        if k[-1] in '25':
            a[k+'Query'] = query(m, a['text'][:, 64:96], check)
        if k == 'G2':
            assert state == cfg['frozen'][0]
            cfg['address_bytes'] = sum(p.numel()*p.element_size() for module in [m.tree, m.key]
                                       for p in module.parameters())
            cfg['prior'] = base_panel(a, m, lm, check, parent, original)
        if k[-1] == '5':
            cfg['current'].extend(qualify(m, lm, a, k[:-2]))
        assert state == frozen(m)
        del m
    assert len(set(cfg['states'].values())) == 15 and frozen(lm) == cfg['frozen'][1]
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}


def archives(cfg, a, paths):
    for arm in panel.ARMS:
        for g in range(3, 5):
            k = panel.writer(arm, g)
            m = pinned.model(paths[k])
            a[k+'Wire'], a[k+'Keys'] = project(m, a['source'])
            assert frozen(m) == cfg['states'][k]
            del m
        m = pinned.model(paths[arm+'G5'])
        read, keys = [], []
        for g in range(panel.H):
            saved = a[panel.writer(arm, g)+'Wire']
            decoded = pinned.base.reader.receive(m.tree, saved, 16, 3)[1]
            fresh = project(m, decoded)[1]
            good = (decoded == a['source']).all(1)
            eq(fresh[good], a[arm+'G5Keys'][good])
            read.append(decoded)
            keys.append(fresh)
        eq(read[-1], a[arm+'CurrentRead'])
        a[arm+'Read'], a[arm+'Refresh'] = np.stack(read), np.stack(keys)
        assert frozen(m) == cfg['states'][arm+'G5']
        del m
        print(arm, 'archive ready', flush=True)


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(exist_ok=True, parents=True)
    check, replay = mode == 'preflight', mode == 'verify'
    start = time.monotonic()
    cfg, a, paths, states, dense, parent, original = inputs(root)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    assert frozen(lm) == cfg['frozen'][1]
    controls(cfg, lm, a, paths, states, check, parent, original)
    reads, ranks = gates(cfg['current'])
    setup = out/'setup.json'
    if check:
        cfg['observations'] = observations(SPEC, dict(
            checkpoints=(0, len(paths)), panel=(0, panel.N), read=(reads, 8), rank=(ranks, 8),
            prices=(0, 32), records=(0, 4), tradeoffs=(0, 6)))
        for r in cfg['current']:
            print(r)
        write(setup, cfg)
        assert reads == ranks == 0, 'Stop on failed prerequisites'
        return
    proof = load(setup)
    assert all(x['value'] == 0 for x in proof.pop('observations'))
    assert reads == ranks == 0 and cfg == proof
    ready = time.monotonic()
    archives(cfg, a, paths)
    written = time.monotonic()
    panel.rank(a)
    ranked = time.monotonic()
    work = lookup.measure(a, lambda x, y: ref.price(lm, x, y), cfg['cuts'])
    finished = time.monotonic()
    report = score.report(a)
    assert all(fingerprint(a[k]) == v for k, v in cfg['inputs'].items())
    assert frozen(lm) == cfg['frozen'][1]
    report.update(raw=store(out, 'records', a, replay)[0], setup=digest(setup), work=work)
    if replay:
        assert report == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(controls=ready-start, archives=written-ready,
                                         rank=ranked-written, price=finished-ranked,
                                         peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), report)
    print(report['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
