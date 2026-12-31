"""F531. Verify model identities, training separation, story windows and F460 references."""
import numpy as np
import torch

import offset_model
import pageclose_panel as panel
import recsa_assignment_rules as rules
import recsa_stream_stats as stats
import recsa_utility_data as source
import recsa_utility_model as utility
from subword_common import HERE, digest, fingerprint, load, vector

SPEC = HERE.parent/'tasks/00519-recsa-stream.json'
PINS = {**{k:source.PINS[k] for k in [258, 370, 376, 386]},
        460: ('pageclose','24d17a8ea1bc3333a4407f7eb4b3c57127f686c06664b44bc7ff988270c0277d'),
        524: ('utility','dbf04b6e5872089def2cf173b9c28f87747a47c9523c5d8b3cfc0610cad59e47'),
        527: ('assignment','2495061961f41cfb994655ac6395a95c08b8d13b7443f3776cc702ca696fd836')}
MODULES = ('recsa_stream_bench', 'recsa_stream_io', 'recsa_stream_stats', 'recsa_stream_read',
           'test_recsa_stream', 'audit531')
eq = np.testing.assert_array_equal


def arrays(path):
    with np.load(path) as packet:
        return dict(packet)


def sources(root):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    results, setups, paths = {}, {}, {}
    for n, (tag, pin) in PINS.items():
        p = paths[n] = root/f'exp_{n:05d}'/('001_'+tag)
        assert digest(p/'verified.json') == pin
        r = results[n] = load(p/'verified.json')
        setups[n] = load(p/'setup.json')
        assert r == load(p/'scores.json')
        assert digest(p/'setup.json') == (r['training'] if n == 258 else r)['setup']
        if n >= 460:
            for k, sha in r['raw'].items():
                if n != 460 or k.endswith(('keys', 'references', 'Cap', 'read')):
                    assert digest(p/(k+'.npz')) == sha
    assert digest(paths[258]/'terminal.pt') == results[258]['training']['weights']
    assert digest(paths[370]/'Random-4096.pt') == results[370]['training']['hashes']['Random-4096']
    assert digest(paths[524]/'Utility.pt') == results[524]['training']['Utility']['weights']
    assert digest(paths[460]/'endings.npz') == setups[460]['sources']
    assert setups[527]['f524'] == PINS[524][1]
    assert setups[386]['rules']['Two'] == setups[460]['rule']
    codes = {k:digest(HERE/(k+'.py')) for k in MODULES}
    for n in (460,527):
        for k, sha in setups[n]['code'].items():
            assert digest(HERE/(k+'.py')) == sha
            codes[k] = sha
    return paths, setups, codes


def stories(paths):
    seen, rows = set(), {}
    for n in (370,376,386):
        p = paths[n]
        assert digest(p/'source.json') == load(p/'setup.json')['source']
        assert digest(p/'rows.json') == load(p/'source.json')['rows']
        assert digest(p/'panel.npz') == load(p/'source.json')['panel']
        rows[n] = load(p/'rows.json')
        docs = [r['doc'] for group in rows[n].values() for r in group]
        assert len(set(docs)) == len(docs) and seen.isdisjoint(docs)
        seen.update(docs)
    a = arrays(paths[460]/'endings.npz')
    counts = panel.validate(a)
    history = np.array([rows[386]['active'][k+256]['offset'] for k in a['selected']])
    assert np.all(a['offset']+320 >= history+288)
    eq(a['new'], a['offset']+224 >= history+288)
    assert int(a['new'].sum()) == 623
    old = np.vstack([arrays(paths[n]/'panel.npz')['active'] for n in (376, 386)])
    assert set(map(bytes, old[:, -32:])).isdisjoint(map(bytes, a['obs'][:, 320:]))
    assert set(map(bytes, old[:, 160:256])).isdisjoint(map(bytes, a['obs'][:, 224:320]))
    address, wave = stats.route(a['bank'], a['selected'], panel.STOPS, panel.BLOCK)
    for k in panel.STOPS:
        assert int((wave <= k).sum()) == counts[str(k)][0]
    masked = a['obs'].copy()
    masked[:, 128:224] = 9999
    masked[:, 320:] = 9998
    for b in (0, 1):
        original = panel.frame(a, b)
        changed = panel.frame({**a, 'obs':masked}, b)
        for x, y in zip(original, changed, strict=True):
            eq(x,y)
        ref = arrays(paths[460]/f'b{b}-references.npz')
        assert (ref['recent']-ref['located']).mean() >= .02
    return a, address, wave, len(seen)


def frozen(models):
    lm, model, (_, _, _, utility_head, linear_head) = models
    return [fingerprint(vector(x).cpu().numpy()) for x in (lm, model, utility_head, linear_head)]


def setup(root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.cuda.set_per_process_memory_fraction(.30)
    assert '4090' in torch.cuda.get_device_name()
    paths, setups, codes = sources(root)
    a, address, wave, docs = stories(paths)
    lm = source.reader(paths[258])
    def weights(path):
        return torch.load(path, map_location='cpu', weights_only=True)
    state = weights(paths[370]/'Random-4096.pt')
    writer = offset_model.fresh(state)
    writer.load_state_dict(state)
    writer.cuda().eval().requires_grad_(False)
    head = utility.start()
    head.load_state_dict(weights(paths[524]/'Utility.pt'))
    head.eval().requires_grad_(False)
    linear = rules.Linear().double()
    with np.load(paths[527]/'learning.npz') as f:
        linear.map.load_state_dict({k:torch.from_numpy(f[k]) for k in ('weight','bias')})
    linear.eval().requires_grad_(False)
    with np.load(paths[524]/'training.npz') as f:
        scorers = (f['mean'], f['scale'], setups[460]['rule'], head, linear)
    models = (lm, writer, scorers)
    cfg = dict(spec_sha256=digest(SPEC), code=codes, docs=docs,
               archives={str(n):h for n, (_, h) in PINS.items()}, frozen=frozen(models),
               device=torch.cuda.get_device_name(), torch=str(torch.__version__), numpy=np.__version__)
    assert cfg['frozen'][0] == setups[524]['frozen']
    return cfg, paths[460], a, address, wave, models
