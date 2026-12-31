"""F542. Separate historical calibration panel and fresh chronological streams."""
import numpy as np
import tokenizers

import lexbank_panel as panel
import recsa_selective_data as prior
from freshnames_panel import documents
from recsa_utility import save
from subword_common import HERE, digest, load, write

SPEC = HERE.parent/'tasks/00530-recsa-calibration.json'
PIN = 'c88a1c089baa1968e0c5b20f5048558d33f0a2d550788b1e8601fb6d8738c53e'
SHARDS = ('data33.json','data34.json')
MODULES = ('recsa_calibration','recsa_calibration_data','recsa_calibration_stats',
           'test_recsa_calibration','audit542')
eq = np.testing.assert_array_equal
arrays = prior.arrays


def bind(root):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    paths, code, count = prior.paths(root)
    path = paths[537] = root/'exp_00537/001_selective'
    assert digest(path/'verified.json') == PIN
    r = load(path/'verified.json')
    assert r == load(path/'scores.json') and r['setup'] == digest(path/'setup.json')
    for tag in ('fit','478-read','478-choices'):
        assert r['raw'][tag] == digest(path/(tag+'.npz'))
    for n in (478,537):
        for k, sha in load(paths[n]/'setup.json')['code'].items():
            assert digest(HERE/(k+'.py')) == sha
            code[k] = sha
    code.update({name:digest(HERE/(name+'.py')) for name in MODULES})
    archives = {str(n):h for n,(_,h) in {**prior.io.PINS,**prior.EXTRA}.items()}
    archives['537'] = PIN
    return paths,dict(spec_sha256=digest(SPEC), code=code, docs=count, archives=archives)


def prepare(root, paths):
    # The shared F478 sampler has a module-level tuple of source filenames.
    # It is isolated to this CPU preflight process, restored before loading models.
    orig = panel.SHARDS
    try:
        panel.SHARDS = SHARDS
        corpus,shards,seen,history,freq = panel.inputs(root)
        for n in (370,376,386,478):
            seen.update(documents(load(paths[n]/'rows.json')))
        pool,stats = panel.windows(corpus,shards,seen,history)
        hits = panel.filtered(corpus,pool,freq)
        for n in panel.SIZES:
            answer = panel.select(n,pool)
            if answer is not None:
                packet,rows = answer
                counts = panel.check(packet,rows,seen,history)
                screen = dict(stats=stats,hits=hits,shards=shards,n=n,excluded=len(seen),
                              tokenizers=tokenizers.__version__,F342_distractors_only=counts)
                return packet,rows,screen
        raise ValueError('Insufficient disjoint stories for both fresh banks')
    finally:
        panel.SHARDS = orig


def schedule(rows):
    # The membership and order have no dependence on source condition or forecast.
    n = len(rows)
    assert n in panel.SIZES
    order = np.array(sorted(range(n),key=lambda i:(rows[i]['shard'],rows[i]['index'])))
    for part,shard in zip(np.split(order,2),SHARDS,strict=True):
        assert len(part)%128 == 0 and all(rows[k]['shard'] == shard for k in part)
        assert np.all(np.diff([rows[k]['index'] for k in part]) > 0)
    return order


def store(out, prepared):
    packet,rows,screen = prepared
    write(out/'rows.json',rows)
    return dict(origins=digest(out/'rows.json'),sources=save(out/'sources.npz',packet,False),
                screen=screen)


def restore(out, cfg):
    assert digest(out/'rows.json') == cfg['origins']
    assert digest(out/'sources.npz') == cfg['sources']
    packet = arrays(out/'sources.npz')
    order = schedule(load(out/'rows.json')['active'])
    assert len(order) == cfg['screen']['n'] == len(packet['active'])
    return packet,order
