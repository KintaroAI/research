"""F471. Compare original and rebuilt compact addresses using frozen F457 mixed archives."""
from pathlib import Path
import sys
import time

import numpy as np
import torch

from subword_common import HERE, digest, fingerprint, load, observations, stream, write
from subword_countwords import store
from subword_open import reader
from subword_trust import frozen, ref
import reindex_panel as panel
import reindex_read as cache
import tag_index as tags
import tag_scores as scores

SPEC = HERE.parent/'tasks/00459-subword-tags.json'
F457 = '2087b22a7e0231ad92aa9e639fa0d8dc7bec8065338241a1966c5d644c2879cd'
CODE = ('subword_tags', 'tag_index', 'tag_scores', 'test_subword_tags', 'audit471')
eq = np.testing.assert_array_equal
FIELDS = ('loc', 'age', 'text', 'source', 'letters', 'records', 'vocab', 'BookendsRead', 'LatestRead', 'Recent')


def inputs(root):
    prior = root/'exp_00457/001_reindex'
    old = load(prior/'verified.json')
    proof = load(prior/'setup.json')
    assert digest(prior/'scores.json') == digest(prior/'verified.json') == F457
    assert digest(prior/'setup.json') == old['setup']
    assert digest(prior/'records.npz') == old['raw']
    assert old['decision'] == dict(search='success', use='success')
    assert all(digest(HERE/(k+'.py')) == sha for k, sha in proof['code'].items())
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    corpus = root/'exp_00257/001_corpus'
    dense = root/'exp_00258/001_dense'
    assert digest(corpus/'verified.json') == proof['f257']
    assert digest(corpus/'train.bin') == load(corpus/'verified.json')['splits']['train']['sha']
    assert digest(dense/'verified.json') == proof['f258']
    assert digest(dense/'terminal.pt') == load(dense/'verified.json')['training']['weights']
    assert digest(root/'exp_00442/001_lifespan/verified.json') == proof['f442']
    limit = root/'exp_00430/001_trust/verified.json'
    assert digest(limit) == proof['f430']
    assert proof['cuts']['Lexical'] == load(limit)['cutoffs']['Lexical']['bits']
    assert proof['device'] == torch.cuda.get_device_name() and '4090' in proof['device']
    assert proof['torch'] == str(torch.__version__) and proof['numpy'] == np.__version__
    cfg = {k: proof[k] for k in ('device', 'torch', 'numpy', 'f257', 'f258', 'f430', 'f442')}
    code = {**proof['code'], **{k: digest(HERE/(k+'.py')) for k in CODE}}
    cfg.update(f457=F457, spec_sha256=digest(SPEC), cutoff=proof['cuts']['Lexical'],
               reader=proof['frozen'][1], code=code)
    with np.load(prior/'records.npz') as z:
        a = {k: z[k] for k in FIELDS}
    eq(a['source'][a['loc']], a['text'][:, :64])
    eq(a['age'], panel.rotations(a['loc']))
    eq(a['vocab'][a['records'][0]], a['source'])
    for arm in tags.ARMS:
        start = 1+6*panel.ARMS.index(arm)
        eq(a['vocab'][a['records'][start:start+6]], a[arm+'Read'])
    blocks = stream(corpus, 'train')[:65536*64].reshape(65536, 64)
    a['df'] = tags.frequency(blocks)
    eq(a['df'], tags.count_again(blocks))
    return cfg, a, dense, prior, proof, old


def qualify(a, cfg, lm, prior, proof, old, check):
    tags.controls()
    scores.controls()
    cfg['unchanged'] = tags.construct(a)
    assert panel.lexical_lists(a) == proof['posting_work']
    cfg['static'] = tags.baseline(a)
    cfg['tag_bytes'] = {k: a[k+'Tags'].nbytes for k in tags.SAVED}
    cfg['counts'] = {k: int((a[k+'Tags'] != tags.PAD).sum()) for k in tags.SAVED}
    cfg['table_bytes'] = a['df'].nbytes
    assert cfg['tag_bytes']['Rare16'] == 2048*32 and cfg['table_bytes'] == 40000
    assert frozen(lm) == cfg['reader']
    if check:
        for x in (a['text'][:32], a['text'][:32, :96], a['text'][:32, 64:]):
            ref.causal(lm, x)
    eq(a['Recent'], ref.price(lm, a['text'][:, 64:96], a['text'][:, 96:]))
    data, cfg['control_work'] = scores.evaluate(a, lambda x, y: ref.price(lm, x, y), cfg['cutoff'], ('Bank',))
    with np.load(prior/'records.npz') as z:
        for phase in ('Observed', 'Future'):
            old_prices = cache.find(z[phase+'Code'], z[phase+'Price'], a[phase+'Code'])
            eq(old_prices, a[phase+'Price'])
        for arm, scope, kind in tags.rows(('Bank',)):
            eq(a[scope+'Bank'], z[scope+'Lexical'])
            k = arm+scope+kind
            prev = arm+scope+'Lexical'
            for name in ('Slot', 'Gap', 'Keep', 'Gain'):
                eq(a[k+name], z[prev+name])
            for issued, reference in zip(data[k], old['rows'][prev], strict=True):
                assert all(reference[metric] == value for metric, value in issued.items())
    assert frozen(lm) == cfg['reader']
    cfg['inputs'] = {k: fingerprint(v) for k, v in a.items()}
    return sum(x['hits']/panel.Q <= .4 or x['shifted']/panel.Q >= .05 for x in cfg['static'])


@torch.no_grad()
def main(mode, out, root):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.10)
    out.mkdir(parents=True, exist_ok=True)
    check, replay = mode == 'preflight', mode == 'verify'
    begin = time.monotonic()
    cfg, a, dense, prior, proof, old = inputs(root)
    lm = reader('Dense', dense, None, None).requires_grad_(False)
    failed = qualify(a, cfg, lm, prior, proof, old, check)
    setup = out/'setup.json'
    if check:
        cfg['observations'] = observations(SPEC, dict(
            archives=(0, 2), ranks=(0, 65536), baseline=(0, 12),
            search=(failed, 2), reader=(0, 32), tags=(0, 6), decision=(0, 6)))
        write(setup, cfg)
        print('All', cfg['static'], 'bytes', cfg['tag_bytes'])
        assert failed == 0, 'Hold until full static controls pass'
        return
    verified = load(setup)
    assert all(item['value'] == 0 for item in verified.pop('observations'))
    assert failed == 0 and verified == cfg
    qualified = time.monotonic()
    tags.remaining(a)
    ready = time.monotonic()
    print('Full and compact lists ranked. Scoring frozen candidates.')
    rows, work = scores.evaluate(a, lambda x, y: ref.price(lm, x, y), cfg['cutoff'])
    finished = time.monotonic()
    ci = scores.bootstrap(scores.tests(a))
    result = dict(rows=rows, work=work, seed=4712, intervals=ci,
                  decision=scores.decide(ci), setup=digest(setup))
    assert frozen(lm) == cfg['reader']
    # The union of cached costs grows during the main study. The reference decisions must not.
    for k, sha in cfg['inputs'].items():
        if k not in ('ObservedCode', 'ObservedPrice', 'FutureCode', 'FuturePrice'):
            assert fingerprint(a[k]) == sha
    result['raw'] = store(out, 'records', a, replay)[0]
    if replay:
        assert result == load(out/'scores.json')
    else:
        write(out/'resources.json', dict(setup=qualified-begin, rankings=ready-qualified,
                                         prices=finished-ready, peak=torch.cuda.max_memory_reserved()))
    write(out/('verified.json' if replay else 'scores.json'), result)
    print(result['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight', 'run', 'verify')
    main(sys.argv[1], *map(Path, sys.argv[2:]))
