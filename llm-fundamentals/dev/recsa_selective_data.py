"""F537. Assemble fitting, growing-bank and transfer questions with disjoint documents."""
import numpy as np
import torch

import pageclose_panel as stream
import recsa_stream_io as io
import recsa_stream_read as reader
import recsa_utility_data as utility
import repfold_panel as fit_panel
from subword_common import HERE, digest, load

SPEC = HERE.parent/'tasks/00525-recsa-selective.json'
EXTRA = {443: ('repfold','51e2b6d26c9ba622b23e1c6b0ed707cc4603d3acf3d14a0fb53dec935e157702'),
         447: ('padfold','f48329ba9962e86bbc98b1cafd96bc2758a59c8f69cd15569ae73563abb36fdc'),
         455: ('runfair','b773af60e5205df2da6fe299131c052b425a7023758c41d9136a4f8a91468805'),
         478: utility.PINS[478],
         531: ('stream','7e30edbaacf061ac2d6e68b7db646cabbde42cddf05747753d9bd2672022b5fe')}
MODULES = ('recsa_selective', 'recsa_selective_gate', 'recsa_selective_data', 'recsa_selective_stats',
           'recsa_selective_time', 'test_recsa_selective', 'audit537')
eq = np.testing.assert_array_equal
arrays = io.arrays


def paths(root):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    p, _, codes = io.sources(root)
    for n, (tag, pin) in EXTRA.items():
        path = p[n] = root / f'exp_{n:05d}' / ('001_'+tag)
        assert digest(path/'verified.json') == pin
        r = load(path/'verified.json')
        assert r == load(path/'scores.json') and r['setup'] == digest(path/'setup.json')
        if n == 531:
            for k, sha in load(path/'setup.json')['code'].items():
                assert digest(HERE/(k+'.py')) == sha
                codes[k] = sha
            assert digest(path/'timings.json') == r['time_sha']
        if n in (443,447,455,531):
            for name, sha in r['raw'].items():
                if n == 531 or name == 'sources' or name.endswith(('-route','-Catch','24576-read')):
                    assert digest(path/(name+'.npz')) == sha
    docs = utility.check({k:p[k] for k in (370,376,386,478)})
    assert docs == 154112
    codes.update({name:digest(HERE/(name+'.py')) for name in MODULES})
    return p, codes, docs


def fitting(p):
    packet = arrays(p[443]/'sources.npz')
    eq(packet['active'], arrays(p[376]/'panel.npz')['active'][256:])
    yes = np.flatnonzero(packet['eligible'])
    assert len(yes) == 1396
    for b in (0, 1):
        records, q, ask = fit_panel.frame(packet,96,b)
        keys = arrays(p[447]/f'g96-b{b}-route.npz')
        prior = arrays(p[455]/f'b{b}-24576-Catch.npz')
        known = arrays(p[455]/f'b{b}-24576-read.npz')
        ids = prior['final']
        loc = fit_panel.labels(packet['bank'][b], ask)
        right = loc[:, None] == ids
        idx = np.searchsorted(yes,ask)
        eq(yes[idx], ask)
        yield dict(query=q, ask=idx, present=loc>=0, target=packet['active'][ask,256:],
                   records=records[ids], observed=prior['observed'], reference=prior['reference'],
                   rank=prior['rank'], accepted=prior['accepted'], winner=known['Catch-full'],
                   cosine=reader.cosine(keys['key'][ids], keys['v']), suffix=known['recent'],
                   located=known['located'], truth=np.where(right.any(1),right.argmax(1)+1,0),
                   shard=np.zeros(len(idx),'i4'))


def rolling(p, source, address, wave, full):
    for b in (0,1):
        records, q, ask = stream.frame(source,b)
        keys = arrays(p[460]/f'b{b}-keys.npz')
        ref = arrays(p[460]/f'b{b}-references.npz')
        parts = []
        for k in (64,) if full else stream.STOPS:
            prior = arrays(p[531]/f'b{b}-{k}-prior.npz')
            prices = arrays(p[531]/f'b{b}-{k}-read.npz')
            keep = np.ones(len(prior['ix']),bool) if full else wave[prior['ask']] == k
            ix = prior['ix'][keep]
            eq(ask[ix],prior['ask'][keep])
            ids = prior['ids'][keep]
            assert ids.min() >= 0 and ids.max() < k*stream.BLOCK
            loc = address[b,ask[ix]]
            assert np.all(loc < k*stream.BLOCK)
            right = loc[:,None] == ids
            parts.append(dict(query=q[ix], ask=ask[ix], present=loc>=0, ids=ids,
                target=source['obs'][ask[ix],320:], records=records[ids],
                observed=prior['observed'][keep], reference=prior['reference'][keep],
                single_observed=prior['single_observed'][keep],
                single_reference=prior['single_reference'][keep],
                cosine=reader.cosine(keys['key'][ids], keys['v'][ix]),
                suffix=ref['recent'][ix], located=ref['located'][ix], old=prior['Two'][keep],
                prior_cost=prices['Two-out'][keep], read=prices['read'][keep],
                truth=np.where(right.any(1),right.argmax(1)+1,0), shard=wave[ask[ix]]))
        yield {key:np.concatenate([part[key] for part in parts]) for key in parts[0]}


def transfer(p):
    raw = arrays(p[524]/'478-reads.npz')
    weights = arrays(p[524]/'478-prior.npz')
    for b, panel in enumerate(utility.transfer(p[478])):
        ix = slice(b*3072, (b+1)*3072)
        yield dict(**panel, old=weights['One'][ix], prior_cost=panel['suffix']-raw['One'][ix],
                   read=raw['read'][ix])


def joined(parts, n):
    left,right = parts
    a = {k:np.concatenate((left[k], right[k])) for k in left}
    eq(np.sort(left['ask']), np.arange(n))
    eq(np.sort(right['ask']), np.arange(n))
    ii = np.lexsort((a['ask'], ~a['present'])).reshape(2,n)
    eq(a['ask'][ii], np.tile(np.arange(n),(2,1)))
    assert a['present'][ii[0]].all() and not a['present'][ii[1]].any()
    assert not a['truth'][ii[1]].any() and (a['truth'][ii[0]] > 0).any()
    for key in ('query','target','shard','suffix'):
        eq(a[key][ii[0]], a[key][ii[1]])
    assert (a['suffix']-a['located']).mean() >= .02
    assert a['records'].shape == (n*2,2,128)
    a['ix'] = ii
    a['group'] = 100*(ii[0]//n)+a['shard'][ii[0]]
    return a


def panels(p, source, address, wave):
    result = {455:joined(fitting(p),1396), 531:joined(rolling(p,source,address,wave,False),1920),
              478:joined(transfer(p),3072)}
    queries = set()
    for a in result.values():
        keys = set(map(bytes,a['query']))
        assert len(keys) == len(a['ix'][0]) and queries.isdisjoint(keys)
        queries.update(keys)
    return result


def setup(root):
    cfg, _, source, address, wave, models = io.setup(root)
    p, code, docs = paths(root)
    cfg.update(spec_sha256=digest(SPEC), code=code, docs=docs,
               archives={str(n):h for n,(_,h) in {**io.PINS,**EXTRA}.items()})
    tables = (models[1].prior.cpu().numpy().astype('f8'), models[1].letters.cpu().numpy())
    return cfg, p, source, address, wave, models, tables, panels(p,source,address,wave)
