"""F352 CPU recount. Audit source assignments, all finalists, prices, guard and effects."""
from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np

from audit257 import load, digest
from audit325 import equal_summary
from audit329 import arrays
from wordindex_panel import paths

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00340-subword-storybank.json'
F348 = '0b9abcd0dede19beadf3ef80247f58836729442419c48634763493b5cc19b64b'
eq = np.testing.assert_array_equal
METHODS = ('Grouped', 'Order', 'Sign', 'Float', 'Trigram')


def sources(data):
    assert digest(SPEC.with_suffix('.md')) == load(SPEC)['plan_sha256']
    path = data/'exp_00348/001_gap'
    assert digest(path/'verified.json') == F348
    result = load(path/'verified.json')
    assert result == load(path/'scores.json') and result['setup'] == digest(path/'setup.json')
    cfg = load(path/'setup.json')
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py')) == h
    assert cfg['source'] == digest(path/'source.json')
    meta = load(path/'source.json')
    assert digest(path/'rows.json') == meta['rows']
    assert len({row['doc'] for row in load(path/'rows.json')}) == 8704
    assert meta['panels']['source'] == digest(path/'panel.npz')
    assert meta['panels']['Gap32'] == digest(path/'Gap32/panel.npz')
    for k,h in result['conditions']['Gap32']['raw'].items():
        assert digest(path/'Gap32'/(k+'.npz')) == h
    source = arrays(path/'panel.npz')
    packet = arrays(path/'Gap32/panel.npz')
    for k in ('arrival','trials'):
        eq(source[k], packet[k])
    eq(np.sort(packet['arrival'].ravel()), np.arange(8704))
    eq(np.sort(packet['trials'][:512]), np.arange(512))
    eq(np.sort(packet['trials'][512:]), np.arange(512,8704))
    x = packet['windows']
    assert x.shape == (8704,192)
    eq(x[:, :64], source['windows'][:, :64])
    eq(x[:, 64:], source['windows'][:, 96:])
    assert len(set(map(bytes, x[:, :64]))) == len(x)
    return packet, cfg


def refusal(observed, reference, n, info):
    assert np.isfinite(observed).all() and observed.min() >= 0
    assert np.isfinite(reference).all() and reference.min() >= 0
    rank = np.argsort(observed.sum(-1), axis=1, kind='stable')[:, 0]
    eq(rank, info['rank'])
    chosen = observed[np.arange(len(rank)), rank, 32:]
    delta = (reference-chosen).sum(1)
    np.testing.assert_allclose(delta, info['gain'], atol=1e-11, rtol=0)
    accepted = delta > math.log2(n)
    eq(accepted, info['accepted'])
    return rank, accepted


def features(data, out, orig, refs):
    p = paths(data)
    ref = data/'exp_00348/001_gap/Gap32'
    keys = arrays(out/'keys.npz')
    trial = np.argsort(orig['trials'][512:])[:4096]
    with np.load(ref/'features.npz') as f:
        eq(keys['p0'], f['record'])
        eq(keys['q0'].reshape(4096, 6, 1024), f['query'].reshape(8192, 6, 1024)[trial])
    eq(refs['suffix'], arrays(ref/'results-Suffix.npz')['cost'][trial])
    for j,k in enumerate(('First','Second','Third','Recent')):
        eq(refs['located'][j::4], arrays(ref/('results-'+k+'.npz'))['cost'][trial[j::4]])
    projection = np.random.default_rng(3252).standard_normal((512,384), dtype='f4').astype('f8')
    with np.load(p[301]/'key-Both.npz') as means:
        def coords(k, n):
            v = keys[k+'0'].view('<f2').astype('f8')
            center = means[k+'val'].view('<f2').mean(0, dtype='f8')
            avg = v.reshape(n,-1,512).mean(1)-center
            u = avg/np.sqrt((avg*avg).sum(1,keepdims=True))
            signs = (projection.T @ u.T).T >= 0
            eq(signs, np.unpackbits(keys[k+'s'], axis=1))
            return u, 2.*signs-1
        a,sign = coords('p',8192)
        b,query = coords('q',4096)
    return a,b,sign,query


def assigned(size, rng, x):
    shared = 128 if size == 384 else 4096
    active = size-shared
    labels = []
    for i, records in enumerate(x['bank']):
        first = (i//2)*active
        group = np.arange(first, first+active)
        extra = 4096+(i//2)*shared+np.arange(shared)
        eq(records, rng.permutation(np.concatenate((group+(i%2)*2048, extra))))
        queries = rng.permutation(np.concatenate((group, group+2048)))
        eq(x['query'][i], queries)
        reverse = {t:j for j,t in enumerate(records)}
        labels.extend(reverse.get(t,-1) for t in queries)
    labels = np.array(labels)
    q = x['query'].ravel()
    yes, no = [np.flatnonzero(mask) for mask in (labels >= 0, labels < 0)]
    a, b = (idx[np.argsort(q[idx])] for idx in (yes,no))
    eq(q[a], np.arange(4096))
    eq(q[b], np.arange(4096))
    return labels,a,b


def triples(words, questions, pieces):
    """Build the inverse index from query triples, then score each record column."""
    def parts(row):
        s = b''.join(pieces[t] for t in row).decode('utf8','replace').casefold()
        return set(zip(s,s[1:],s[2:]))
    posting = defaultdict(list)
    lens = []
    for i,row in enumerate(questions):
        keys = parts(row)
        lens.append(len(keys))
        for key in keys:
            posting[key].append(i)
    table = {k:np.asarray(x,dtype='i4') for k,x in posting.items()}
    kinds = np.asarray(lens)
    scores = np.zeros((len(questions),len(words)))
    for j,row in enumerate(words):
        keys = parts(row)
        match = [table[k] for k in keys if k in table]
        if match:
            count = np.bincount(np.concatenate(match), minlength=len(questions))
            scores[:, j] = count/(len(keys)+kinds-count)
    return np.argsort(-scores, axis=1, kind='stable')[:, :4]


def audit_tree(z, k, i, addresses, questions):
    depth = 7 if len(addresses) == 384 else 11
    layout, summary, path, leaves = [z[k+'-'+tag][i] for tag in ('layout','summary','path','leaf')]
    eq(np.sort(layout.ravel()), np.arange(len(addresses)))
    if k == 'Order':
        eq(layout.ravel(), np.arange(len(addresses)))
    else:
        assert (layout.ravel() != np.arange(len(addresses))).any()
    assert summary.shape == (2*(1<<depth)-2,384)
    live = np.ones((len(questions),1), dtype='i8')
    offset = 0
    for level in range(1, depth+1):
        count = 1<<level
        total = addresses[layout].reshape(count,-1,384).sum(1)
        norms = np.linalg.norm(total, axis=1, keepdims=True)
        raw = total/np.where(norms == 0, 1., norms)
        actual = summary[count-2:2*count-2]
        np.testing.assert_allclose(actual, raw, atol=1.3e-4, rtol=0)
        kids = np.repeat(live*2, 2, axis=1)
        kids[:, 1::2] += 1
        eq(path[:, offset:offset+kids.shape[1]], kids)
        offset += kids.shape[1]
        scores = np.empty(kids.shape)
        for j in range(0,len(kids),64):
            part = slice(j,j+64)
            scores[part] = (questions[part,None,:]*summary[kids[part]-2]).sum(2)
        live = np.take_along_axis(kids, np.argsort(-scores,axis=1,kind='stable')[:,:16],axis=1)
    assert offset == path.shape[1] == (126 if depth == 7 else 254)
    eq(leaves, layout[live-(1<<depth)].reshape(len(live),48))
    ordered = np.sort(leaves,axis=1)
    assert np.all(np.diff(ordered,axis=1)>0)
    check = []
    for j in range(0,len(live),64):
        part = slice(j,j+64)
        score = (addresses[ordered[part]] == questions[part,None,:]).sum(2)
        best = np.argsort(-score,axis=1,kind='stable')[:,:4]
        check.append(np.take_along_axis(ordered[part],best,axis=1))
    return np.vstack(check)


def finalists(rank, storage, info, text, vocab):
    p,q,ps,qs = info
    for i,(bank,ask) in enumerate(zip(rank['bank'],rank['query'],strict=True)):
        for k in ('Order','Grouped'):
            eq(rank[k][i],audit_tree(storage,k,i,ps[bank],qs[ask]))
        eq(rank['Trigram'][i], triples(text[bank,:64],text[ask,64:160],vocab))
        for k,queries,rows in [('Float',q[ask],p[bank]),('Sign',qs[ask],ps[bank])]:
            for j in range(0,len(queries),64):
                part = queries[j:j+64]
                score = rows @ part.T
                expected = np.argsort(-score.T,axis=1,kind='stable')[:,:4]
                eq(rank[k][i,j:j+64],expected)


def interval(x):
    means = x.reshape(1024,4).sum(1)/4
    draw = np.random.default_rng(3523).integers(len(means), size=(5000,len(means)))
    samples = means[draw].mean(1)
    return dict(estimate=x.mean(), ci95=np.percentile(samples,[2.5,97.5]))


def recount(out,n,ranks,assignment,prior,refs):
    labels,yes,no = assignment
    ix = ranks['query'].ravel()
    suffix = refs['suffix']
    methods = {}
    values = {}
    for k in METHODS:
        key = str(n)+'-'+k
        chosen = arrays(out/(key+'-choice.npz'))
        rank,accept = refusal(chosen['observed'], prior[ix], n, chosen)
        rows = ranks[k].reshape(-1,4)
        before = rows[:,0] == labels
        after = rows[np.arange(len(rows)),rank] == labels
        found = (rows == labels[:,None]).sum(1)
        assert not found[no].any() and found.max() <= 1
        scores = arrays(out/(key+'-read.npz'))
        assert all(np.isfinite(x).all() and x.min() >= 0 for x in scores.values())
        opened = scores['priced'].copy()
        opened[~accept] = suffix[ix[~accept]]
        values[k] = found[yes], opened[yes], opened[no], scores['priced'][no]
        record = {}
        for mode,ids in (('present',yes), ('absent',no)):
            record[mode] = dict(found=found[ids].sum(),before=before[ids].sum(),
                                after=after[ids].sum(),opened=accept[ids].sum(),
                                correct=(accept[ids] & after[ids]).sum(),evidence=chosen['gain'][ids].mean(),
                                First=scores['first'][ids].mean(), Price=scores['priced'][ids].mean(),
                                Guard=opened[ids].mean())
        methods[k] = record
    grouped,ordered = values['Grouped'],values['Order']
    coverage = interval(grouped[0]-ordered[0])
    savings = interval((suffix-grouped[1]).mean(1))
    harm = interval((grouped[2]-suffix).mean(1))
    ok = coverage['estimate']>0 and savings['estimate']>=.005 and harm['estimate']<.005
    ci = coverage['ci95'][0]>0 and savings['ci95'][0]>0 and harm['ci95'][1]<.005
    state = 'negative' if not ok else ('success' if ci else 'inconclusive')
    effects = dict(coverage=coverage,saved=savings,harm=harm,
                   relative=interval((ordered[1]-grouped[1]).mean(1)),
                   absent_price=interval((grouped[3]-suffix).mean(1)))
    return dict(n=4096,suffix=suffix.mean(),located=refs['located'].mean(),
                internal=126 if n==384 else 254,leaves=48,methods=methods,
                effects=effects,decision=state)


def main(out,data,cache):
    orig, cfg = sources(data)
    header = load(out/'setup.json')
    assert header['f348'] == F348 and header['frozen'] == cfg['frozen']
    assert digest(SPEC) == header['spec_sha256']
    for name,h in header['code'].items():
        assert digest(HERE/(name+'.py')) == h
    plan = load(SPEC)
    gates = plan['input']+plan['control']+plan['measurement']
    for gate,item in zip(gates,header['observations'],strict=True):
        assert gate['group'] == item['group'] and gate['metric'] == item['metric'] == 'errors'
        assert item['value'] == gate['limit'] == 0 and gate['op'] == '=='
        assert item['count'] >= gate['min_count']
    assert header['pilot']['gain'] >= .02
    scores = load(out/'verified.json')
    assert scores == load(out/'scores.json') and scores['setup'] == digest(out/'setup.json')
    for name,h in scores['raw'].items():
        assert digest(out/(name+'.npz')) == h
    timing = load(out/'timings.json')
    assert all(np.isfinite(t) and t>0 for h in timing.values() for t in h.values())
    refs = arrays(out/'read-reference.npz')
    prior = arrays(out/'reference.npz')['prior']
    assert prior.shape == (4096,64)
    info = features(data,out,orig,refs)
    root = paths(data)[257]
    assert digest(cache/'manifest.json') == load(root/'setup.json')['manifest']
    assert digest(root/'pieces.json') == load(root/'setup.json')['artifacts']['pieces.json']
    vocab = [bytes.fromhex(z) for z in load(root/'pieces.json')]
    text = orig['windows'][orig['arrival'][128:].ravel()]
    rng = np.random.default_rng(3522)
    for n in (384,6144):
        rank = arrays(out/(str(n)+'-ranking.npz'))
        storage = arrays(out/(str(n)+'-trees.npz'))
        labels = assigned(n,rng,rank)
        finalists(rank,storage,info,text,vocab)
        print('Verified rankings and paths for', n, flush=True)
        result = recount(out,n,rank,labels,prior,refs)
        equal_summary(scores['banks'][str(n)],result)
        print('Matched decisions, costs and intervals',n,result['decision'],flush=True)
    assert scores['decision'] == scores['banks']['6144']['decision']
    print('F352 complete',scores['decision'])


if __name__ == '__main__':
    assert __debug__ and len(sys.argv) == 4
    main(*map(Path,sys.argv[1:]))
