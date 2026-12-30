"""F297 independent CPU recount using signed row averages and dual predictions."""
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from tokenizers import Tokenizer

from audit257 import digest,load
import audit285 as prior

SPEC = Path(__file__).resolve().parent.parent/'tasks/00285-subword-roleprobe.json'
ACTORS = prior.ACTORS
NOUNS = 'book ball pen stick shoe cake sock key'.split()
PAIRS = [p for p in combinations(range(16),2) if p[0]//2!=p[1]//2]
READERS = prior.METHODS
MODES = ('held','inventory')
VIEWS = ('main','event','transfer')
NAMES = dict(linear=0,factored=9,mention=18,oracle_polarity=19,raw=20)


def inputs(out,f257,f258,f263,f283,f284,f285):
    rec,meta = load(out/'verified.json'),load(out/'setup.json')
    assert rec==load(out/'scores.json') and rec['setup']==digest(out/'setup.json')
    assert meta['spec_sha256']==digest(SPEC) and '4090' in meta['device']
    spec = load(SPEC)
    assert spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    for k,h in meta['code'].items():
        assert h==digest(SPEC.parent.parent/'dev'/(k+'.py'))
    for g,o in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert g['metric']==o['metric'] and g['group']==o['group']
        assert g['min_count']<=o['count'] and g['limit']==o['value']==0
    old = load(f285/'verified.json')
    assert old==load(f285/'scores.json') and old['setup']==digest(f285/'setup.json')
    for n,p in zip((257,258,263,283,284,285),(f257,f258,f263,f283,f284,f285),strict=True):
        assert meta[f'f{n}']==digest(p/'verified.json')
        if n!=285:
            assert meta[f'f{n}']==load(f285/'setup.json')[f'f{n}']
    for k,v in load(f257/'setup.json')['artifacts'].items():
        assert digest(f257/k)==v
    assert digest(f258/'terminal.pt')==load(f258/'verified.json')['training']['weights']
    assert digest(f263/'Mean.pt')==load(f263/'verified.json')['updates']['Mean']['weights']
    assert digest(f283/'maps-8192.pt')==load(f283/'verified.json')['training']['weights']['8192']
    for arm in prior.FITS:
        assert digest(f284/(arm+'.pt'))==load(f284/'verified.json')['training'][arm]['weights']
    for path,report in ((out,rec),(f285,old)):
        for k,h in report['raw'].items():
            assert digest(path/(k+'.npz'))==h
    return rec,old


def check_fit(fit,archive,f257):
    tok = Tokenizer.from_file(str(f257/'tokenizer.json'))
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    prior.questions(archive,pieces)
    assert not set(NOUNS).intersection(prior.PAIRS)
    assert fit['pairs'].tolist()==list(map(list,PAIRS))
    seen = {bytes(r) for s in 'qrpe' for r in archive[s]}
    rng = np.random.default_rng(2971)
    for flip in fit['shuffles'].reshape(-1,8):
        chosen = set(rng.permutation(8)[:4])
        assert flip.tolist()==[-1 if j in chosen else 1 for j in range(8)]
    assert fit['shuffles'].shape==(8,3,112,8)
    background = ['The sun was shining in the sky and the wind was blowing through the leaves.',
                  'Some children were running on the grass and others were playing by the big tree.',
                  'There were a few clouds high in the sky and the grass was very green.']
    for s in 'qpe':
        width = 64 if s=='p' else 16
        offsets = 1 if s=='q' else 2
        x = fit[s]
        assert x.shape==(3584*offsets,width) and x.dtype==np.uint16
        strings = []
        for i,(j,n,k,v,d) in enumerate(np.ndindex(112,8,offsets,2,2)):
            assert tuple(fit[s+'meta'][i])==(j,n,2*k,v,d)
            pair = PAIRS[j]
            a,b = ACTORS[pair[v^d]],ACTORS[pair[1^v^d]]
            verb = (('gave','got') if s=='q' else ('handed','received'))[v]
            prep = ('to','from')[v]
            clauses = f'{a} {verb} a '+('small' if s=='q' else 'little')+f' {NOUNS[n]} {prep} {b}'
            if s=='q':
                sentence = f'Today {clauses} while they were playing at the park.'
            else:
                sentence = f'At the park, {clauses} during their game today.'
                if s=='p':
                    story = list(background)
                    story.insert(2*k,sentence)
                    sentence = ' '.join(story)
                elif k:
                    sentence = ' '+sentence
            assert fit[s+'text'][i]==sentence.encode()
            assert b''.join(pieces[t] for t in x[i])==sentence.encode()
            strings.append(sentence)
            assert bytes(x[i]) not in seen
            seen.add(bytes(x[i]))
        np.testing.assert_array_equal(x,[r.ids for r in tok.encode_batch_fast(strings)])
        np.testing.assert_array_equal(np.sort(x[::2]),np.sort(x[1::2]))
    assert len(seen)==24064


def fitted_projection(features,labels,shuffles,hold,uses,control=False):
    """Apply each inverse covariance to test vectors first, then average by signed fit groups."""
    keep = np.ones(len(features),bool)
    if hold is not None:
        include = np.array([hold not in (a//2,b//2) for a,b in PAIRS])
        keep = include[labels[:,0]]
    x = features[keep]
    pair,noun,slot,g,r = labels[keep].T
    groups = np.unique(pair)
    assert len(groups)==(84 if hold is not None else 112)
    n,d = x.shape
    mu = x.sum(axis=0)/n
    x = x-mu
    scale = np.sqrt(np.mean(np.einsum('ij,ij->i',x,x)))
    x /= scale
    covariance = (x.T@x)/n
    covariance.flat[::d+1] += .01/d
    # Each row's label comes from the actual event. Pair signs cancel when multiplied.
    idx = np.searchsorted(groups,pair)
    counts = np.bincount(idx)
    assert counts.min()==counts.max()
    boundaries = np.flatnonzero(np.r_[True,(idx[:-1]!=idx[1:])|(noun[:-1]!=noun[1:])])
    assert len(boundaries)==len(groups)*8
    def grouped(sign):
        sums = np.add.reduceat(x*sign[:,None],boundaries,axis=0)
        return sums.reshape(len(groups),8,d)/counts[0]
    direction,voice = 1.-2*r,1.-2*g
    actor = grouped(direction)
    syntax = grouped(voice)
    mention = grouped(direction*voice).sum(1)
    damaged = np.concatenate((np.ones((1,len(groups),8)),shuffles[:,groups]))
    direct = (actor[None,:,:,:]*damaged[:,:,:,None]).sum(axis=2)
    v = (syntax[None,:,:,:]*damaged[:,:,:,None]).sum(axis=2).mean(1)
    m = len(groups)
    projections = []
    for target,where in uses:
        unique = np.unique(where)
        centered = (target[unique]-mu)/scale
        dual = np.linalg.solve(covariance,centered.T)
        assert np.isfinite(dual).all()
        if control:
            np.testing.assert_allclose(covariance@dual,centered.T,rtol=1e-10,atol=1e-10)
        gather = np.searchsorted(unique,where)
        a = (direct.reshape(9*m,-1)@dual).reshape(9,m,-1).transpose(0,2,1)
        b = (mention@dual).T
        c = v@dual
        projections.append((a[:,gather],b[gather],c[:,gather]))
    return projections


def gap(scores,qa,pa):
    """Compute both physical-direction margins before sorting by assigned labels."""
    result = []
    k = np.arange(len(qa))[:,None]
    for x,q,p in [(scores,qa,pa),(scores.swapaxes(-1,-2),pa,qa)]:
        equal = q[:,:,None]==p[:,None,:]
        reverse = q[:,:,None]==(p[:,None,:]^2)
        difference = x[:,k,np.arange(4),equal.argmax(2)]-x[:,k,np.arange(4),reverse.argmax(2)]
        result.append(difference[:,k,q.argsort(1)])
    return np.stack(result,axis=2)


def compatibility(q,p,grammar):
    x,m,v = q
    y,n,w = p
    a = np.einsum('rgik,rgjk->rgij',x,y)/x.shape[-1]
    b = np.einsum('gik,gjk->gij',m,n)/m.shape[-1]
    c = np.einsum('rgi,rgj,gij->rgij',v,w,b)
    oracle = np.where(grammar[:,0]==grammar[:,1],1.,-1.)
    return np.concatenate([a,c,b[None],(b*oracle[:,None,None])[None]]),np.stack([v[0],w[0]])


def votes(margin):
    return (margin>1e-9).astype('u1')+(margin>=-1e-9).astype('u1')


def replay(fit,archive,x,test,result):
    assert result['margins'].shape==(2,3,21,1536,2,4)
    assert result['polarity'].shape==(2,3,2,1536,4)
    assert result['credit'].dtype==np.uint8
    np.testing.assert_array_equal(votes(result['margins']),result['credit'])
    for mode,folds in enumerate((range(8),[None])):
        for fold in folds:
            ids = np.arange(1536) if fold is None else np.flatnonzero(archive['cells'][:,1]==fold)
            projections = {}
            for j,s in enumerate('qpe'):
                uses = [(test[s],archive[s+'i'][ids])]
                if s=='e':
                    uses.append((test['p'],archive['pi'][ids]))
                values = fitted_projection(x[s],fit[s+'meta'],fit['shuffles'][:,j],fold,uses,control=True)
                projections[s] = values[0]
                if s=='e':
                    projections['transfer'] = values[1]
            for j,k in enumerate(['p','e','transfer']):
                score,polarity = compatibility(projections['q'],projections[k],archive['cells'][ids,2:4])
                wanted = gap(score,archive['oq'][ids],archive['op'][ids])
                saved = result['margins'][mode,j,:20][:,ids]
                np.testing.assert_allclose(wanted,saved,atol=1e-8,rtol=1e-8)
                np.testing.assert_array_equal(votes(wanted),votes(saved))
                np.testing.assert_allclose(result['polarity'][mode,j][:,ids],polarity,atol=1e-8,rtol=1e-8)


def decision(stats):
    checks = dict(credit=stats['estimate']>=.6,lower=stats['ci95'][0]>.5,
        advantage=stats['over_raw']['ci95'][0]>0,directions=stats['forward']>.5 and stats['backward']>.5,
        order=stats['same']>.5 and stats['opposite']>.5,withheld=stats['withheld']>.5,
        damaged=stats['estimate']>=stats['shuffle']['max']+.05-1e-12)
    return dict(checks=checks,decision='negative' if False in checks.values() else 'success')


def draws():
    rng = np.random.default_rng(2851)
    x,y = [np.stack([np.bincount(row,minlength=n) for row in rng.choice(n,size=(5000,n))])
           for n in (12,8)]
    return (x[:,:,None]*y[:,None,:]).reshape(5000,96).astype(float)


def summarize(archive,report,data,weights):
    for i,mode in enumerate(MODES):
        for j,view in enumerate(VIEWS):
            summaries = report[mode][view]
            for side,name in enumerate(('query','candidate')):
                true = (1-2*archive['cells'][:,side+2])[:,None]
                p = data['polarity'][i,j,side]
                prior.close(summaries['polarity'][name],votes(p*true).mean()/2)
            for tag,k in NAMES.items():
                summary = summaries[tag]
                score = data['credit'][i,j,k]/2
                rows = score.mean((1,2))
                prior.grouped(rows,summary)
                prior.confidence(weights,rows,summary)
                prior.close([summary['forward'],summary['backward']],score.mean((0,2)))
                prior.close(summary['withheld'],rows[archive['cells'][:,4]%2==1].mean())
                assert summary['ties']==np.count_nonzero(score==.5)
                if tag in ('linear','factored'):
                    prior.confidence(weights,rows-data['credit'][i,j,20].mean((1,2))/2,summary['over_raw'])
                    shuffles = data['credit'][i,j,k+1:k+9].mean((1,2,3))/2
                    prior.close(summary['shuffle']['values'],shuffles)
                    prior.close([summary['shuffle']['mean'],summary['shuffle']['max']],[shuffles.mean(),shuffles.max()])
                    for key,value in decision(summary).items():
                        assert value==summary[key]
    return data['credit'][0,0,[0,9]].mean((2,3))/2


def main(out,f257,f258,f263,f283,f284,f285):
    result,source = inputs(out,f257,f258,f263,f283,f284,f285)
    with np.load(out/'fit.npz') as f:
        fit = dict(f)
    with np.load(f285/'panel.npz') as f:
        archive = dict(f)
    check_fit(fit,archive,f257)
    weights = draws()
    effects = {}
    for name in READERS:
        with np.load(out/('keys-'+name+'.npz')) as f:
            x = {}
            for key,v in f.items():
                if name=='F258':
                    assert v.dtype==np.float32 and v.shape==(len(fit[key]),256)
                    x[key] = v.astype(float)
                else:
                    assert v.dtype==np.uint8 and v.shape==(len(fit[key]),1024)
                    x[key] = v.view('<f2').astype(float)
                    prior_norm = np.linalg.norm(x[key].reshape(-1,256),axis=1)
                    assert np.max(np.abs(prior_norm-1))<.001
                assert np.isfinite(x[key]).all()
        for mode,n in [('held',24),('inventory',3)]:
            hashes = result['weights'][name][mode]
            assert len(hashes)==n and all(len(bytes.fromhex(h))==32 for h in hashes.values())
        test = prior.unpack(f285/('keys-'+name+'.npz'),name,source)
        with np.load(out/('scores-'+name+'.npz')) as f:
            data = dict(f)
        for j,s in enumerate(['qp','qe','qp']):
            raw = prior.score(archive,test,s,True)
            score = prior.recount(archive,s,raw,{},'roles')
            for i in range(2):
                prior.close(data['margins'][i,j,20],score[2])
                np.testing.assert_array_equal(data['credit'][i,j,20],2*score[0])
        replay(fit,archive,x,test,data)
        effects[name] = summarize(archive,result['readers'][name],data,weights)
        print('CPU replay verified',name,flush=True)
    for key,j in [('linear',0),('factored',1)]:
        for other,entry in result['effects'][key].items():
            prior.confidence(weights,effects['F284Synopsis'][j]-effects[other][j],entry)
    assert result['matched_advantage']==(result['effects']['factored']['F284Shift']['ci95'][0]>0)
    assert result['decision']==result['readers']['F284Synopsis']['held']['main']['factored']['decision']
    print('Independent F297 replay complete',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    main(*map(Path,sys.argv[1:]))
