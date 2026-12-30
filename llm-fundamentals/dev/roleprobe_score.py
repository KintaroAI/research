"""F297. Pair compatibility from contrast geometry, learned entirely from fit keys."""
from hashlib import sha256

import numpy as np
import handoff_search as old
import roleprobe_panel as cases

# Nine direct scores and nine quadratic scores include eight damaged fits each.
METHODS = dict(linear=0,factored=9,mention=18,oracle_polarity=19,raw=20)
PRIMARY = 'F284Synopsis'


def learn(x,flips):
    """Rows are grouped by pair, noun, slot, grammar, direction. No evaluation rows."""
    m = flips.shape[1]
    n,d = x.shape
    assert n in (m*32,m*64) and x.dtype==np.float64
    center = x.mean(axis=0)
    z = x-center
    scale = np.sqrt((z*z).sum()/n)
    assert scale>0 and np.isfinite(scale)
    z /= scale
    r = z.T@z/n+np.eye(d)*(.01/d)
    # Conditional differences divided by two, averaged over both other cells.
    means = z.reshape(m,8,-1,2,2,d).mean(axis=2)
    delta = (means[:,:,:,0]-means[:,:,:,1])*.5
    actor = delta.mean(axis=2)
    mention = (delta[:,:,0]-delta[:,:,1]).mean(axis=1)*.5
    polarity = (means[:,:,0]-means[:,:,1]).mean(axis=2)*.5
    signs = np.concatenate([np.ones((1,m,8)),flips],axis=0)
    direction = np.einsum('rtn,tnd->rtd',signs,actor)/8
    voice = np.einsum('rtn,tnd->rd',signs,polarity)/(m*8)
    rhs = np.vstack([direction.reshape(9*m,d),mention,voice]).T
    coef = np.linalg.solve(r,rhs)
    assert np.isfinite(coef).all()
    return center,scale,coef


def fingerprint(parameters):
    h = sha256()
    for x in parameters:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def project(parameters,x,ix):
    center,scale,coef = parameters
    m = (coef.shape[-1]-9)//10
    rows,repeat = np.unique(ix.ravel(),return_inverse=True)
    prediction = ((x[rows]-center)/scale)@coef
    pred = prediction[repeat].reshape(len(ix),4,-1)
    linear = pred[:,:,:9*m].reshape(len(ix),4,9,m).transpose(2,0,1,3)
    mention = pred[:,:,9*m:10*m]
    voice = pred[:,:,10*m:].transpose(2,0,1)
    return linear,mention,voice


def compatibility(q,p,control=False):
    d1,m1,u1 = q
    d2,m2,u2 = p
    m = m1.shape[-1]
    direct = (d1@d2.swapaxes(-1,-2))/m
    mention = (m1@m2.swapaxes(-1,-2))/m
    factored = mention[None,:,:,:]*u1[:,:,:,None]*u2[:,:,None,:]
    if control:
        sign = np.where(np.arange(m)%2,1.,-1.)
        np.testing.assert_allclose((d1*sign)@(d2*sign).swapaxes(-1,-2)/m,direct,atol=1e-12)
        np.testing.assert_allclose((m1*sign)@(m2*sign).swapaxes(-1,-2)/m,mention,atol=1e-12)
    return np.concatenate([direct,factored,mention[None]],axis=0),np.stack([u1[0],u2[0]])


def margins(sim,oq,op):
    """Orient scores only after all 4x4 choices are made."""
    rows = np.arange(len(oq))[:,None,None]
    canonical = sim[:,rows,oq.argsort(1)[:,:,None],op.argsort(1)[:,None,:]]
    cols = np.arange(4)
    right = canonical.diagonal(axis1=2,axis2=3)
    return np.stack([right-canonical[:,:,cols,cols^2],right-canonical[:,:,cols^2,cols]],axis=2)


def credit(x):
    assert np.isfinite(x).all()
    return np.where(np.abs(x)<=1e-9,1,np.where(x>0,2,0)).astype('u1')


def predict(fit,archive,features,test,mode,control=False):
    folds = range(8) if mode=='held' else (None,)
    out = np.full((3,20,1536,2,4),np.nan)
    polarity = np.full((3,2,1536,4),np.nan)
    weights = {}
    for held in folds:
        where = np.flatnonzero(archive['cells'][:,1]==held) if held is not None else np.arange(1536)
        pairs = cases.train_pairs(held)
        assert len(where)==(192 if held is not None else 1536)
        params,views = {},{}
        for j,s in enumerate(cases.SIZES):
            shifts = fit['shuffles'][:,j][:,pairs]
            rows = cases.fold_rows(s,held)
            theta = params[s] = learn(features[s][rows],shifts)
            weights[str(held)+'_'+s] = fingerprint(theta)
            views[s] = project(theta,test[s],archive[s+'i'][where])
            if control and held is not None:
                altered = features[s].copy()
                other = np.setdiff1d(np.arange(len(altered)),rows)
                altered[other] = np.nan
                assert fingerprint(learn(altered[rows],shifts))==fingerprint(theta)
        # Deliberately transfer the event-trained transform as is, including its mean.
        views['transfer'] = project(params['e'],test['p'],archive['pi'][where])
        oq,op = archive['oq'][where],archive['op'][where]
        for view,target in enumerate(('p','e','transfer')):
            sim,v = compatibility(views['q'],views[target],control)
            polarity[view][:,where] = v
            diff = margins(sim,oq,op)
            if control:
                a,b = [2,1,3,0],[1,0,2,3]
                np.testing.assert_array_equal(margins(sim[:,:,a,:][:,:,:,b],oq[:,a],op[:,b]),diff)
                np.testing.assert_array_equal(credit(margins(-sim[9:10],oq,op)),2-credit(diff[9:10]))
            out[view,:19][:,where] = diff
    voice = 1-2*archive['cells'][:,2:4]
    out[:,19] = out[:,18]*np.prod(voice,axis=1)[None,:,None,None]
    assert np.isfinite(out).all() and np.isfinite(polarity).all()
    return out,polarity,weights


def raw(archive,test,previous,reader):
    result = []
    for tag,fields in [('main','qp'),('event','qe')]:
        sim = old.matrix(archive,test,fields)
        diff = margins(sim[None],archive['oq'],archive['op'])[0]
        np.testing.assert_array_equal(credit(diff)*6,previous[tag][reader+'_roles'][...,0])
        result.append(diff)
    return np.stack([*result,result[0]])


def details(x):
    by_case = x.mean((1,2))
    strata = old.strata(by_case)
    return dict(**old.interval(by_case),**strata,
                forward=float(x[:,0].mean()),backward=float(x[:,1].mean()),
                ties=int((x==.5).sum()),withheld=float(np.mean(strata['position'][1::2])))


def criteria(stats):
    checks = dict(credit=stats['estimate']>=.60,lower=stats['ci95'][0]>.5,
        advantage=stats['over_raw']['ci95'][0]>0,directions=min(stats['forward'],stats['backward'])>.5,
        order=min(stats['same'],stats['opposite'])>.5,withheld=stats['withheld']>.5,
        damaged=stats['estimate']-stats['shuffle']['max']>=.05-1e-12)
    return dict(checks=checks,decision='success' if all(checks.values()) else 'negative')


def summarize(archive,records):
    scores = {}
    target = (1-2*archive['cells'][:,2:4]).T[:,:,None]
    for i,mode in enumerate(cases.MODES):
        views = scores[mode] = {}
        for j,view in enumerate(cases.VIEWS):
            row = views[view] = {}
            x = records['credit'][i,j].astype(float)*.5
            predicted = records['polarity'][i,j]
            hit = credit(target*predicted)*.5
            row['polarity'] = dict(query=float(hit[0].mean()),candidate=float(hit[1].mean()))
            for name,k in METHODS.items():
                item = row[name] = details(x[k])
                if name in ('linear','factored'):
                    shuffled = x[k+1:k+9].mean(axis=(1,2,3))
                    item['shuffle'] = dict(values=shuffled.tolist(),mean=float(shuffled.mean()),max=float(shuffled.max()))
                    item['over_raw'] = old.interval((x[k]-x[20]).mean((1,2)))
                    item.update(criteria(item))
    return scores


def evaluate(fit,archive,features,test,previous,reader):
    reference = raw(archive,test,previous,reader)
    hashes,diffs,voice = {},[],[]
    for mode in cases.MODES:
        gap,v,weights = predict(fit,archive,features,test,mode)
        diffs.append(np.concatenate([gap,reference[:,None]],axis=1))
        voice.append(v)
        hashes[mode] = weights
    delta = np.stack(diffs)
    data = dict(margins=delta,credit=credit(delta),polarity=np.stack(voice))
    stats = summarize(archive,data)
    primary_rows = data['credit'][0,0,[0,9]].mean(axis=(2,3))*.5
    return data,stats,hashes,primary_rows


def effects(rows):
    paired = {}
    for j,name in enumerate(('linear','factored')):
        paired[name] = {other:old.interval(rows[PRIMARY][j]-candidate[j])
                        for other,candidate in rows.items() if other!=PRIMARY}
    return paired


def controls(fit,archive):
    for kind in ('mention','explicit','bag'):
        train,test = cases.artificial(fit,archive,kind)
        diff,polarity,_ = predict(fit,archive,train,test,'held',control=kind=='mention')
        assert np.all(credit(diff[:,0])==(2 if kind=='explicit' else 1))
        assert np.all(credit(diff[:,9])==(1 if kind=='bag' else 2))
        if kind!='bag':
            assert np.all(credit(diff[:,19])==2)
            labels = 1-2*archive['cells'][:,2:4].T
            assert np.all(polarity*labels[None,:,:,None]>0)
            expected = np.where(labels[0]==labels[1],2,0)
            assert np.all(credit(diff[:,18])==expected[None,:,None,None])
            assert np.all(credit(diff[:,1:9])==1) and np.all(credit(diff[:,10:18])==1)
    case = dict(estimate=.6,ci95=[.51,.7],over_raw=dict(ci95=[.01,.2]),forward=.6,backward=.6,
                same=.6,opposite=.6,withheld=.6,shuffle=dict(max=.55))
    assert criteria(case)['decision']=='success'
    for key,v in [('estimate',.59),('ci95',[.5,.7]),('over_raw',dict(ci95=[0,.1])),
                  ('backward',.5),('opposite',.5),('withheld',.5),('shuffle',dict(max=.56))]:
        assert criteria(dict(case,**{key:v}))['decision']=='negative'
