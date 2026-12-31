"""F576. Independent CPU recovery of labels, regression, schedules and comparisons."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit524 import archive,close,replay
from audit546 import prior
from audit573 import sources,work,decision
from recsa_utility_data import archive as original
from recsa_secondvalue_data import bind,separation
from subword_common import digest,load

eq = np.testing.assert_array_equal
RULES = ('Visible','Rank','Address','Score','Weak','Half')


def reconstruct(paths,z):
    packet = original(paths[478],'sources')
    all_scores,cos,hits = [],[],[]
    for b in (0,1):
        m = original(paths[557],'478'+str(b),'Recomputed','Recomputed-Shared','scores','ids')
        close(z['Both_cost'][3072*b:3072*(b+1)],m['Recomputed-Shared'])
        all_scores.append(m['scores'])
        order = np.argsort(-m['scores'],kind='stable')[:,:2]
        top = np.take_along_axis(m['ids'],order,axis=1)
        eq(top,m['Recomputed'])
        keys = original(paths[478],f'b{b}-keys','key','v')
        k,q = keys['key'][top].astype('f8'),keys['v'][:,None].astype('f8')
        cos.append((k*q).sum(2)/np.sqrt((k*k).sum(2)*(q*q).sum(2)))
        hits.append(packet['bank'][b][top[:,1]]==packet['ask'][b])
    eq(z['hit'],np.concatenate(hits))
    return np.vstack(all_scores),np.vstack(cos)


def verify_prices(paths,f,raw,cos):
    net = {k:v.numpy() for k,v in torch.load(paths[524]/'Utility.pt',weights_only=True,
                                            map_location='cpu').items()}
    with np.load(paths[524]/'training.npz') as norm:
        params = net,norm['mean'],norm['scale']
    all_data = dict(f,w=raw['Both_w'])
    both = prior(all_data,dict(cosine=cos),'Shared',params)
    one = dict(f,w=raw['First_w'],observed=f['observed'][:,[0,0]])
    first = prior(one,dict(cosine=cos[:,[0,0]]),'Cosine',params)
    for w,k in ((first,'First'),(both,'Both')):
        close(replay(w,f['read']),raw[k+'_cost'])
    return first,both


def features(z,scores,cos,w):
    sort = -np.sort(-scores,axis=1)
    weight = np.exp(sort-sort[:,0,None])
    norm = weight.sum(1)
    a,b = sort[:,:2].T
    cost = z['observed'][:,0]
    d = z['reference']-cost[:,-64:]
    return np.array([a,b,a-b,1/norm,weight[:,1]/norm,*cos.T,cost.mean(1),cost.max(1),
                     d.mean(1),d.max(1),d.min(1),d[:,:32].mean(1),d[:,32:].mean(1),w[:,1]]).T


def refit(train,test,label,raw,k):
    def standard(a,b,tag):
        # Two-pass variance and independent design on the fixed fitting panel.
        mean = a.sum(0)/len(a)
        sd = np.sqrt(((a-mean)**2).sum(0)/len(a))
        close(raw[k+'_'+tag+'_mean'],mean)
        close(raw[k+'_'+tag+'_sd'],sd)
        ok = sd>1.e-12
        return tuple((x-mean)*ok/np.where(ok,sd,1.) for x in (a,b))
    def expand(x):
        v = np.clip(x,-5.,5.)
        cols = list(v.T)
        for i,a in enumerate(v.T):
            cols.extend(a*b for b in v.T[i:])
        return np.array(cols).T
    a,b = standard(train,test,'raw')
    x,t = standard(expand(a),expand(b),'expanded')
    design = np.column_stack((np.ones(len(x)),x))
    ridge = np.eye(design.shape[1])[1:]*np.sqrt(.1*len(x))
    solution = np.linalg.lstsq(np.vstack((design,ridge)),np.r_[label,np.zeros(len(ridge))],rcond=None)[0]
    close(solution,np.r_[raw[k+'_intercept'],raw[k+'_coeff']])
    return np.column_stack((np.ones(len(t)),t))@solution


def policies(z,e):
    x = z['features']
    g = (z['First_cost']-z['Both_cost']).sum(1)/32
    close(g,z['target'])
    v = e['features']
    score = dict(Visible=refit(x,v,g,z,'Visible'),Rank=refit(x[:,:7],v[:,:7],g,z,'Rank'),
                 Address=refit(x,v,z['hit'],z,'Address'),Score=v[:,1],Weak=-v[:,9],Half=-v[:,2])
    use = dict(First=np.zeros(6144,bool),Both=np.ones(6144,bool),Random=np.zeros(6144,bool))
    rng = np.random.default_rng(5731)
    for i in range(0,6144,64):
        use['Random'][i+rng.permutation(64)[:32]] = True
    for k,p in score.items():
        close(p,e[k+'_score'])
        use[k] = np.zeros(6144,bool)
        for start in range(0,6144,64):
            selected = sorted(range(start,start+64),key=lambda j:-p[j])[:32]
            use[k][selected] = True
    return use


def inspect(r,raw,masks,orig,first,both,f):
    recent = f['read'][:,0]
    close(r['baseline'],recent.mean())
    ix = orig['pairs']
    gains = {k:(recent-raw[k+'_cost'])[ix].mean(2) for k in masks}
    ref = gains['Both']
    rnd = np.random.default_rng(5491)
    idx = np.hstack([rnd.integers(0,12,(5000,12))+start for start in [0,12]])
    weights = np.stack([np.bincount(x,minlength=24) for x in idx])/24

    def ci(x):
        means = np.array([z.mean() for z in np.split(x,24)])
        return [x.mean(),*np.quantile(weights@means,[.025,.975])]

    for k,mask in masks.items():
        eq(raw[k+'_take'],mask)
        if k in ('Half','Random','First','Both'):
            eq(mask,orig[('RandomHalf' if k=='Random' else k)+'_take'])
        w = np.where(mask[:,None],both,first)
        close(w,raw[k+'_w'])
        cost = raw[k+'_cost']
        close(cost,replay(w,f['read']))
        close(cost,np.where(mask[:,None],orig['Both_cost'],orig['First_cost']))
        assert r['deviation'][k]<=2.e-11
        row = r['rows'][k]
        cheap = work(mask,row,raw[k+'_counts'])
        d = gains[k]
        close(row['balanced'],d.mean())
        close(row['retained'],d.mean()/ref.mean())
        eq(row['calls'],mask[ix].sum(1))
        for i,key in enumerate(('present','missing')):
            t = row[key]
            harm = np.maximum(-d[i]*32,0.)
            assert t['harmed']==np.count_nonzero(harm)
            close([t['saved'],t['first'],t['lost'],t['worst']],
                  [d[i].mean(),(recent-cost)[ix[i],0].mean(),harm.sum(),harm.max()])
        skipped = orig['hit'][:,1]&~mask
        hit = row['hits']
        eq([hit[t] for t in ('first','second','skipped')],[1133,186-skipped.sum(),skipped.sum()])
        loss = (cost-orig['Both_cost'])[skipped]
        close(loss.sum(),hit['sum_bits'])
        if len(loss):
            close(loss.mean(),hit['mean_extra'])
        changes = dict(above90=(d-.9*ref).mean(0),harm=(d[1]<0)*1.-(ref[1]<0),
                       extra=ref[1]-d[1],saved=d.mean(0),vs_both=(d-ref).mean(0),
                       vs_first=(d-gains['First']).mean(0))
        if k in RULES:
            expected = (gains['First']+ref).mean(0)/2
            changes.update(random=expected,advantage=d.mean(0)-expected,sampled=(d-gains['Random']).mean(0))
        effects = {t:ci(x) for t,x in changes.items()}
        for key,x in effects.items():
            close(x,row['effects'][key])
        if k in RULES:
            low = effects['advantage']
            assert row['selection']==decision(low[0]>0,low[1]>0)
            ok = cheap and low[0]>0 and d.mean()>=.95*ref.mean()
            ok &= effects['harm'][0]<=.02 and effects['extra'][0]<=.001
            safe = low[1]>0 and effects['extra'][2]<.002 and effects['above90'][1]>0
            assert r['status'][k]==decision(ok,safe)
            if k!='Visible':
                close(r['versus'][k],ci((gains['Visible']-d).mean(0)))
    added = r['versus']['Rank']
    assert r['added']==decision(added[0]>0,added[1]>0) and r['decision']==r['status']['Visible']


def main(out,root):
    spec,paths = bind(root)
    cfg,r = load(out/'setup.json'),load(out/'verified.json')
    assert r==load(out/'scores.json') and digest(out/'setup.json')==r['setup']
    assert all(cfg[k]==v for k,v in spec.items()) and all(x['value']==0 for x in cfg['observations'])
    assert cfg['separate']==separation(paths)
    z,e = archive(out,r,'training'),archive(out,r,'evaluation')
    scores,cos = reconstruct(paths,z)
    first,_ = verify_prices(paths,z,z,cos)
    close(features(z,scores,cos,first),z['features'])
    info = r['training']
    assert info['second']==z['hit'].sum() and info['n']==6144
    close(info['mean_gain'],z['target'].mean())
    for k in ('Rank','Visible','Address'):
        d = 7 if k=='Rank' else 15
        assert info['design'][k]==dict(inputs=d,cross=d*(d+1)//2,coefficients=d*(d+3)//2+1,
                                        active=int((z[k+'_expanded_sd']>1.e-12).sum()))
    for k,row in [('First',[0,0,64*382,64*224]),('Both',[64,64,64*637,64*352])]:
        eq(z[k+'_counts'],np.tile(row,(96,1)))
    orig = original(paths[573],'trace')
    sources(paths,orig)
    f = original(paths[555],'Mix')
    recent = original(paths[549],'Even-Shared','read','reference')
    f.update(reference=recent['reference'],read=np.column_stack((recent['read'][:,:1],f['read'])))
    first,both = verify_prices(paths,f,e,orig['cosine'])
    scores = np.vstack([original(paths[565],str(b),'Mix_scores')['Mix_scores'] for b in (0,1)])
    close(features(f,scores,orig['cosine'],first),e['features'])
    inspect(r,e,policies(z,e),orig,first,both,f)
    print('Confirmed disjoint training, first-only evidence, independent ridge fits, forecasts, work and decisions.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
