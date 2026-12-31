"""F549. Audit ordered evidence, copy heads, forecast priors and paired stream results."""
from pathlib import Path
import sys

import numpy as np
import torch

import audit544
import audit546
from audit257 import digest,load
from audit524 import archive,close,replay
import recsa_repeatread_data as data

eq = np.testing.assert_array_equal


def inputs(paths,selector):
    p = paths[542]
    cfg = load(p/'setup.json')
    assert cfg['sources'] == digest(p/'sources.npz') and cfg['origins'] == digest(p/'rows.json')
    rows = load(p/'rows.json')['active']
    order = np.lexsort(([x['index'] for x in rows],[x['shard'] for x in rows]))
    src = data.arrays(p/'sources.npz')
    words = np.r_[src['active'][:,:128],src['fill']]
    packets = []
    for b,bank in enumerate(src['bank']):
        ref = load(p/'verified.json')
        route = archive(p,ref,f'b{b}-routes')
        label = f'b{b}-'+selector
        published = archive(p,ref,label+'-read')
        ids = route[selector]
        eq(ids,archive(p,ref,label)['ids'])
        changed = ids[(np.arange(3072)+1536)%3072]
        k,v = route['key'].astype(float),route['v'].astype(float)
        k /= np.linalg.norm(k,axis=1)[:,None]
        v /= np.linalg.norm(v,axis=1)[:,None]
        normal = (k[ids]*v[:,None]).sum(2)
        close(normal,archive(p,ref,label)['cosine'])
        packets.append(dict(query=src['active'][order,224:320],target=src['active'][order,320:],
                records=words[bank[ids]],cosine=normal,wrong=words[bank[changed]],
                rotated=(k[changed]*v[:,None]).sum(2),present=np.isin(order,bank),
                hit=(bank[ids]==order[:,None]).any(1),observed=published['observed'],
                reference=published['reference'],recent=published['read'][:,0],two=published['cost']))
    eq(packets[0]['present'],~packets[1]['present'])
    return {k:np.r_[packets[0][k],packets[1][k]] for k in packets[0]}


def params(paths):
    def weights(file):
        return {k:v.numpy().astype(float) for k,v in torch.load(file,map_location='cpu',
                                                        weights_only=True).items()}
    table = weights(paths[258]/'terminal.pt')['table.weight'][:10000]
    normalized = np.vstack((table/np.linalg.norm(table,axis=1)[:,None],np.zeros(256)))
    net = weights(paths[524]/'Utility.pt')
    with np.load(paths[524]/'training.npz') as t:
        prior = (net,t['mean'],t['scale'])
    models = {}
    for k in ('Pointer','Count'):
        info = load(paths[544]/'verified.json')['training'][k]
        file = paths[544]/(k+'-'+str(info['best'])+'.pt')
        assert digest(file) == info['weights'][str(info['best'])]
        models[k] = weights(file)
    return prior,normalized,models


def copy_head(a,values,cache,emb,models):
    for label in ('Count','Pointer','Wrong'):
        state = models['Pointer' if label=='Wrong' else label]
        z = values[label]
        recent = np.exp2(-a['recent'])
        close(z['cost'],-np.log2((1-z['gate'])*recent+z['gate']*z['copy']))
        x = a['wrong' if label=='Wrong' else 'records']
        sim = a['rotated' if label=='Wrong' else 'cosine']
        for start in range(0,len(recent),64):
            s = slice(start,start+64)
            t = slice(start%3072,start%3072+64)
            y = a['target'][s]
            last = np.c_[a['query'][s,-1],y[:,:-1]]
            gate,mass = audit544.head(state,emb,cache['hidden'][t],cache['entropy'][t],last,x[s],sim[s])
            close(mass.sum(-1),1.)
            match = y[:,:,None]==x[s].reshape(64,1,256)
            eq(match.any(2),z['copy'][s]>0)
            copy = np.sum(mass*match,axis=2)
            np.testing.assert_allclose(gate,z['gate'][s],rtol=2.e-5,atol=5.e-6)
            cost = -np.log2((1-gate)*recent[s]+gate*copy)
            np.testing.assert_allclose(cost,z['cost'][s],rtol=0,atol=6.e-5)


def mixture(a,values,prior,stats):
    eq(values['Recent']['cost'],a['recent'])
    eq(values['Two']['cost'],a['two'])
    global_w = {}
    for label in ('Three','Two','Quick','Shared','Tail','Cosine'):
        z = values[label]
        eq(z['read'][:,0],a['recent'])
        if label in ('Three','Two'):
            eq(z['reference'],a['reference'])
            eq(z['observed'],a['observed'])
        if label in ('Quick','Shared'):
            eq(z['read'],values['Three']['read'])
        w = global_w[label] = audit546.prior(z,a,label,prior)
        close(z['cost'],replay(w,z['read']))
        if label in ('Two','Cosine'):
            which = w[:,1:].argmax(1)+1
            eq(z['read'][:,1],values['Three']['read'][np.arange(len(w)),which])
            eq(z['read'][:,1],z['read'][:,2])
        if label in stats['drift']:
            d = stats['drift'][label]
            distance = abs(z['observed']-a['observed'])
            weight = abs(w[:,0]-global_w['Three'][:,0])
            close([d[k] for k in ('price','largest','weight','max_weight')],
                  [distance.mean(),distance.max(),weight.mean(),weight.max()])
            assert d['changed'] == np.sum(w[:,1:].argmax(1) != global_w['Three'][:,1:].argmax(1))
    close(values['controls']['Exchange'],replay(global_w['Shared'][:,[0,2,1]],values['Three']['read']))
    close(values['controls']['TailPrior'],replay(global_w['Tail'],values['Three']['read']))


def stream_intervals():
    rng = np.random.default_rng(5491)
    count = np.zeros((5000,24))
    for offset in (0,12):
        ids = rng.integers(0,12,size=(5000,12))
        for k in range(12):
            count[:,k+offset] = (ids==k).sum(1)
    def bounds(scores):
        draw = count @ scores.reshape(-1,128).sum(1)/3072
        return [scores.mean(),*np.quantile(draw,[.025,.975])]
    return bounds


def accounting(a,values,result,bounds):
    cost = {k:v['cost'] for k,v in values.items() if k!='controls'}
    cost.update(values['controls'])
    assert result['hits'] == a['hit'].sum()
    close(result['baseline'],a['recent'].mean())
    repeated = values['Pointer']['copy']>0
    ii = np.arange(3072)
    ix = [ii+3072*(a['present'][:3072]!=status) for status in (True,False)]
    gains = {}
    for k,z in cost.items():
        t = result['arms'][k]
        d = a['recent']-z
        close(d.mean(),t['balanced'])
        rows = []
        for j,key in enumerate(('present','missing')):
            chosen = ix[j]
            x = d[chosen]
            row = t[key]
            mask = repeated[chosen]
            loss = -np.minimum(x.sum(1),0)
            assert row['harmed']==(loss>0).sum() and row['repeated']==mask.sum()
            close([row[k] for k in ('lost','worst','saved','first','copyable','other')],
                  [loss.sum(),loss.max(),x.mean(),x[:,0].mean(),x[mask].mean(),x[~mask].mean()])
            rows.append(x.sum(1)/32)
        gains[k] = np.array(rows)
    s,b,p = gains['Shared'],gains['Three'],gains['Pointer']
    tests = dict(saved=s.mean(0),missing=s[1],balanced90=s.mean(0)-.9*b.mean(0),
                present90=s[0]-.9*b[0],extra=b[1]-s[1],harm=1.*(s[1]<0)-(b[1]<0),
                present_pointer=p[0],missing_pointer=p[1],balanced_pointer=p.mean(0))
    for field,name in [('three','Three'),('exchange','Exchange'),('quick','Quick'),
                       ('tail','TailPrior'),('pointer','Pointer')]:
        tests[field] = s.mean(0)-gains[name].mean(0)
    for k in ('Count','Wrong'):
        tests[k.lower()] = p.mean(0)-gains[k].mean(0)
    assert set(tests)==set(result['effects'])
    for k,y in tests.items():
        close(result['effects'][k],bounds(y))
    return gains


def verdict(r):
    y,x,p = [r['arms'][k] for k in ('Three','Shared','Pointer')]
    e = r['effects']
    ok = y['present']['saved']>0 and y['balanced']>0
    ok &= x['present']['saved']>=.95*y['present']['saved'] and x['balanced']>=.95*y['balanced']
    ok &= e['exchange'][0]>0
    proof = all(e[k][1]>0 for k in ('exchange','balanced90','present90'))
    safe = y['missing']['saved']-x['missing']['saved'] <= .001
    safe &= x['missing']['harmed']-y['missing']['harmed']<=.02*3072
    clear = e['extra'][2]<.002
    kept = y['balanced']>0 and p['balanced']>=.6*y['balanced']
    kept &= p['present']['saved']>=.010 and p['missing']['saved']>=-.003
    kept &= all(e[k][0]>=.003 for k in ('count','wrong'))
    pointer = all(e[k][1]>0 for k in ('count','wrong','balanced_pointer')) and e['missing_pointer'][1]>=-.003
    for tag,point,ci in [('quality',ok,proof),('safety',safe,clear),('shared',ok and safe,proof and clear),
                         ('improved',e['three'][0]>0,e['three'][1]>0),('pointer',kept,pointer),
                         ('decision',ok and safe and kept,proof and clear and pointer)]:
        assert r[tag] == ('negative' if not point else 'inconclusive' if not ci else 'success')


def main(out,root):
    torch.set_num_threads(1)
    cfg,paths,_ = data.bind(root)
    setup = load(out/'setup.json')
    r = load(out/'verified.json')
    assert all(setup[k]==v for k,v in cfg.items())
    assert r == load(out/'scores.json') and r['setup'] == digest(out/'setup.json')
    assert setup['work'] == dict(audit546.charge(),Count=[127,32],Wrong=[127,32])
    assert setup['pilot']['supplied']>=.02 and setup['pilot']['supplied']>setup['pilot']['shuffled']
    prior,embed,models = params(paths)
    cache = archive(out,r,'audit')
    both,bounds = {},stream_intervals()
    for name,result in r['results'].items():
        a = inputs(paths,name)
        z = {k:archive(out,r,name+'-'+k) for k in [*setup['work'],'controls']}
        mixture(a,z,prior,result)
        copy_head(a,z,cache,embed,models)
        both[name] = accounting(a,z,result,bounds)
        verdict(result)
        print('Checked ordered forecasts, copy probabilities and decisions',name,flush=True)
    for k,y in r['contrasts'].items():
        close(y,bounds(both['RareKeys'][k].mean(0)-both['Even'][k].mean(0)))
    assert r['decision'] == r['results']['RareKeys']['decision']


if __name__ == '__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
