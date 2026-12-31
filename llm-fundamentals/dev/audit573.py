"""F573. Independent CPU checks from the F555 raw rankings and F546 probabilities."""
from pathlib import Path
import sys

import numpy as np
import torch

from audit524 import close,archive,replay
from audit546 import prior
from recsa_utility_data import archive as original
from recsa_selectread_data import bind
from subword_common import digest,load

eq = np.testing.assert_array_equal


def sources(paths,z):
    old = original(paths[555],'search',*[f'{b}_Mix_{k}' for b in (0,1) for k in ('ids','values')])
    rows = load(paths[542]/'rows.json')['active']
    order = np.array(sorted(range(3072),key=lambda i:(rows[i]['shard'],rows[i]['index'])))
    assert digest(paths[542]/'sources.npz')==load(paths[542]/'setup.json')['sources']
    with np.load(paths[542]/'sources.npz') as packet:
        banks = packet['bank']
    for b,bank in enumerate(banks):
        ix = slice(b*3072,(b+1)*3072)
        score = old[str(b)+'_Mix_values']
        ids = old[str(b)+'_Mix_ids']
        best = np.array([sorted(range(16),key=lambda k:-row[k])[:2] for row in score])
        top = ids[np.arange(3072)[:,None],best]
        eq(z['choice'][ix],top)
        close(z['gap'][ix],score[np.arange(3072),best[:,0]]-score[np.arange(3072),best[:,1]])
        eq(z['hit'][ix],bank[top]==order[:,None])
        keys = original(paths[542],f'b{b}-routes','key','v')
        k,q = keys['key'][top].astype('f8'),keys['v'][:,None].astype('f8')
        cos = (k*q).sum(2)/np.sqrt((k*k).sum(2)*(q*q).sum(2))
        close(z['cosine'][ix],cos)
        present = np.isin(order,bank)
        eq(z['pairs'][(~present).astype(int),np.arange(3072)],np.arange(3072)+b*3072)
    eq(z['hit'].sum(0),[1133,186])


def masks(delta):
    rng = np.random.default_rng(5731)
    selected = {'First':np.zeros(6144,bool),'Both':np.ones(6144,bool)}
    for i,z in enumerate(np.split(delta,96)):
        perm = rng.permutation(64)
        half = sorted(range(64),key=lambda j:z[j])[:32]
        for k,g in [('Gap',z<=np.log(3.)),('Half',np.isin(np.arange(64),half))]:
            selected.setdefault(k,np.zeros(6144,bool))[64*i:64*i+64] = g
            sampled = selected.setdefault('Random'+k,np.zeros(6144,bool))
            sampled[64*i+perm[:np.count_nonzero(g)]] = True
    return selected


def prices(paths,z,mask,r):
    net = {k:v.numpy() for k,v in torch.load(paths[524]/'Utility.pt',weights_only=True,
                                             map_location='cpu').items()}
    with np.load(paths[524]/'training.npz') as s:
        params = (net,s['mean'],s['scale'])
    f = original(paths[555],'Mix')
    b = original(paths[549],'Even-Shared','read','reference')
    f.update(reference=b['reference'],read=np.column_stack((b['read'][:,:1],f['read'])))
    p = prior(f,z,'Shared',params)
    cos = {'cosine':z['cosine'][:,[0,0]]}
    single = dict(f,w=z['First_w'],observed=f['observed'][:,[0,0]])
    p1 = prior(single,cos,'Cosine',params)
    close(replay(p,f['read']),f['cost'])
    for name,take in mask.items():
        eq(z[name+'_take'],take)
        w = np.where(take[:,None],p,p1)
        close(w,z[name+'_w'])
        close(replay(w,f['read']),z[name+'_cost'])
        expected = np.where(take[:,None],f['cost'],z['First_cost'])
        close(expected,z[name+'_cost'])
        assert r['deviation'][name]<=2.e-11
    return f['read'][:,0]


def work(m,result,counters):
    jobs = result['work']
    assert jobs['calls']==m.sum()
    for group in (32,64,128):
        rows = []
        for batch in np.split(m,6144//group):
            v = int(batch.sum())
            chunks = -(-v//32)
            old = group+32*chunks
            rows.append([v,chunks*32,group*127+old*255,group*96+old*128])
        if group==64:
            eq(counters,rows)
        _,p,h,o = np.sum(rows,axis=0)
        j = jobs['batches'][str(group)]
        eq([j['padded'],j['hidden'],j['output']],[p,h,o])
        close([j['hidden_saved'],j['output_saved']],[1-h/(6144*637),1-o/(6144*352)])
    return (counters[:,2:].sum(0)<=.85*6144*np.array([637,352])).all()


def decision(rule,interval):
    return 'negative' if not rule else 'success' if interval else 'inconclusive'


def assess(z,r,masks,recent):
    close(recent.mean(),r['baseline'])
    ix = z['pairs']
    gains = {k:(recent-z[k+'_cost'])[ix].mean(2) for k in masks}
    both,first = gains['Both'],gains['First']
    rng = np.random.default_rng(5491)
    sampled = np.hstack([rng.integers(0,12,(5000,12))+offset for offset in [0,12]])
    weights = np.stack([np.bincount(x,minlength=24) for x in sampled])/24
    for name,m in masks.items():
        row = r['rows'][name]
        cheap = work(m,row,z[name+'_counts'])
        d = gains[name]
        close(d.mean(),row['balanced'])
        close(d.mean()/both.mean(),row['retained'])
        eq(row['calls'],m[ix].sum(1))
        for i,k in enumerate(('present','missing')):
            items = row[k]
            harm = np.maximum(-d[i]*32,0.)
            assert items['harmed']==(harm>0).sum()
            close([items['saved'],items['first'],items['lost'],items['worst']],
                  [d[i].mean(),(recent-z[name+'_cost'])[ix[i],0].mean(),harm.sum(),harm.max()])
        skipped = z['hit'][:,1]&~m
        hit = row['hits']
        eq([hit[k] for k in ('first','second','skipped')],[1133,186-skipped.sum(),skipped.sum()])
        loss = (z[name+'_cost']-z['Both_cost'])[skipped]
        close(loss.sum(),hit['sum_bits'])
        if len(loss):
            close(loss.mean(),hit['mean_extra'])
        else:
            assert hit['mean_extra'] is None
        checks = dict(above90=(d-.90*both).mean(0),extra=both[1]-d[1],
                      harm=np.signbit(d[1])*1.-np.signbit(both[1]),saved=d.mean(0),
                      vs_first=(d-first).mean(0),vs_both=(d-both).mean(0))
        if name in ('Gap','Half'):
            prob = np.array([m[j:j+64].mean() for j in range(0,len(m),64)])
            base = first+(both-first)*prob[ix//64]
            checks.update(random=base.mean(0),advantage=(d-base).mean(0),
                          sampled=(d-gains['Random'+name]).mean(0))
        ci = {}
        for k,x in checks.items():
            averages = np.array([chunk.mean() for chunk in np.split(x,24)])
            ci[k] = [x.mean(),*np.quantile(weights@averages,[.025,.975])]
            close(ci[k],row['effects'][k])
        if 'advantage' in ci:
            assert row['selection']==decision(ci['advantage'][0]>0,ci['advantage'][1]>0)
        if name in ('Gap','First','Half'):
            ok = cheap and d.mean()>=.95*both.mean() and ci['extra'][0]<=.001 and ci['harm'][0]<=.02
            assert r['status'][name]==decision(ok,ci['above90'][1]>0 and ci['extra'][2]<.002)
    assert r['decision']==r['status']['Gap']


def main(out,root):
    spec,paths = bind(root)
    setup,r = load(out/'setup.json'),load(out/'verified.json')
    assert all(setup[k]==v for k,v in spec.items()) and all(v['value']==0 for v in setup['observations'])
    assert digest(out/'setup.json')==r['setup'] and r==load(out/'scores.json')
    z = archive(out,r,'trace')
    sources(paths,z)
    mask = masks(z['gap'])
    recent = prices(paths,z,mask,r)
    assess(z,r,mask,recent)
    print('Confirmed F555 rankings, paired sources, all six policies, priors, costs, padding and intervals.')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
