"""F239. Compare last-layer distributions at long gaps. No spelling labels."""
from collections import defaultdict
from pathlib import Path
import sys
from types import MethodType

import numpy as np
import torch

from crossed_graph import digest,write
import audit236
import audit239
import deep_names as deep
import forest_paths as search

frozen,shift,tree = search.frozen,search.shift,search.tree
SPEC = frozen.HERE.parent/'tasks/00227-path-fidelity.json'
F235 = '3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f'
F236 = '8f26450e88df712f67b6f2a47709a2ec0362b8aaa3cc1cfb025cfa1dc26bd4ae'
ARMS = ('Full','Base','Key4','Shift4','Key16','Key32','Shift','Near')


def bind(cache,archive,source,paths):
    assert digest(SPEC.with_suffix('.md'))==frozen.load(SPEC)['plan_sha256']
    assert digest(source/'setup.json')==F235
    assert digest(paths/'verified.json')==digest(paths/'scores.json')==F236
    assert frozen.load(paths/'verified.json')['setup']==digest(paths/'setup.json')
    audit = frozen.load(source/'dense_audit.json')
    assert audit['decision']=='blocked' and audit['setup']==F235
    old,prior = (frozen.load(loc/'setup.json') for loc in (source,paths))
    assert not deep.admission(old['observations'])
    assert shift.admitted(frozen.load(search.SPEC),prior['observations'])
    assert old['gpu']==prior['gpu']==torch.cuda.get_device_name()
    assert old['torch']==prior['torch']==str(torch.__version__)
    assert torch.get_float32_matmul_precision()=='highest'
    for setup in (old,prior):
        assert setup['code']==frozen.sources(*setup['code'])
    frozen.inputs(cache,archive,'report')
    report,pilot = deep.fixtures(source,cache),deep._read(source,old,True)
    assert len(report[0])==96 and len(pilot[0])==8
    code = {**old['code'],**prior['code'],**frozen.sources('path_fidelity','audit239')}
    return dict(code=code,spec_sha256=digest(SPEC),source=F235,paths=F236,
                weights=prior['weights'],gpu=prior['gpu'],torch=prior['torch'],
                report=old['stream'],pilot=old['pilot_stream']),report,pilot


def shifted4(bank):
    """Start at four displaced entries, follow larger scores, keep siblings."""
    rank = bank.z.masked_fill(bank.l<=0,-torch.inf)
    selected = rank.topk(4,dim=1).indices ^ 64
    a = bank.a.gather(1,selected)
    l = bank.l.gather(1,selected)
    assert (l>0).all()
    z = bank.z.gather(1,selected)
    addresses = [bank.a]
    levels = [bank.l.scatter(1,selected,-1)]
    scores = [bank.z]
    for _ in range(bank.max_level):
        valid = l>0
        child = torch.where(valid,l-1,-1)
        r = torch.where(valid,a+(1<<child.clamp_min(0)),a)
        left,right = bank.dots(a,child),bank.dots(r,child)
        move = right>left
        addresses.append(torch.where(move,a,r))
        scores.append(torch.where(move,left,right))
        levels.append(child)
        a = torch.where(move,r,a)
        z = torch.where(valid,torch.maximum(left,right),z)
        l = torch.where(valid,child,l)
    a,l,z = (torch.cat([*v,last],1) for v,last in
             ((addresses,a),(levels,l),(scores,z)))
    logits = (z+l.float()*np.log(2.)).masked_fill(l<0,-torch.inf)
    y = torch.bmm(logits.softmax(-1)[:,None],bank.vectors(a,l,1)).reshape(-1,256)
    return y,a,l


def outputs(model,tokens,positions,check=None):
    batch = np.arange(len(tokens))
    bank,x,z = search.setup_bank(model,tokens,batch,positions)
    logits,heads,counts = {},{},{}
    for arm in ARMS:
        y,a,l = shifted4(bank) if arm=='Shift4' else bank.read(arm)
        logits[arm] = search.path.logits(model,x,y)
        heads[arm] = y
        counts[arm] = (l>=0).sum(dim=1)
        if check is not None:
            oracle = audit236.direct(z[0].cpu().numpy(),int(positions[0]),
                                     a[:4].cpu().numpy(),l[:4].cpu().numpy())
            check['direct'].append(float(abs(y[0].cpu().numpy()-oracle).max()))
    for name,other in [('Key4','Shift4'),('Key32','Shift')]:
        assert torch.equal(counts[name],counts[other])
        if check is not None:
            check['cost'].extend([0]*len(counts[name]))
    return logits,heads,counts


def prefixes(cases):
    rows,ids = cases
    q = np.repeat(np.array([r['target']-1 for r in rows]),2)
    mask = torch.arange(ids.shape[-1])[None,:] > torch.tensor(q)[:,None]
    clean = ids[:,:,0].flatten(0,1).masked_fill(mask,0)
    assert torch.equal(clean,ids[:,:,1].flatten(0,1).masked_fill(mask,0))
    return clean,q


def js(a,b):
    left,right = [x.double().log_softmax(-1) for x in (a,b)]
    mid = torch.logaddexp(left,right)-np.log(2.)
    return (left.exp()*(left-mid)+right.exp()*(right-mid)).sum(-1)/(2*np.log(2.))


def native(m,arm,tokens,q):
    tree.install(m,'Recent')
    if arm=='Full':
        layer = m.layers[-1]
        layer.forward = MethodType(tree.fold.crossed.Layer.forward,layer)
    return m(tokens)[np.arange(len(q)),q]


def preflight(archive,report,pilot):
    facts = defaultdict(list)
    for row in report[0]+pilot[0]:
        facts['identities'].append(int(row['gap']<1281))
        a,l = search.path.ranges(row['target']-1)
        i = row['first']
        facts['hidden'].append(int(np.any((l==0)&(a>=i)&(a<i+len(row['pair'][0])))))
    x,q = prefixes(pilot)
    for s in deep.SEEDS:
        model = tree.install(frozen.frozen(archive,int(s)),'Recent')
        signal = []
        for i in range(0,len(q),4):
            tokens,pos = x[i:i+4].long().cuda(),q[i:i+4]
            out,_,_ = outputs(model,tokens,pos,facts)
            signal.extend(js(out['Full'],out['Base']).tolist())
            for arm in ('Full','Base'):
                ref = native(model,arm,tokens,pos)
                facts['native'].extend((ref-out[arm]).abs().amax(1).tolist())
            if not i:
                mask = torch.arange(x.shape[1],device='cuda')[None]>torch.tensor(pos,device='cuda')[:,None]
                altered = torch.where(mask,(tokens+199)%256,tokens)
                edited,_,_ = outputs(model,altered,pos)
                facts['future'].extend(float((out[a]-edited[a]).abs().max()) for a in ARMS)
                altered[np.arange(len(pos)),pos] ^= 15
                visible,_,_ = outputs(model,altered,pos)
                facts['visible'].append(float((out['Base']-visible['Base']).abs().max()))
        facts['signal'].append(float(np.mean(signal)))
    return shift.observations(frozen.load(SPEC),facts)


def measure(m,cases,audit):
    x,q = prefixes(cases)
    values = {a:defaultdict(list) for a in ARMS}
    for i in range(0,len(x),8):
        out,heads,counts = outputs(m,x[i:i+8].long().cuda(),q[i:i+8])
        for a in ARMS:
            d = (audit239.js(out[a].cpu().numpy(),out['Full'].cpu().numpy()) if audit
                 else js(out[a],out['Full']).cpu().numpy())
            items = dict(js=d,agree=(out[a].argmax(1)==out['Full'].argmax(1)),
                         sq=(heads[a].double()-heads['Full'].double()).square().sum(-1),
                         norm=heads['Full'].double().square().sum(-1),
                         live=counts[a].view(-1,4).sum(-1))
            for k,v in items.items():
                values[a][k].extend(v.tolist())
    return {a:dict(r) for a,r in values.items()}


def analyze(values):
    result = {}
    for a,v in values.items():
        d = np.asarray(v['js']).reshape(-1,2).mean(1)
        result[a] = dict(js=float(d.mean()),agreement=int(sum(v['agree'])),
                         head_error=float(np.sqrt(sum(v['sq'])/sum(v['norm']))),
                         live=float(np.mean(v['live'])/4))
    ok = True
    for a,b in [('Key4','Base'),('Key4','Shift4'),('Key32','Shift')]:
        y,x = (np.array(values[z]['js']).reshape(-1,2).mean(1) for z in (b,a))
        draws = np.random.default_rng(239).integers(0,len(x),(5000,len(x)))
        gain = (y-x)[draws].mean(axis=1)
        low,high = np.percentile(gain,(2.5,97.5))
        item = result[a][b] = dict(reduction=float(1-x.mean()/y.mean()),ci=[float(low),float(high)])
        if a=='Key4':
            ok &= item['reduction']>=.20 and low>0
    return dict(summary=result,values=values,passed=bool(ok))


@torch.inference_mode()
def main(mode,out,cache,archive,*sources):
    assert __debug__ and mode in ('preflight','run','verify')
    meta,report,pilots = bind(cache,archive,*sources)
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    if mode=='preflight':
        obs = preflight(archive,report,pilots)
        write(setup,dict(**meta,observations=obs))
        print(obs)
        return
    original = frozen.load(setup)
    assert all(original[k]==v for k,v in meta.items())
    assert shift.admitted(frozen.load(SPEC),original['observations'])
    verify = mode=='verify'
    saved = frozen.load(out/'scores.json') if verify else None
    results = {}
    for s in deep.SEEDS:
        model = tree.install(frozen.frozen(archive,int(s)),'Recent')
        values = measure(model,report,verify)
        if verify:
            prior = saved['results'][s]['values']
            for a,r in values.items():
                for key,row in r.items():
                    np.testing.assert_allclose(row,prior[a][key],rtol=0,atol=1e-10)
            values = prior
        results[s] = analysis = analyze(values)
        print(s,{a:round(v['js'],6) for a,v in analysis['summary'].items()},flush=True)
    passed = all(z['passed'] for z in results.values())
    data = dict(setup=digest(setup),results=results,decision='success' if passed else 'negative')
    audit239.check(data)
    if verify:
        assert saved==data
    write(out/('verified.json' if verify else 'scores.json'),data)
    print(mode,data['decision'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
