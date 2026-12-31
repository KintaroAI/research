"""F512. Replay F441/F444 addresses, with F506 as same-device frozen baseline."""
import sys
from pathlib import Path
import numpy as np
import torch

import recsa_aging as age
import recsa_deliver as deliver
import recsa_eval as ev
import recsa_mentions as mentions
import relocate_results as price
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00500-recsa-relocate.json'
CODE = ('recsa_deliver','recsa_expose','relocate_results','recsa_relocate',
        'audit512','test_recsa_relocate','test_recsa_reopen')
PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    258:'01a94285bab0d4ca75a999bf79d4ecc4a68f366086064fe7dd3fef2bf58b2fa4',
    431:'79f2a5a0fc8c61d37ac443b84145783b08d40a66055e87f8459ad4f631e79d99',
    435:'5f8b7ead2bd47a62d7db5a5980822a02bac7dd9fd2244f2af686d21ee2a6265c',
    441:'89ab7cd03524cc1a06340179ea746c1c794cf0bfd09364606a2eb2442d4ccd31',
    444:'ea5d16441742ccc33cb9c2ba0341fc5c0beaf7abbd14b42e936d38d26aa8819f',
    506:'2daea5cf5088ab4256b943d6214bd61856200e43f06873d707bdfd69cccb40d1',
}
eq = np.testing.assert_array_equal


def sources(f257,cache,f228,f242,f258,f431,f435,f441,f444,f506):
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    setup = dict(spec_sha256=digest(SPEC),torch=torch.__version__,numpy=np.__version__,
                 device=torch.cuda.get_device_name(),code={m:digest(HERE/(m+'.py')) for m in CODE})
    for n,path in zip(PINS,(f257,f258,f431,f435,f441,f444,f506),strict=True):
        setup['f'+str(n)] = digest(path/'verified.json')
        assert setup['f'+str(n)]==PINS[n] and digest(path/'scores.json')==PINS[n]
        cfg = load(path/'setup.json')
        score = load(path/'verified.json')
        assert (score['training'] if n==258 else score)['setup']==digest(path/'setup.json')
        for m,h in cfg['code'].items():
            assert h==digest(HERE/(m+'.py'))
            setup['code'][m] = h
        if n in (441,444,506):
            assert score['raw']==digest(path/'outputs.npz')
        if n==441:
            assert digest(path/'pairs.npz')==cfg['pairs']
        if n==431:
            assert digest(path/'predictions.npz')==score['raw']
        if n==435:
            setup['checkpoint'] = digest(path/'DenseLong-16384.pt')
            assert setup['checkpoint']==score['DenseLong']['states'][-1]
        if n==258:
            assert score['rows']==digest(path/'rows.json')
    setup['previous'] = cfg['device']
    model = ev.load_reader(f435/'DenseLong-16384.pt')
    panel = ev.panel(f257,cache,f228,f242)
    assert panel[0]==load(f258/'rows.json')
    data = age.prompt.make(panel,f257)
    with np.load(f431/'predictions.npz') as prior:
        for k in ('cue','q','chosen','tgt','insert'):
            eq(data[k],prior[k])
    a = dict(chosen=data['chosen'],tgt=data['tgt'])
    with np.load(f441/'pairs.npz') as pack:
        lex = {k:pack[k] for k in ('labels','complete')}
    with np.load(f441/'outputs.npz') as ref,np.load(f444/'outputs.npz') as tree:
        for case in deliver.CASES:
            x,q,cue = age.prompt.extend(data,deliver.N,case=='Gap')
            p = case+'16384_'
            eq(q,ref[p+'q'])
            eq(cue,ref[p+'cue'])
            eq(np.arange(deliver.N)==cue[:,None],x[:,0]!=x[:,1])
            a[case+'_q'],a[case+'_cue'] = q,cue
            a[case+'_ids'] = x.astype('i2')
            # Save actual mean extents and device priors for the independent coverage check.
            plan = deliver.age.plan(deliver.N,torch.device('cuda',0),4)
            a[case+'_prior'] = plan[4].exp().cpu().numpy()[q//128]
            a[case+'_ranges'] = deliver.age.layout(deliver.N,4)[q//128,:,:2]
            views = mentions.panel(x,q,lex,True)
            for k,t in zip(('positions','views','query','borders'),views,strict=True):
                eq(t,ref[p+k])
            positions,_,_,borders = views
            for arm in deliver.ARMS:
                index = arm.removesuffix('Old')
                if index=='Scan':
                    selected,cost = ref[p+'Learned_index'][:,0],np.diff(borders)
                else:
                    selected,cost = tree[p+index+'_index'][:,0],tree[p+index+'_cost']
                assert np.all((selected>=borders[:-1])&(selected<borders[1:]))
                src = positions[selected]
                a[case+arm+'_proposal'] = src
                a[case+arm+'_cost'] = cost
                a[case+arm+'_address'] = deliver.address(q,src,arm=='GroupOld')
    for arm,n in [('Group',32),('Scan',42)]:
        assert (a['Gap'+arm+'_proposal']//8==a['Gap_cue']//8).sum()==n
    return setup,model,data,a


def baseline(model,data,a,f506):
    matches = {}
    with np.load(f506/'outputs.npz') as saved:
        for case,n in [('Lead',83),('Gap',0)]:
            result = age.names(model,data,case,'Age4')
            p = 'Age4'+case
            for k in ('q','cue'):
                eq(result[k],a[case+'_'+k])
                eq(result[k],saved[p+k])
            for k in ('scores','first'):
                a[case+'Age4_'+k] = result[k]
            same = price.wins(result['scores'])
            err = float(abs(saved[p+'scores']-result['scores']).max())
            flips = int((saved[p+'first']!=result['first']).sum())
            print('Age4 control',case,int(same.sum()),err,flips,flush=True)
            eq(same,price.wins(saved[p+'scores']))
            assert same.sum()==n and err<=.25 and flips<=2
            matches[case] = dict(bits=err,flips=flips)
    return matches


def measure(model,a,case,arm):
    tag = case+arm
    x = torch.tensor(a[case+'_ids'].astype('i8').reshape(256,-1),device='cuda')
    pos = torch.tensor(a[case+'_q'].repeat(2),device='cuda')
    tgt = torch.tensor(a['tgt'].repeat(2,axis=0),device='cuda')
    address = a[tag+'_address']
    slots = torch.tensor(address.repeat(2,axis=0),device='cuda')
    scores,first,weights = [],[],[]
    for i in range(0,256,4):
        s = slice(i,i+4)
        z,opening = deliver.forward(model,x[s],pos[s],slots[s])
        scores.append(z.double().log_softmax(-1).gather(-1,tgt[s])/np.log(2))
        first.append(z.argmax(-1))
        weights.append(opening)
    a[tag+'_scores'] = torch.cat(scores).reshape(128,2,2).cpu().numpy()
    a[tag+'_first'] = torch.cat(first).reshape(128,2).cpu().numpy().astype('i2')
    a[tag+'_weights'] = torch.cat(weights).reshape(128,2,4,4,8).cpu().numpy()
    fallback = address[:,2]<0
    for k in ('scores','first'):
        eq(a[tag+'_'+k][fallback],a[case+'Age4_'+k][fallback])
    assert np.isfinite(a[tag+'_scores']).all() and np.isfinite(a[tag+'_weights']).all()
    print(tag,price.wins(a[tag+'_scores']).sum(),'wins and',fallback.sum(),'unchanged',flush=True)


@torch.no_grad()
def main(mode,out,*args):
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.36)
    cfg,model,data,a = sources(*args)
    weights = vector(model)
    out.mkdir(parents=True,exist_ok=True)
    path = out/'setup.json'
    cfg['baseline'] = baseline(model,data,a,args[-1])
    if mode=='preflight':
        from test_recsa_relocate import qualify
        qualify(model,a)
        assert torch.equal(weights,vector(model))
        cfg['observations'] = observations(SPEC,dict(archives=(0,7),address=(0,256),age=(0,256),
                                            attention=(0,2),causal=(0,2),gates=(0,4)))
        write(path,cfg)
        print('Verified frozen controls, learned addresses, general slots and future isolation')
        return
    prior = load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and not any(o['value'] for o in prior['observations'])
    for case in deliver.CASES:
        for arm in deliver.ARMS:
            measure(model,a,case,arm)
            assert torch.equal(vector(model),weights)
    file = out/'outputs.npz'
    if mode=='verify':
        with np.load(file) as ref:
            assert set(ref.files)==set(a)
            for k,v in a.items():
                eq(v,ref[k],strict=True)
    else:
        with file.open('xb') as f:
            np.savez(f,**a)
    result = price.summarize(a)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(**result,raw=digest(file),setup=digest(path)))
    print(result['primary'],result['grouping'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
