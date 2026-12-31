"""F462. Bound the worst extra loss and check name recall on open text."""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_ordinary as before
import recsa_budget as risk
from subword_common import HERE,write,load,digest,observations

SPEC = HERE.parent/'tasks/00450-recsa-limit.json'
MODULES = before.MODULES+['recsa_budget','recsa_limit','test_recsa_limit','audit462']


def decide(keep,normal,eligible,hit,intact,extra):
    def tag(point,interval):
        return 'negative' if not point else 'success' if interval else 'inconclusive'
    guard = keep and normal[0]<=.002 and eligible[0]<=.05 and intact[0]>=-.05 and hit[0]>=.25
    bound = normal[2]<=.002 and eligible[2]<=.05 and intact[1]>=-.05 and hit[1]>0
    return dict(recall=tag(guard,bound),top=tag(extra[0]>=20,extra[1]>0))


def report(data,names):
    groups = {k:risk.question(data[k]) for k in before.CASES}
    base = risk.running(data['ordinary'],names)
    outcomes = {}
    for key,b in zip(risk.ARMS[4:],risk.BITS,strict=True):
        assert max([v[key]['worst'] for v in groups.values()]+[base[key]['maximum']])<=b+1.e-10
        keep = all(10*v[key]['strict']>=9*v['Copy' if label.startswith('Gap') else 'Recent']['strict']
                   for label,v in groups.items())
        outcomes[key] = decide(keep,base[key]['overall'],base[key]['names'],groups['Gap4096'][key]['gain'],
                               groups['Lead4096'][key]['gain'],groups['Gap4096'][key]['extra'])
    return dict(decision=outcomes['B4']['recall'],panels=groups,ordinary=base,gates=outcomes)


def identities():
    a = torch.tensor([[1.e-40,.9,.1],[.3,.35,.35]],dtype=torch.double)
    b = torch.tensor([[.7,1.e-40,.3],[.1,.1,.8]],dtype=torch.double)
    flag = torch.tensor([True,True,False])
    w = torch.tensor([[1.],[0.]],dtype=torch.double)
    forecasts = list(risk.mixtures(a,b,w,flag))
    assert len(forecasts)==11
    for p,bound in zip(forecasts[4:],risk.BITS,strict=True):
        assert (a.log2()-p.log2()).max()<=bound+1.e-10
        torch.testing.assert_close(p[1],a[1],atol=0,rtol=0)
        assert p[0,0]>1.e-4
    assert risk.order(a,torch.tensor([0,2])).tolist()==[3,2]
    assert risk.order(a,torch.tensor([1,1])).tolist()==[1,1]
    def sample(keep=True,lo=.002,h=.01,t=1.):
        return decide(keep,[.002,0,lo],[.05,0,.05],[.25,h,1],[-.05,-.05,0],[20,t,30])
    assert sample()==dict(recall='success',top='success')
    assert sample(False)['recall']=='negative' and sample(h=0)['recall']=='inconclusive'
    assert sample(lo=.003,t=0)==dict(recall='inconclusive',top='inconclusive')


def sources(args):
    setup,_,models = before.dist.sources(SPEC,MODULES,*args[:-8])
    f441,f452,f459 = args[-6],args[-2],args[-1]
    for label,f in [('f441',f441),('f452',f452),('f459',f459)]:
        prior = load(f/'setup.json')
        score = load(f/'verified.json')
        assert score==load(f/'scores.json') and score['setup']==digest(f/'setup.json')
        assert score['raw']==digest(f/'outputs.npz')
        assert all(setup['code'][k]==v for k,v in prior['code'].items())
        setup[label] = digest(f/'verified.json')
        if label=='f441':
            assert prior['pairs']==digest(f/'pairs.npz')
    assert all(prior[k]==v for k,v in setup.items() if k not in ('spec_sha256','code','f459'))
    ref = np.load(f452/'outputs.npz')
    old = dict(np.load(f459/'outputs.npz'))
    names = np.load(f441/'pairs.npz')['labels']>0
    assert names.sum()==404 and names[ref['tgt']].all()
    assert before.report(old,names)=={k:v for k,v in score.items() if k not in ('setup','raw')}
    return setup,models['Learned'],ref,old,names


def main(mode,out,*args):
    setup,reader,ref,old,names = sources(args)
    flag = torch.as_tensor(names,device='cuda')
    out.mkdir(exist_ok=True,parents=True)
    pilot = mode=='preflight'
    if pilot:
        identities()
    else:
        gate = load(out/'setup.json')
        assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    data = {}
    for label in before.CASES:
        raw,y,w = risk.read(reader,ref,old,label,flag)
        print('Restored',label,flush=True)
        if not pilot:
            data[label+'_raw'] = raw.view(torch.int16).cpu().numpy()
            data[label] = risk.analyze(raw,y,w,flag,True)
            for i,method in enumerate(risk.ARMS[:4]):
                bits = -np.diagonal(old[label+'_'+method],axis1=1,axis2=2).flatten()
                np.testing.assert_allclose(bits,data[label][i,:,0],atol=1.e-10)
    if pilot:
        for i in (0,119):
            risk.history({k:old[k][i:i+1] for k in ('raw','target','w','loss','top')},flag)
        setup['observations'] = observations(SPEC,dict(controls=(0,4),choices=(0,768),
                       payment=(0,4),raw=(0,2),trials=(0,7),decision=(0,4)))
        write(out/'setup.json',setup)
        return
    data['ordinary'] = risk.history(old,flag)
    result = report(data,names[old['target']])
    path = out/'outputs.npz'
    if mode=='verify':
        saved = np.load(path)
        assert set(saved.files)==set(data)
        for k,v in data.items():
            np.testing.assert_array_equal(saved[k],v)
    else:
        assert mode=='run'
        np.savez(path,**data)
    write(out/('verified.json' if mode=='verify' else 'scores.json'),
          dict(result,raw=digest(path),setup=digest(out/'setup.json')))
    print(result['gates'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
