"""F446. Is interruption practice sufficient to restore paired recall?"""
from pathlib import Path
import sys
import numpy as np
import torch
import recsa_length as earlier
import recsa_practice as plan
import recsa_tutor as coach
from recsa_length import train,fast,fit,prompt
from subword_common import HERE,digest,load,stream,write,observations,vector

SPEC = HERE.parent/'tasks/00434-recsa-resume.json'
MODULES = earlier.MODULES+['recsa_practice','recsa_tutor','recsa_resume','test_recsa_resume','audit446']


def decision(start,a,b,delta):
    safe = all(10*b['all']>=9*z['all'] and 10*b['Lead4096']>=9*z['Lead4096']
               and b['long']-z['long']<=.03 for z in [start,a])
    def outcome(k,goal,eligible):
        if not eligible or b[k]<goal or b[k]-a[k]<10:
            return 'negative'
        return 'success' if delta[k][1]>0 else 'inconclusive'
    return dict(recovery=outcome('Gap4096',32,safe),extension=outcome('Gap16384',20,True))


def checks():
    a = dict(Lead4096=80,all=300,long=2.,Gap4096=0,Gap16384=10)
    b = dict(a,Gap4096=32,Gap16384=20,all=270,Lead4096=72)
    delta = dict(Gap4096=[.25,.1],Gap16384=[.08,0])
    assert decision(a,a,b,delta)==dict(recovery='success',extension='inconclusive')
    for updates in [dict(Lead4096=71),dict(long=2.04),dict(all=269),dict(Gap4096=31)]:
        assert decision(a,a,dict(b,**updates),delta)['recovery']=='negative'


def checkstep(model,pools,row,target):
    old = {k:v.clone() for k,v in model.state_dict().items()}
    fixed = vector(pools) if pools is not None else None
    pos = int(target)
    changed = row.clone()
    changed[pos:] = (changed[pos:]+17)%10000
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
        a,b = [train.forward(model,pools,z[:-1][None])[:,:pos] for z in (row,changed)]
        assert torch.equal(a,b)
        loss = train.objective(model,pools,row,4096,False)
    full = coach.step(model,pools,fit.optimizer(model),row,target,.00004)
    torch.testing.assert_close(full[2],loss[pos-1],atol=1.e-5,rtol=1.e-5)
    torch.testing.assert_close(full[0],torch.cat([loss,loss[pos-1].expand(128)]).mean(),atol=1.e-5,rtol=1.e-5)
    assert torch.isfinite(full).all() and full[-1]>0 and not torch.equal(old['table.weight'],model.table.weight)
    if pools is not None:
        fit.verify_params(model,old,pools,fixed)
    model.load_state_dict(old)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)


def loadstart(f435,key):
    return fit.ev.load_reader(f435/(key+'Long-16384.pt'))


def qualify(f435,old,models,batch,targets,record,dev,data):
    checks()
    np.testing.assert_allclose(record['rate'][[0,511,26623,-1]],np.array([1/512,1,1,.01])*.00004)
    for kind,(_,pools) in models.items():
        before = loadstart(f435,kind)
        key = kind+'Long'
        saved = np.load(f435/(key+'.npz'))
        for name in ['Lead4096','Gap4096']:
            result = train.probe(before,pools,data,name)
            for k,v in result.items():
                np.testing.assert_array_equal(v,saved[name+'_'+k])
        np.testing.assert_array_equal(train.validate(before,pools,dev),old[key]['validation'][-1])
        for row in batch[:,0]:
            checkstep(before,pools,row,targets[0])
    return observations(SPEC,dict(sources=(0,4),matched=(0,plan.COUNT),replay=(0,4),
                                  steps=(0,4),validation=(0,2),decision=(0,4)))


def main(mode,out,*args):
    f257,f431,f433,f435,f441 = args[0],*args[-4:]
    setup,panel,models = fast.base.sources(SPEC,MODULES,*args[:-4])
    earlier.archives(setup,f431,f433)
    for label,folder in [('f441',f441),('f435',f435)]:
        old = load(folder/'verified.json')
        prev = load(folder/'setup.json')
        assert old==load(folder/'scores.json') and old['setup']==digest(folder/'setup.json')
        assert prev['f431']==setup['f431'] and prev['device_id']==setup['device_id']
        setup[label] = digest(folder/'verified.json')
        if label=='f441':
            assert prev['pairs']==digest(folder/'pairs.npz')
        else:
            assert all(setup['code'][k]==v for k,v in prev['code'].items())
            for key in ['DenseLong','LearnedLong']:
                assert old[key]['states'][-1]==digest(folder/(key+'-16384.pt'))
                assert old[key]['raw']==digest(folder/(key+'.npz'))
    pairs = np.load(f441/'pairs.npz')['pairs'].astype(np.int64)
    text = stream(f257,'train')
    record = plan.schedule(pairs,len(text))
    data = prompt.make(panel,f257)
    dev,report = train.evalrows(f257)
    out.mkdir(exist_ok=True,parents=True)
    if mode!='verify':
        rows = plan.batch(text,record,mode=='preflight')
        batch = torch.as_tensor(rows,device='cuda',dtype=torch.long)
        targets = torch.as_tensor(record['target'],device='cuda')
        del rows
    if mode=='preflight':
        setup['observations'] = qualify(f435,old,models,batch,targets,record,dev,data)
        write(out/'setup.json',setup)
        print('Practice matched. F435 replays and weighted update checks passed.')
        return
    verify = mode=='verify'
    assert verify or mode=='run'
    prev = load(out/'setup.json')
    setup['observations'] = prev['observations']
    assert prev==setup and all(r['value']==0 for r in prev['observations'])
    stats = dict(setup=digest(out/'setup.json'))
    records = {}
    for arm in coach.ARMS:
        kind = 'Dense' if arm.startswith('Dense') else 'Learned'
        pools = models[kind][1]
        model = loadstart(f435,kind)
        if not verify:
            assert not train.savepoint(out,arm,512).exists()
            row = int(arm.endswith('Resume'))
            coach.practice(out,arm,model,pools,batch[row],targets,record,dev)
        records[arm],log = coach.read(out,arm,model,pools,dev,report,panel,data,verify)
        stats[arm] = dict(log,**earlier.area(records[arm]))
        print(arm,earlier.area(records[arm]),flush=True)
        del model
        if arm.endswith('Resume'):
            a,b = kind+'Intact',kind+'Resume'
            diff = earlier.compare(records[a],records[b])['change']
            stats[kind] = dict(change=diff,**decision(old[kind+'Long'],stats[a],stats[b],diff))
            print(kind,stats[kind],flush=True)
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
