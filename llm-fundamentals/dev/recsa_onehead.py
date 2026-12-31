"""F485. Repeat F461 with one head's queries and keys as the only adaptable parameters."""
from pathlib import Path
import sys
import torch

from recsa_address import (aux,train,coach,control,trial,plan,qualify,
                           summary,decide,MODULES as REFERENCE)
import recsa_lock as lock
from subword_common import HERE,digest,load,write,observations

SPEC = HERE.parent/'tasks/00473-recsa-onehead.json'
MODULES = REFERENCE+['recsa_lock','recsa_onehead','test_recsa_onehead','audit485']


def checks(record,dev,pools,data,raw,batch,initial,f435,f446):
    assert all(not i['value'] for i in qualify(record,dev,pools,data,raw,batch,initial,f435,f446))
    for bit in (0,64):
        model = trial.loadstart(f435,'Learned')
        target = int(record['target'][0])
        cue = int(record['left'][0]+128)^bit
        lock.qualify(model,pools,batch[0],target,cue)
    return observations(SPEC,dict(anchors=(0,2),row=(0,plan.COUNT),signal=(0,2),
                                  moving=(0,2),address=(0,6),mask=(0,4)))


def main(mode,out,*args):
    setup,panel,models,data,initial,text,record,raw = control.sources(args,SPEC,MODULES)
    dev,report = train.evalrows(args[0])
    pools = models['Learned'][1]
    f435,f446 = args[-3],args[-1]
    verify = mode=='verify'
    if not verify:
        batch = torch.tensor(plan.batch(text,record,mode=='preflight')[1],device='cuda',dtype=torch.long)
    out.mkdir(parents=True,exist_ok=True)
    if mode=='preflight':
        setup['observations'] = checks(record,dev,pools,data,raw,batch,initial,f435,f446)
        write(out/'setup.json',setup)
        print('Recovered F446. Passed label, gradient, mask and protection tests.')
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    assert mode in ('run','verify')
    stats = dict(setup=digest(out/'setup.json'),parameters=sum(p.numel() for p in models["Learned"][0].parameters()),
                 Plain=summary(raw['LearnedResume']))
    for arm in aux.ARMS:
        model = trial.loadstart(f435,'Learned')
        if not verify:
            assert not train.savepoint(out,arm,512).exists()
            lock.practice(out,arm,model,pools,batch,record,dev)
        raw[arm],log = coach.read(out,arm,model,pools,dev,report,panel,data,verify)
        scores = summary(raw[arm])
        stats[arm] = dict(log,**scores)
        print(arm,scores,flush=True)
    a,b = aux.ARMS
    stats['change'] = {ref:control.change(raw[ref],raw[a]) for ref in ('LearnedResume',b)}
    stats['outcomes'] = decide(initial['LearnedLong'],summary(raw['LearnedIntact']),
                               stats[a],[stats[b],stats['Plain']],list(stats['change'].values()))
    stats['decision'] = stats['outcomes']['recovery']
    write(out/('verified.json' if verify else 'scores.json'),stats)
    print(stats['outcomes'])


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
