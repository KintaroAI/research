"""F489. Send an address estimated by one tree to a different frozen reader."""
from pathlib import Path
import sys
import numpy as np

import recsa_force as baseline
import recsa_proposal as link
import recsa_address as supervision
from recsa_force import dist,ev,route
from subword_common import HERE,digest,load,observations,write

SPEC = HERE.parent/'tasks/00477-recsa-relay.json'
MODULES = list(dict.fromkeys(baseline.MODULES+supervision.MODULES+[
    'recsa_proposal','recsa_relay','test_recsa_relay','audit489']))
SENDERS = {'Relay':'LearnedAddress','Displaced':'LearnedOffset'}
eq = np.testing.assert_array_equal


def sources(args):
    cfg,panel,models = dist.sources(SPEC,MODULES,*args[:-3])
    for root,n in zip(args[-3:],(431,438,461),strict=True):
        r = load(root/'verified.json')
        assert r==load(root/'scores.json') and r['setup']==digest(root/'setup.json')
        info = load(root/'setup.json')
        assert info['device_id']==cfg['device_id']
        assert all(cfg['code'][k]==v for k,v in info['code'].items())
        cfg[f'f{n}'] = digest(root/'verified.json')
        if n!=461:
            assert r['raw']==digest(root/('predictions.npz' if n==431 else 'outputs.npz'))
    senders,forecasts = {},{}
    for name,arm in SENDERS.items():
        root = args[-1]
        path = root/(arm+'-32768.pt')
        assert digest(path)==r[arm]['states'][-1] and digest(root/(arm+'.npz'))==r[arm]['raw']
        senders[name] = ev.load_reader(path)
        forecasts[name] = dict(np.load(root/(arm+'.npz')))
    return cfg,panel,models['Learned'],senders,forecasts,dict(np.load(args[-2]/'outputs.npz'))


def ranking(routes,cue,raw):
    match = routes//8==cue[:,None]//8
    return dict(wins=int(ev.wins(raw).sum()),both=int(match.all(1).sum()),one=int(match.sum()),
                exact=int((routes==cue[:,None]).sum()))


def paired(delta):
    reps = np.random.default_rng(4891).choice(delta,(5000,len(delta))).sum(1)
    return [int(delta.sum()),*np.percentile(reps,[2.5,97.5]).tolist()]


def run_case(values,name,reader,senders,saved,old,check):
    x,q,cue,tgt = values
    model,pools = reader
    raw = dict(cue=cue,q=q)
    table = {}
    wins = {}
    for key,arm in [('Free','Score'),('Known','Exact')]:
        item = {v:old[f'{name}_{arm}_{v}'] for v in ('scores','parents','work','coverage','mass')}
        if check:
            new = route.evaluate(model,pools,x,q,cue,tgt,arm,check=True)
            for k,v in item.items():
                eq(v,new[k])
        raw[key+'scores'] = item['scores']
        wins[key] = ev.wins(item)
        table[key] = dict(wins=int(wins[key].sum()))
    raw['count'] = old[name+'_Score_work']
    raw['Senderscores'] = saved['Relay'][name+'_scores']
    wins['Sender'] = ev.wins(dict(scores=raw['Senderscores']))
    table['Sender'] = dict(wins=int(wins['Sender'].sum()))
    for key,sender in senders.items():
        selection = link.send(sender,pools,x,q,check)
        groups = saved[key][name+'_slots'][:,:,3,0,:]
        proposed = selection['leaves'][:,:,::8]//8
        eq(proposed,groups)
        raw.update({key+k:v for k,v in selection.items()})
    if check:
        # Verify both requested positions without inspecting prediction outcomes.
        probe = link.receive(model,pools,x[:4],q[:4],tgt[:4],raw['Relaywhere'][:4],True)
        eq(probe['work'],raw['count'][:4])
        return
    raw['Nearbywhere'] = link.nearby(raw['Relaywhere'],q)
    table['unchanged'] = int((raw['Nearbywhere']==raw['Relaywhere']).sum())
    for key in ('Relay','Displaced','Nearby'):
        offered = raw[key+'where']
        response = link.receive(model,pools,x,q,tgt,offered,check)
        eq(response['work'],raw['count'])
        raw.update({key+k:v for k,v in response.items()})
        table[key] = ranking(offered,cue,response)
        wins[key] = ev.wins(response)
    table['changes'] = {k:paired(wins['Relay']-wins[k]) for k in ['Free','Displaced','Nearby']}
    return raw,table,wins['Relay']-wins['Sender']


def main(mode,out,*args):
    cfg,panel,reader,senders,forecasts,old = sources(args)
    out.mkdir(parents=True,exist_ok=True)
    setup = out/'setup.json'
    checks = mode=='preflight'
    if checks:
        from test_recsa_relay import fixtures
        fixtures()
    else:
        gate = load(setup)
        assert all(gate[k]==v for k,v in cfg.items()) and all(not o['value'] for o in gate['observations'])
    raw,table,contrast = {},{},{}
    for name,inputs,_ in baseline.inputs(panel,args[0],args[-3]):
        if name=='Base' or (checks and name.endswith('16384')):
            continue
        result = run_case(inputs,name,reader,senders,forecasts,old,checks)
        if checks:
            print('Reproduced both sender paths, recipient and equal group work',name)
            continue
        arrays,table[name],contrast[name] = result
        print(name,table[name],flush=True)
        raw.update({name+'_'+lab:item for lab,item in arrays.items()})
    if checks:
        cfg['observations'] = observations(SPEC,dict(archives=(0,3),branches=(0,4),opening=(0,4),
                                                  causal=(0,4),rules=(0,4),decisions=(0,4)))
        write(setup,cfg)
        return
    verdict = {}
    for size,threshold in [('4096',25),('16384',15)]:
        lead,gap = 'Lead'+size,'Gap'+size
        table[gap]['combined'] = paired(contrast[lead]+contrast[gap])
        verdict[size] = link.decide(table[lead],table[gap],threshold)
    archive = out/'outputs.npz'
    if mode=='run':
        with archive.open('xb') as file:
            np.savez(file,**raw)
    else:
        with np.load(archive) as z:
            assert set(z.files)==set(raw)
            for k,v in raw.items():
                eq(v,z[k],strict=True)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(setup=digest(setup),actual=table,raw=digest(archive),decision=verdict,seed=4891))
    print(verdict)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
