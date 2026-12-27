"""F00086. Measure old and new skills in two running averages of one training path."""
import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import torch

from slower_average import ordered, te
from ordered_split import slow, fast, rc, ma, ROWS

HALVES={'fast':32,'slow':128}
LIMIT=.03


def difference(start,now):
    # Errors are in bits per character. Positive drift means damage.
    head=start['fast']-start['slow']
    fast_loss=now['fast']-start['fast']
    slow_loss=now['slow']-start['slow']
    resistance=fast_loss-slow_loss
    lead=now['fast']-now['slow']
    assert abs(head+resistance-lead)<1e-12
    return dict(before=head,fast=fast_loss,slow=slow_loss,resistance=resistance,lead=lead)


def verdict(arms,timing):
    rows={}
    for key,v in arms.items():
        tick=str(v['delay']) if timing=='alarm' else '128'
        for k,probe in v['scores'][tick].items():
            if k[-1]==key[0]:
                rows[key+'-'+k]=difference(v['scores']['0'][k],probe)
    assert len(rows)==4
    checks={name:all(v[name]<=LIMIT for v in rows.values()) for name in HALVES}
    return dict(panels=rows,stable=checks,resistant=all(v['resistance']>=LIMIT for v in rows.values()))


def probes(net,averages,tests):
    pairs={k:rc.st.readout((net,m),tests) for k,m in averages.items()}
    assert all(pairs['fast'][k]['live']==pairs['slow'][k]['live'] for k in tests)
    return {k:dict(live=pairs['fast'][k]['live'],**{n:y[k]['saved'] for n,y in pairs.items()})
            for k in tests},pairs


def run(a,key,refs,data,tests):
    net=te.Model(200,0,te.SEED).cuda()
    opts=te.optimizer(net)
    averages={n:deepcopy(net).requires_grad_(False) for n in HALVES}
    alarm=ma.Alarm()
    seq=torch.cat([data[key[0]],data[key[1]][:128]])
    assert len(seq)==ROWS+128 and rc.RATE==1-2**(-1/32)
    refs={k:y['starts'][key] for k,y in refs.items()}
    delay=refs['fast']['delay']
    assert 64<delay<128 and delay==refs['slow']['delay']
    assert te.model_hash(net)==refs['fast']['start']==refs['slow']['start']
    scores,hashes,trace={},{},[]
    for t,row in enumerate(seq,1):
        trace.append(fast.online(net,opts,averages['fast'],row[None],t,alarm))
        with torch.no_grad():
            torch._foreach_lerp_(list(averages['slow'].parameters()),list(net.parameters()),
                                 1-2**(-1/HALVES['slow']))
        offset=t-ROWS
        if offset not in (0,16,32,64,delay,128):
            continue
        seen,pairs=probes(net,averages,tests)
        scores[str(offset)]=seen
        hashes[str(offset)]={k:te.model_hash(m) for k,m in dict(live=net,**averages).items()}
        if offset==0:
            earlier=rc.read_live(net,tests)
            for ref in refs.values():
                assert earlier==ref['probes'][str(ROWS)]
        if offset==delay:
            for name,m in averages.items():
                assert refs[name]['at_split']==pairs[name]
                path=getattr(a,name)/(key+'-fork')
                archived=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
                slow.compare(rc.snapshot(net,opts,m,t),archived)
                with np.load(path.with_suffix('.npz')) as z:
                    np.testing.assert_array_equal(np.asarray(trace),z['signals'])
        print(key,offset,seen['old-'+key[0]],flush=True)
    log=np.asarray(trace)
    assert np.isfinite(log).all() and log.shape==(ROWS+128,2)
    state=rc.snapshot(net,opts,averages['fast'],t)
    state['slow']=averages['slow'].state_dict()
    slow.write_check(a.out,key,state,dict(signals=log),a.action=='verify')
    return dict(delay=delay,hashes=hashes,scores=scores)


def experiment(a):
    te.configure()
    if a.action=='run':
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Choose an empty folder')
    paths={k:(getattr(a,k)/'summary.json').read_bytes() for k in HALVES}
    refs={k:json.loads(v) for k,v in paths.items()}
    sources={k:te.digest(v) for k,v in paths.items()}
    control=json.loads((a.slow/'comparison.json').read_text())
    assert control['pilot']==sources['fast'] and control['current']==sources['slow']
    assert control['half_life']==HALVES['slow']
    data,_,tests,meta=ordered.ordered()
    for rec in refs.values():
        assert rec['seed']==te.SEED and rec['schedule']=='ordered' and rec['data']==meta
        assert rec['script']==te.digest(Path(ordered.__file__).read_bytes())
    arms={key:run(a,key,refs,data,tests) for key in ('SG','GS')}
    checks={label:verdict(arms,label) for label in ('alarm','extended')}
    result=dict(seed=te.SEED,torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                script=te.digest(Path(__file__).read_bytes()),source=sources,half_lives=HALVES,
                arms=arms,decisions=checks)
    if a.action=='run':
        te.save_json(a.out,result)
    else:
        assert result==json.loads((a.out/'summary.json').read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('fast','slow','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        tmpl=Path(__file__).with_name('average_drift.html.in').read_text()
        result=json.loads((args.out/'summary.json').read_text())
        (args.out/'comparison.html').write_text(tmpl.replace('__DATA__',json.dumps(result,allow_nan=False)))
    else:
        experiment(args)
