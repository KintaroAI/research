"""F377. Test transfer of who gives and who receives. Reuse the F375 head untouched."""
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

import handoff377_panel as panel
import handoff377_probe as probe
import handoff377_lm as lm
import subword_actors as old
import audit375
from subword_common import HERE,bind,load,digest,write,observations
from subword_countwords import store

SPEC=HERE.parent/'tasks/00365-subword-handoff.json'
MODULES=sorted(set(old.MODULES+['handoff377_panel','handoff377_lm','handoff377_probe',
    'subword_handoff377','test_subword_handoff377','audit377']))
PIN='6f0ea7bb272ead9db54f43cdbae94d5d370d86712b99c4f7db29d7a3fd62ab36'


def inputs(root):
    f=root/'exp_00375/001_actors'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    earlier,p,_,pairs,m,_,_=old.inputs(root)
    before=load(f/'setup.json')
    assert before.pop('observations') and earlier==before
    cfg=bind(p[257],SPEC,MODULES)
    tok=Tokenizer.from_file(str(p[257]/'tokenizer.json'))
    prior=np.unique(pairs['train'])
    data={k:panel.source(tok,k,prior) for k in panel.SPLITS}
    assert digest(f/'heads.npz')==s['raw']['heads']
    with np.load(f/'heads.npz') as z:
        heads=dict(z)
    cfg.update(f375=PIN,f258=lm.PIN,pairs={k:old.stamp(d) for k,d in data.items()},
               exposure={k:panel.counts(d,prior) for k,d in data.items()})
    return cfg,f,m,heads,data,lm.open_reader(root)


def evaluate(m,heads,data):
    start=old.state(m)
    arrays={}
    blocks={}
    for k,d in data.items():
        msg=old.old.encode(m,d['ids'])
        z=old.old.contents(m,msg)
        blocks[k]=panel.eligible(d,z['read'])
        for arm in old.head.ARMS:
            z[arm]=audit375.old.headout(heads,arm,msg)
        assert all(np.isfinite(x).all() for x in z.values())
        arrays[k]=z
    assert start==old.state(m)
    return arrays,blocks


def opportunity(reader,d,valid):
    lm.qualify(reader,d)
    bits=lm.prediction(reader,d)
    s=probe.measure('One',d,-bits.sum(-1),valid)[0]['eligible']
    return bits,dict(measures=s,ready=probe.opportunity(s))


def preflight(out,root,cfg,f,m,heads,data,reader):
    audit375.audit(f,root)
    arrays,b=evaluate(m,heads,data)
    cfg['checks']={k:old.stamp(z) for k,z in arrays.items()}
    for k,d in data.items():
        z=arrays[k]
        ix=np.random.default_rng(3776).permutation(len(d['ids']))
        msg=old.old.encode(m,d['ids'][ix])
        again=old.old.contents(m,msg)
        for key,x in again.items():
            np.testing.assert_array_equal(x,z[key][ix],strict=True)
        print(k,'exact blocks',int(b[k].sum()),'of',len(b[k]),'child failures',
              int((d['ids']!=z['read']).any(1).sum()),flush=True)
        probe.qualify(k,d,z['read'],b[k])
    bits,cfg['opportunity']=opportunity(reader,data['One'],b['One'])
    cfg['pilot']=store(out,'pilot',dict(bits=bits),False)[0]
    print('Single-person F258 control',cfg['opportunity'],cfg['exposure'])
    obs=panel.gates(b)
    obs.update({k:(0,v) for k,v in dict(texts=1792,choices=3328,prior=4608,mechanism=4,
                                          language=2,decision=8).items()})
    cfg['observations']=observations(SPEC,obs)
    write(out/'setup.json',cfg)


def run(out,replay,cfg,f,m,heads,data,reader):
    ready=load(out/'setup.json')
    pilot=ready.pop('pilot')
    control=ready.pop('opportunity')
    checks=ready.pop('checks')
    assert ready.pop('observations') and ready==cfg
    arrays,b=evaluate(m,heads,data)
    assert checks=={k:old.stamp(z) for k,z in arrays.items()}
    for gate in load(SPEC)['input']:
        if gate['metric']=='rate':
            assert panel.gates(b)[gate['group']][0]>=gate['limit']
    bits,op=opportunity(reader,data['One'],b['One'])
    assert op==control and pilot==store(out,'pilot',dict(bits=bits),True)[0]
    raw={'pilot':pilot}
    views={}
    def save(name,x):
        raw[name]=store(out,name,x,replay)[0]
    for k,d in data.items():
        z=arrays[k]
        save(k+'-texts',d)
        save(k+'-packets',z)
        matrices=probe.shortcuts(d,z['read'])
        for arm,key in [(v,v) for v in old.head.ARMS]+[('Raw','packet'),('Content','key')]:
            matrices[arm]=probe.score(z[key],d)
        trace=dict(keep=b[k])
        if k=='One' or op['ready']:
            trace['bits']=bits if k=='One' else lm.prediction(reader,d)
            matrices['LM']=-trace['bits'].sum(-1)
        views[k]={}
        for method,sim in matrices.items():
            stats,hits=probe.measure(k,d,sim,b[k])
            views[k][method]=stats
            trace[method+'-score']=sim
            trace[method+'-hit']=hits
            h=stats['eligible']
            print(k,method,h['total'],h.get('direction'),h['paired'],flush=True)
        save(k+'-choices',trace)
    result=probe.decide(*(views[k]['Matched']['eligible'] for k in panel.SPLITS))
    return dict(setup=digest(out/'setup.json'),decision=result['decision'],result=result,views=views,raw=raw)


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,root,*args)
    replay=mode=='verify'
    s=run(out,replay,*args)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
