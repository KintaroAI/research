"""F382. Frozen Paired memories for two independent, open, hidden-word lookups."""
from pathlib import Path
import sys

import numpy as np
import torch

import alias_schedule as design
import alias_lookup as probe
import alias_stats as stats
import subword_actions as prior
import subword_homographs as reader
from subword_common import HERE,bind,load,digest,write,fingerprint,observations
from subword_countwords import store

SPEC=HERE.parent/'tasks/00370-subword-alias.json'
PIN='97fa5f886443466dcc1d1997b13c86095ea007bb708d188868f584592736641a'
MODULES=sorted(set(reader.MODULES+['subword_alias','alias_schedule','alias_lookup','alias_stats',
                                    'test_subword_alias','audit382']))
eq=np.testing.assert_array_equal
NAMES=prior.panel.NAMES


def stamp(fields):
    return {k:fingerprint(x) for k,x in fields.items()}


def inputs(root):
    f=root/'exp_00358/001_actions'
    assert digest(f/'verified.json')==PIN
    s=load(f/'verified.json')
    assert s==load(f/'scores.json') and s['setup']==digest(f/'setup.json')
    before,p,_,_,a=prior.inputs(f,root)
    cfg=load(f/'setup.json')
    assert cfg.pop('observations') and before==cfg
    eq(a['terms'],prior.panel.banks())
    assert len({r['doc'] for r in load(f/'rows.json')})==3072
    blocks=[]
    for i,k in enumerate(NAMES):
        natural,neutral,_=prior.panel.render(a,i)
        path=f/(k+'-inputs.npz')
        assert digest(path)==s['raw'][k+'-inputs']
        with np.load(path) as z:
            eq(z['ids'][:1536],natural,strict=True)
            eq(z['ids'][-1536:],neutral,strict=True)
        pos=np.repeat(prior.panel.POS,64)
        eq(natural[np.arange(1536),pos],np.tile(a['markers'][i],24))
        expected=natural.copy()
        expected[np.arange(1536),pos]=a['neutral'][i]
        eq(expected,neutral)
        extra=np.argwhere(np.isin(neutral,a['markers'][i]))
        if i:
            eq(extra,[[499,10]])
            assert a['terms'][i,499%64]=='hot' and neutral[499,10]==a['markers'][i,499%64]
        else:
            assert len(extra)==0
        strict=neutral.copy()
        strict[np.isin(neutral,a['markers'][i])]=a['neutral'][i]
        assert not np.isin(strict,a['markers'][i]).any()
        assert len(set(map(bytes,strict)))==1536
        blocks.append((natural,strict))
    order,indices=design.schedule(),design.evidence()
    design.qualify(order)
    cfg=bind(p[257],SPEC,MODULES)
    cfg.update(f358=PIN,schedule=stamp(order),evidence=stamp(indices))
    return cfg,p,f,order,indices,blocks


@torch.no_grad()
def materialize(p,f,blocks):
    saved=load(f/'verified.json')
    data,reads=[],{}
    for i,(native,masked) in enumerate(blocks):
        cube=lambda x:x.reshape(24,64,-1)
        title=NAMES[i]
        arrays=dict(masked=cube(masked),visible_ids=cube(native))
        for arm in prior.ARMS:
            m=prior.old.reopen(p,arm)
            before=prior.old.base.state(m)
            raw,key,wire=reader.send(m,np.vstack((native,masked)))
            read=prior.old.base.reader.receive(m.tree,wire,16,1)[1]
            assert prior.old.base.state(m)==before
            row=title+'-'+arm
            ref=f/(row+'.npz')
            assert digest(ref)==saved['raw'][row]
            keep=np.arange(1536)!=(499 if i else -1)
            with np.load(ref) as z:
                for k,v in (('raw',raw),('key',key)):
                    x=z[k]
                    eq(x[:1536],v[:1536],strict=True)
                    eq(x[-1536:][keep],v[1536:][keep],strict=True)
                eq(z['read'][:1536],read[:1536],strict=True)
            arrays[arm+'-key']=cube(key[1536:])
            arrays[arm+'-raw']=cube(raw[1536:])
            arrays[arm+'-read']=cube(read[1536:])
            if arm=='Paired':
                arrays['visible']=cube(key[:1536])
                arrays['Paired-message']=arrays.pop('Paired-raw')
                table=m.tree.base.table.weight.detach().cpu().numpy()
                arrays['table']=cube(table[masked].mean(1,dtype=float))
            recovered=(read[1536:]==masked).all(1).reshape(24,2,8,4)
            reads[row]=(float(recovered.mean()),1536)
            reads[row+'-worst']=(float(recovered.mean((0,1,3)).min()),192)
            print(title,arm,reads[row],reads[row+'-worst'],flush=True)
        assert all(np.isfinite(x).all() for x in arrays.values())
        data.append(arrays)
    return data,reads


def preflight(out,cfg,p,f,order,indices,blocks):
    probe.controls(order)
    stats.controls(order,indices)
    data,reads=materialize(p,f,blocks)
    cfg['checks']=[stamp(a) for a in data]
    reads.update({k:(0,v) for k,v in dict(contexts=3072,splits=768,prior=6,mechanism=4,decision=8).items()})
    cfg['observations']=observations(SPEC,reads)
    write(out/'setup.json',cfg)


def run(out,replay,cfg,p,f,order,indices,blocks):
    older=load(out/'setup.json')
    checks=older.pop('checks')
    assert older.pop('observations') and older==cfg
    data,reads=materialize(p,f,blocks)
    assert [stamp(a) for a in data]==checks
    for g in load(SPEC)['input']:
        if g['metric']=='rate':
            assert reads[g['group']][0]>=g['limit']
    raw={}
    def save(k,d):
        raw[k]=store(out,k,d,replay)[0]
    save('schedule',order)
    save('evidence',indices)
    for name,x in zip(NAMES,data):
        save(name,x)
    views={}
    for size in probe.SIZES:
        v,tr=probe.lookup(order,data,size)
        label=str(size)
        views[label]=v
        save('lookup-'+label,tr)
        if size==4:
            summary,stats_data=stats.analyze(order,tr,indices)
            save('sensitivity',stats_data)
        print(label,{k:round(w['all']['joint'],5) for k,w in v.items()},flush=True)
    result=stats.verdict(views['4']['Paired']['all'],summary)
    return dict(setup=digest(out/'setup.json'),raw=raw,views=views,sensitivity=summary,
                result=result,decision=result['decision'])


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    args=inputs(root)
    if mode=='preflight':
        return preflight(out,*args)
    replay=mode=='verify'
    s=run(out,replay,*args)
    if replay:
        assert s==load(out/'scores.json')
    write(out/('verified.json' if replay else 'scores.json'),s)
    print(s['result'],s['sensitivity'],'peak reserved',torch.cuda.max_memory_reserved())


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
