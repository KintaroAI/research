"""F414. Repeat F386 retrieval and F408 exact-payload reading after packing the index."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,bind,digest,load,observations,write
from subword_countwords import store
import subword_payload as prev
import indexbits_probe as task

SPEC=HERE.parent/'tasks/00402-subword-indexbits.json'
MODULES=sorted(set(prev.MODULES)|{'subword_indexbits','indexbits_probe','test_subword_indexbits','audit414'})
index=prev.confirm.width.index
eq=np.testing.assert_array_equal


def search(trace,banks,arm,count):
    packed=[]
    paths=[]
    bits=task.ARMS[arm]
    for j,bank in enumerate(banks):
        nodes=trace['summary'][j]
        payload=task.encode(np.vstack((trace['keys'][bank],nodes)),bits)
        packed.append(payload)
        data=task.decode(payload,bits)
        keys=data[:len(bank)]
        layout=(trace['layout'][j],data[len(bank):])
        q=trace['q'][3840*j:3840*j+count]
        path,leaf,rank=index.search(layout,keys,q,64)
        paths.append((path,leaf,rank,bank[rank[:,:2]]))
        if arm=='Full':
            eq(rank,trace['tree'][j,:count])
            eq(path,trace['W64-path'][j,:count])
            eq(leaf,trace['W64-leaf'][j,:count])
            if count==32 and j==0:
                full=index.search(layout,keys,q[:16],8192)[2]
                eq(full,index.scan(keys,q[:16]))
    out={arm+k:np.vstack(a) for k,a in zip(('Path','Leaf','Top','IDs'),zip(*paths,strict=True),strict=True)}
    return np.stack(packed),out


def read(lm,records,q,y,ids,a,rules):
    choices=prev.decide(lm,records,q,ids,a['reference'],rules)
    selected=ids[np.arange(len(q)),choices['rank']]
    price=prev.predict(lm,records[selected],q,y)
    combined,_=prev.task.mix(a['suffix'],price,choices['accepted'],'Soft')
    return choices,dict(Winner=selected,Price=price,Mix=combined,Accept=choices['accepted'],
                        Observed=choices['observed'],Rank=choices['rank'])


@torch.no_grad()
def main(mode,out,root):
    torch.set_float32_matmul_precision('highest')
    old,f,_,lm,_,_,records,banks,a,exact,original,rules,q,y=prev.inputs(root)
    src=root/'exp_00408/001_payload'
    s=load(src/'setup.json')
    r=load(src/'verified.json')
    assert s.pop('observations') and s==old
    assert r==load(src/'scores.json') and digest(src/'setup.json')==r['setup']
    for name,h in r['raw'].items():assert digest(src/(name+'.npz'))==h
    cfg=bind(f,SPEC,MODULES)
    cfg.update(f386=old['f386'],reader=old['reader'],f408=digest(src/'verified.json'))
    with np.load(root/'exp_00386/001_confirm/trace.npz') as z:
        trace={k:z[k] for k in ('summary','layout','q','keys','tree','W64-path','W64-leaf')}
    assert trace['layout'].dtype==np.int32 and banks.shape==(2,24576)
    for row in trace['layout']:eq(np.sort(row.ravel()),np.arange(24576))
    pilot=mode=='preflight'
    setup=out/'setup.json'
    out.mkdir(exist_ok=True,parents=True)
    if pilot:
        from test_subword_indexbits import Controls
        c=Controls()
        c.test_bins()
        c.test_ties()
        c.test_thresholds()
    else:
        saved=load(setup)
        assert saved.pop('observations') and saved==cfg
    count=32 if pilot else 3840
    ix=np.r_[0:count,3840:3840+count]
    reads={k:a[k][ix] for k in ('reference','order','suffix')}
    payload=dict(layout=trace['layout'],banks=banks)
    prices={}
    sizes=[round(b['average']*24576) for b in r['storage']['banks']]
    for arm in (['Full'] if pilot else task.ARMS):
        packet,route=search(trace,banks,arm,count)
        payload[arm]=packet
        reads.update(route)
        choices,cost=read(lm,records,q[ix],y[ix],route[arm+'IDs'],reads,rules)
        reads.update({arm+k:v for k,v in cost.items()})
        indexbytes=packet[0].nbytes+trace['layout'][0].nbytes
        prices[arm]=dict(index=indexbytes,payload=sizes,total=[v+indexbytes for v in sizes])
        if arm=='Full':
            for k,v in choices.items():eq(exact[k][ix],v)
            eq(original[ix],cost['Price'])
            with np.load(src/'reads.npz') as z:
                eq(z['candidates'][ix],route['FullIDs'])
                eq(prev.task.mix(z['suffix'][ix],z['Exact'][ix],z['ExactAccept'][ix],'Soft')[0],cost['Mix'])
        print(arm,'replayed',len(ix),flush=True)
    assert prev.previous.ref.old.frozen((lm,))[0]==old['reader']
    if pilot:
        counts=dict(sources=2,banks=banks.size,full=len(ix),pack=2,exhaustive=16,tie=2,thresholds=8)
        cfg['observations']=observations(SPEC,{k:(0,v) for k,v in counts.items()})
        return write(setup,cfg)
    reads.update(present=a['present'],missing=a['missing'],query=trace['q'])
    verify=mode=='verify'
    raw={name:store(out,name,data,verify)[0] for name,data in [('index',payload),('reads',reads)]}
    result=task.evaluate(reads,prices)
    result.update(setup=digest(setup),raw=raw)
    if verify:assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print(result['tests'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
