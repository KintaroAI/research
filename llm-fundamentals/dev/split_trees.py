"""F00076. Divide a fixed suffix-memory allowance when the input detector fires."""
import argparse
import json
from pathlib import Path

import numpy as np

import branch_value as rank
import packed_branches as pack
import persistent_change as detector
import identical_endings as passages
from packed_branches import pc, BUDGET
from branch_value import mt, st

HALF=(BUDGET-8)//2
PAIRS=('Detected','Exact')
TREES=('Pooled','Detected1','Detected2','Exact1','Exact2')


def save(path,value,verify):
    if verify:
        assert path.read_bytes()==value,path
    else:
        path.write_bytes(value)


def data_json(obj):
    return (json.dumps(obj,indent=2,allow_nan=False)+'\n').encode()


def crossing(train,folder,ref):
    alarm=detector.Alarm('All')
    assert ref['passed']['All'] and ref['script']==mt.digest(Path(detector.__file__).read_bytes())
    batches,_=detector.bc.f60.batches(train,None)
    rows=detector.combine(batches,'ordered','SG')
    original=ref['stages']['ordered']['cases']['SG']
    assert mt.digest(rows.tobytes())==original['chain']
    observed=[]
    for row in rows:
        observed.append(detector.bc.scores(alarm.observe(row)))
        if alarm.first:
            break
    assert alarm.first and alarm.first==original['All']['first']
    with np.load(folder/'scores.npz') as z:
        np.testing.assert_array_equal(np.asarray(observed),z['ordered-SG-scores'][:alarm.first])
    # G's first row includes targets 1..128. Histories need positions 0..7.
    return dict(row=alarm.first,late=alarm.first-len(batches['S']),
                added=128*(alarm.first-len(batches['S']))-7)


def compress(rows,budget):
    tree=st.Tree()
    tree.train(rows)
    scores=rank.score_training(tree)
    order=np.argsort(-np.concatenate([scores[i] for i in range(1,9)]),kind='stable')
    mask,details=pack.prefix(tree,order,budget)
    blob=pc.pack(tree,mask)
    pc.validate(blob)
    assert len(blob)==details['spent']<=budget
    return blob, dict(**details,rows=len(rows),digest=mt.digest(blob))


def make_trees(train,cut):
    s,g=[st.samples(train[k]) for k in 'SG']
    assert len(s)==len(g)==mt.TRAIN-8 and 0<cut<len(g)
    pooled=np.concatenate([s,g])
    for name,rows in zip(TREES,(pooled,pooled[:len(s)+cut],g[cut:],s,g),strict=True):
        yield name,compress(rows,BUDGET if name=='Pooled' else HALF)


def memory(info):
    used={'Pooled':info['Pooled']['spent']}
    for name in PAIRS:
        a,b=info[name+'1'],info[name+'2']
        assert a['rows']+b['rows']==info['Pooled']['rows']
        used[name]=a['spent']+b['spent']+8
    assert max(used.values())<=BUDGET
    return used


def scores(loss):
    result=dict(loss)
    for arm in PAIRS:
        costs=np.column_stack([loss[arm+'1'],loss[arm+'2']])
        prior=passages.filter25.filter_prior(costs)
        result[arm+'Prior']=prior
        result[arm+'Equal']=passages.filter25.mix_loss(costs,.5)
        result[arm]=passages.filter25.mix_loss(costs,prior)
    return result


def group_cost(values,ids,label,intact,keys):
    out={}
    for j,k in enumerate('SG'):
        take=(label==j)&intact&np.isin(ids,keys)
        group=np.searchsorted(keys,ids[take])
        reps=np.bincount(group,minlength=len(keys))
        assert len(keys)>0 and (reps>0).all()
        out[k]={name:float((np.bincount(group,weights=x[take])/reps).mean())
                for name,x in values.items()}
    out['mean']={name:.5*(out['S'][name]+out['G'][name]) for name in values}
    return out


def decision(groups):
    delta={k:row['Pooled']-row['Detected'] for k,row in groups.items()}
    return dict(gains=delta,passed=delta['all']>=.02 and min(delta['S'],delta['G'])>=-.02)


def check_case(probe,images,training,width,first,reference):
    raw,source=passages.stream(probe,width,first)
    assert mt.digest(raw)==reference['raw']
    rows=st.samples(raw)
    loss={k:pc.predict(blob,rows,batch=1024)[0] for k,blob in images.items()}
    values=scores(loss)
    # The model has already forecast the stream. Labels enter only for reporting.
    labels=source[8:]
    age=passages.filter25.ages(source)[8:]
    after=np.arange(8,len(raw))>=width
    masks={'all':np.ones(len(rows),bool),'S':labels==0,'G':labels==1,
           'first8':after&(age<8),'later':after&(age>=8)}
    groups={key:{col:float(v[mask].mean()) for col,v in values.items()} for key,mask in masks.items()}
    ids=passages.overlap.code(rows,8)
    intact=age>=8
    common=np.intersect1d(ids[intact & (labels==0)],ids[intact & (labels==1)])
    conflict=passages.histories(training,common)['conflict']
    assert len(common)==reference['matched'] and len(conflict)==reference['conflict']['histories']
    assert width!=256 or len(conflict)==283
    matches=group_cost(values,ids,labels,intact,conflict)
    result=dict(raw=reference['raw'],groups=groups,conflicts=matches,count=len(conflict),
                lengths={k:int(mask.sum()) for k,mask in masks.items()},decision=decision(groups))
    return result,values


def experiment(a):
    verify=a.action=='verify'
    if not verify:
        a.out.mkdir(exist_ok=True,parents=True)
        if any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
    train,probe,data=mt.corpora()
    alarm=(a.alarm/'summary.json').read_bytes()
    ref=json.loads(alarm)
    assert ref['data']==data
    split=crossing(train,a.alarm,ref)
    print('Training boundary',split,flush=True)
    info,images={},{}
    for name,(blob,stats) in make_trees(train,split['added']):
        print(name,stats['spent'],'bytes',stats['rows'],'observations',flush=True)
        if name=='Pooled':
            assert blob==(a.pool/'retained.bin').read_bytes()
        images[name]=blob
        info[name]=stats
        save(a.out/(name+'.bin'),blob,verify)
    costs=memory(info)
    reference=(a.tests/'summary.json').read_bytes()
    tests=json.loads(reference)['arms']['20000']
    training=passages.training_codes(train)
    report=dict(script=mt.digest(Path(__file__).read_bytes()),data=data,alarm=mt.digest(alarm),
                tests=mt.digest(reference),budget=BUDGET,bytes=costs,split=split,trees=info,cases={})
    for width in (256,32):
        if width==32 and not report['passed']:
            break
        for first in 'SG':
            key=f'{width}-{first}'
            result,values=check_case(probe,images,training,width,first,tests[key])
            path=a.out/(key+'.npz')
            if verify:
                with np.load(path) as z:
                    assert set(z.files)==set(values)
                    for tag,arr in values.items():
                        np.testing.assert_array_equal(z[tag],arr)
            else:
                np.savez_compressed(path,**values)
            report['cases'][key]=result
            print(key,result['decision'],flush=True)
        passed=all(report['cases'][f'{width}-{k}']['decision']['passed'] for k in 'SG')
        report['passed' if width==256 else 'short']=passed
    save(a.out/'summary.json',data_json(report),verify)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','audit','page'])
    for key in ('pool','tests','alarm','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='audit':
        from check_split_trees import audit
        audit(args.out)
    elif args.action=='page':
        from split_trees_page import render
        render(args.out)
    else:
        experiment(args)
