"""F353. Keep recovery checks separate from word geometry."""
import numpy as np
import word_hierarchy as tree


def design():
    rng=np.random.default_rng(3501)
    order=rng.permutation(64)
    y=np.tile(np.arange(32)//4,(5001,2))
    for bank in (y[1:,:32],y[1:,32:]):bank[:]=rng.permuted(bank,axis=1)
    return order,y


def reads(prediction,target,positions):
    assert prediction.shape==target.shape==(50688,16)
    correct=prediction==target
    assert positions.shape==(1536,)
    return dict(intact=float(correct[:1536].all(1).mean()),
                word=float(correct[np.arange(1536),positions].mean()),
                edited=float(correct[1536:].all(1).mean()),
                token=float(correct[1536:].mean()))


def average(natural,context,edited,idx):
    assert edited.shape[:2]==(64,768) and idx.shape==(64,24)
    a=natural[idx].mean(1,dtype='f8')
    b=context[idx].mean(1,dtype='f8')
    c=edited.mean(1,dtype='f8')
    return dict(Natural=tree.unit(a),Context=tree.unit(b),Matched=tree.unit(c))



def verdict(rate,gain,nearest,smallest,breadth,q99,exact):
    decision=tree.verdict(rate,gain,nearest,smallest,breadth,q99)
    decision['checks']['intact']=exact>=.95
    if exact<.95:decision['decision']='negative'
    return decision


def decide(views,kind):
    key=kind+'-Matched'
    v=views['Paired'][key]
    read=views['Paired']['reads']
    gain=v['purity']-max(views[k][key]['purity'] for k in ('Copy','Unpaired'))
    return verdict(v['purity'],gain,v['hit'],min(v['by_bank']),sum(x>.125 for x in v['by_group']),
                   v['q99'],min(read['intact'],read['edited']))


def controls():
    tree.controls()
    args=[.35,.1,.375,.25,6,.3,.95]
    assert verdict(*args)['decision']=='success'
    for i in range(len(args)):
        bad=args.copy()
        bad[i]+=.1 if i==5 else -.05
        assert verdict(*bad)['decision']==('inconclusive' if i==5 else 'negative')
