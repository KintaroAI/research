"""F463. Storage and learned-writer criteria are separate paired comparisons."""
import numpy as np

from chain_score import decision, paired
from courier_score import both
from envelope_wire import HARD
from listener_score import bootstrap

MESSAGES = (*HARD,'Soft')
REFERENCES = ('Raw14','Raw16','RareLiteral','Rare','Tail')
REQUIRE = dict.fromkeys((*REFERENCES,'displace'),.02)|dict(early=.20,early_swap=.20)
LEARNED = dict(MeanBit=.02,Random=.02)
RAW = dict(Raw16=.10,TailGap=0.,Early=.20,EarlySwap=.20)


def groups(rows,letters,freq):
    assert rows.shape[1]==86
    y = rows[:,62:70]
    def contains(source):
        return (source[:,None,:]==y[:,:,None]).any(2)
    seen = np.tril(y[:,:,None]==y[:,None,:],-1).any(2)
    eligible = ~(seen|contains(np.roll(rows[:,:48],len(rows)//2,axis=0)))
    early = eligible&contains(rows[:,:32])&~contains(rows[:,32:62])&letters[y]&(freq[y]<=400000)
    return dict(early=early,new=eligible&~contains(rows[:,:62]))


def control(costs,groups):
    early = groups['early']
    x = {k:v[:,:8] for k,v in costs.items()}
    raw = bootstrap(dict(
        Raw16=paired(x['Raw16']-x['Raw62']),
        TailGap=paired(x['Raw14']-x['Raw16']),
        Early=paired(x['Raw16']-x['Raw62'],early),
        EarlySwap=paired(x['RawSwap']-x['Raw62'],early)),4632)
    assert decision(raw,RAW)=='success',raw
    return raw


def traffic(code):
    assert np.all(np.abs(code)==1) and code.shape[1]==28
    occupancy = (code==1).mean(0)
    changes = np.sum(code!=np.roll(code,len(code)//2,axis=0),axis=1)
    return dict(distinct=len(np.unique(code,axis=0)),constant=int(((occupancy==0)|(occupancy==1)).sum()),
                frequency=occupancy.tolist(),mean_change=float(changes.mean()),same=int((changes==0).sum()))


def evaluate(costs,masks):
    x = {k:v[:,:8] for k,v in costs.items()}
    early,new = masks['early'],masks['new']
    report = {k:dict(bits=float(v.mean()),first=float(v[:,0].mean()),
                     early=float(v[early].mean()),new=float(v[new].mean()),
                     delayed=float(costs[k][:,8:].mean())) for k,v in x.items()}
    pairs = {}
    for k in MESSAGES:
        for ref in (*REFERENCES,'MeanBit','Random','Huffman','Raw62','Soft'):
            pairs[k,ref] = paired(x[ref]-x[k])
        pairs[k,'displace'] = paired(x[k+'Swap']-x[k])
        pairs[k,'early'] = paired(x['Raw16']-x[k],early)
        pairs[k,'early_swap'] = paired(x[k+'Swap']-x[k],early)
        pairs[k,'new'] = paired(x['Raw16']-x[k],new)
        pairs[k,'delayed'] = paired((costs['Raw16']-costs[k])[:,8:])
    effects = {k:{} for k in MESSAGES}
    for (k,label),v in bootstrap(pairs,4633).items():
        effects[k][label] = v
    verdicts = {k:decision(v,REQUIRE) for k,v in effects.items()}
    return dict(summary=report,effects=effects,compared=verdicts,
                learned=decision(effects['JointBit'],LEARNED))


def combined(reports):
    a,b = reports['base'],reports['other']
    result = {k:both(a['compared'][k],b['compared'][k]) for k in MESSAGES}
    return dict(compared=result,decision=result['JointBit'],learned=both(a['learned'],b['learned']))


def checks():
    vals = {k:dict(mean=v,ci95=[.0001,1.]) for k,v in REQUIRE.items()}
    assert decision(vals,REQUIRE)=='success'
    vals['Tail']['ci95'][0] = 0.
    assert decision(vals,REQUIRE)=='inconclusive'
    vals['early_swap']['mean'] = .19
    assert decision(vals,REQUIRE)=='negative'
    seq = np.arange(8).reshape(4,2)
    np.testing.assert_array_equal(paired(seq)[0],[10,18])
