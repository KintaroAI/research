"""F466. Replication and within-keyword evidence have separate decisions."""
import numpy as np

from chain_score import paired, decision
from courier_score import both
import envelope_score as previous
from listener_score import bootstrap

REFS = ('JointBitSwap','RareLiteral','Rare')
GATES = {r+part:.02 for r in REFS for part in ('','New')}


def effects(prices,new):
    changes = {}
    loss = prices['JointBit'][:,:8]
    for label in REFS:
        d = prices[label][:,:8]-loss
        changes[label] = paired(d)
        changes[label+'New'] = paired(d,new)
    return bootstrap(changes,4633)


def control(prices,masks):
    result = previous.control(prices,masks)
    d = (prices['RawSwap']-prices['Raw62'])[:,:8]
    result.update(bootstrap(dict(context=paired(d,masks['new'])),4632))
    return result


def summarize(prices,masks):
    reports = {k:previous.evaluate(v,masks[k]) for k,v in prices.items()}
    evidence = effects(prices['matched'],masks['matched']['new'])
    additional = decision(evidence,GATES)
    replication = reports['ordinary']['compared']['JointBit']
    return dict(reports=reports,replicated=replication,beyond=additional,evidence=evidence,
                decision=both(replication,additional))


def checks():
    e = {k:dict(mean=.02,ci95=[.001,.03]) for k in GATES}
    assert decision(e,GATES)=='success'
    e['RareNew']['ci95'][0] = 0.
    assert decision(e,GATES)=='inconclusive'
    e['JointBitSwap']['mean'] = .019
    assert decision(e,GATES)=='negative'
    x = np.arange(32).reshape(4,8)
    a,b = paired(x,x%2==1)
    np.testing.assert_array_equal(a,[96,160])
    np.testing.assert_array_equal(b,[8,8])
