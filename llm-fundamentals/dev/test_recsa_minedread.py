"""F523 setup checks. Include a full fabricated panel so the analysis runs before permission."""
import numpy as np
from recsa_minedread_metrics import LOCATORS,SEARCH,CASES,gate,matched,summary
import test_recsa_transferage as prior


def fixtures():
    prior.fixtures()
    intervals = [[10,1,14],[20,1,31]]
    assert gate(intervals,266,243,270,True)=='success'
    assert gate(intervals,265,243,270,True)=='negative'
    assert gate(intervals,266,242,270,True)=='negative'
    assert gate(intervals,266,243,270,False)=='unmatched'
    assert gate([[9,1,14],intervals[1]],266,243,270,True)=='negative'
    assert gate([[10,0,14],intervals[1]],266,243,270,True)=='inconclusive'
    assert matched([1000,1009,1005]) and not matched([1000,1010,1000])
    i = np.arange(384)
    truth = np.tile([123,456],(384,1))
    def solve(active):
        z = np.zeros((384,2,2))
        z[active] = np.eye(2)
        return z
    data = dict(tgt=truth,oracle=i<297,oracle_scores=solve(i<297),oracle_first=truth)
    for case in CASES:
        data[case+'_cue'] = np.full(384,16)
        data[case+'Age4_scores'] = solve(i<(295 if case=='Lead' else 0))
        data[case+'Age4_first'] = truth
        for name in LOCATORS:
            for method in SEARCH:
                p = case+name+method
                hit = (i<120) if name=='Hard' else ((i>=10)&(i<110))
                data[p+'_address'] = np.column_stack([np.where(hit,16,24),i,i])
                active = (i<270) if case=='Lead' else hit|(i==121)
                data[p+'_scores'] = solve(active)
                data[p+'_first'] = truth
                data[p+'_work'] = np.full(384,640 if method=='Scan' else 120)
    r = summary(data)
    assert all(x=='success' for x in r['decision'].values())
    row = r['Gap']['Scan']['Hard']
    assert row['used']==120 and row['other']==row['unpredicted']==1 and not row['missing']
    assert row['Base']['new']==row['Random']['add_won']==row['Base']['add_expected']==20
    assert row['Base']['same']==101 and row['Random']['lost']==0 and row['both']==384
    assert r['Gap']['Group']['Hard']['efficient']
    assert r['Lead']['Scan']['Hard']['preserved']==270


if __name__=='__main__':
    fixtures()
    print('Strict and tied cases, full paired report, retention, disjoint gains and gates passed')
