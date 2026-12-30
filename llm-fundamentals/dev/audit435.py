"""Recount F435 using saved open predictions without loading a model."""
from pathlib import Path
import sys
import numpy as np
from audit257 import digest,load


def recount(path,row,idx,rate):
    trace = path.with_name(path.stem+'-train.npz')
    log = np.load(trace)
    assert digest(path)==row['raw'] and digest(trace)==row['log']
    assert row['peak']==log['peak'] and row['seconds']==log['seconds']
    np.testing.assert_array_equal(log['indices'],idx)
    np.testing.assert_allclose(log['rate'],rate,atol=1.e-12)
    np.testing.assert_array_equal(log['validation'],row['validation'])
    assert log['steps'].shape==(16384,2) and np.isfinite(log['steps']).all()
    assert log['validation'].shape==(5,2) and np.all(log['validation'][1:]<[4,6])
    assert row['states']==[digest(path.with_name(path.stem+f'-{i}.pt')) for i in (512,2048,8192,16384)]
    raw = dict(np.load(path))
    data = {}
    for case in ['all','Base','Lead4096','Gap4096','Lead16384','Gap16384']:
        s = raw[case+'_scores']
        n = 512 if case=='all' else 128
        assert s.shape==(n,2,2) and np.isfinite(s).all()
        ok = np.min(s[:,[0,1],[0,1]]-s[:,[0,1],[1,0]],1)>0
        data[case] = ok.astype(int)
        assert ok.sum()==row[case]
        if 'Learned' in path.name:
            lo = raw[case+'_slots'].astype('i8')*8
            cue = raw[case+'_cue'][:,None,None,None,None]
            hit = ((lo<=cue)&(cue<lo+8)).any(-1)
            assert np.array_equal(hit,raw[case+'_hit'])
            assert row['opened'][case]==hit.reshape(2*n,16).any(1).sum()
    assert raw['1024'].shape==(64,1024) and raw['4096'].shape==(16,4096)
    for k,arr in [('short',raw['1024']),('long',raw['4096']),('tail',raw['4096'][:,3072:])]:
        assert np.isfinite(arr).all()
        np.testing.assert_allclose(arr.mean(),row[k])
        data[k] = -arr.mean(1)
    return data


def judge(first,last,result):
    for name in first:
        delta = last[name]-first[name]
        vals = np.random.default_rng(4352).choice(delta,(5000,len(delta))).mean(-1)
        np.testing.assert_allclose([delta.mean(),*np.percentile(vals,[2.5,97.5])],result['change'][name])
    def passed(check,lo):
        return ('success' if lo>0 else 'inconclusive') if check else 'negative'
    stable = (last['Lead4096'].sum()>=.8*last['Base'].sum()
              and last['all'].sum()>=.9*first['all'].sum()
              and first['short'].mean()-last['short'].mean()<=.03)
    gap = last['Gap4096'].sum()>=max(32,first['Gap4096'].sum()+10)
    assert passed(gap and stable,result['change']['Gap4096'][1])==result['gap']
    local = (last['Lead4096'].sum()-first['Lead4096'].sum()>=10
             and last['tail'].mean()-first['tail'].mean()>=.02)
    bound = min(result['change'][k][1] for k in ['Lead4096','tail'])
    assert passed(local,bound)==result['local']


def main(out,corpus,*args):
    report = load(out/'verified.json')
    assert report==load(out/'scores.json') and report['setup']==digest(out/'setup.json')
    for folder,key in zip(args,['f415','f423','f420','f431','f433'],strict=True):
        assert load(out/'setup.json')[key]==digest(folder/'verified.json')
    n = load(corpus/'verified.json')['splits']['train']['tokens']
    idx = np.random.default_rng(4351).permutation((n-1)//4096)[:16384]
    rate = np.r_[np.linspace(0,1,257)[1:],np.ones(13056),np.linspace(1,.01,3073)[1:]]*.00005
    for kind in ('Dense','Learned'):
        records = []
        for length in ('Short','Long'):
            arm = kind+length
            records.append(recount(out/(arm+'.npz'),report[arm],idx,rate))
        judge(*records,report[kind])
    print('CPU agrees on 65,536 updates, checkpoints, openings, scores and all paired outcomes.')


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
