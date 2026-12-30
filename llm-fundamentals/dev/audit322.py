"""F322. CPU recount of complete phrases, donated packets and paired contrasts."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest, load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00310-subword-backread.json'
MODELS = ('Old','Eight','Dual')
N = 16384


def bindings(out,f257,f259,f311,f314,f320):
    cfg,result = load(out/'setup.json'),load(out/'verified.json')
    assert result==load(out/'scores.json') and digest(out/'setup.json')==result['setup']
    assert cfg['replayed'] is True
    assert '3090' in cfg['device'] and cfg['device']==load(f259/'setup.json')['device']
    task = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and task['plan_sha256']==digest(SPEC.with_suffix('.md'))
    rules = task['input']+task['control']+task['measurement']
    for rule,row in zip(rules,cfg['observations'],strict=True):
        assert (rule['group'],rule['metric'])==(row['group'],row['metric'])
        assert rule['op']=='==' and rule['limit']==row['value'] and row['count']>=rule['min_count']
    assert {'subword_backread','audit322'}<=cfg['code'].keys()
    for module,h in cfg['code'].items():
        assert digest(HERE/(module+'.py'))==h
    archives = dict(f257=f257,f259=f259,f311=f311,f314=f314,f320=f320)
    arms = dict(f259='Mean',f314='Eight',f320='Dual')
    for name,path in archives.items():
        assert cfg[name]==digest(path/'verified.json')
        prior = load(path/'verified.json')
        assert prior==load(path/'scores.json') and prior['setup']==digest(path/'setup.json')
        source = load(path/'setup.json')
        for key in archives.keys()&source.keys():
            assert source[key]==cfg[key]
        if name in arms:
            arm = arms[name]
            for item,suffix in [('raw','.npz'),('weights','.pt')]:
                assert prior['updates'][arm][item]==digest(path/(arm+suffix))
        elif name=='f311':
            assert prior['decision']=='success' and prior['raw']['membership']==digest(path/'membership.npz')
        else:
            assert prior['decision']=='success'
            for split,record in prior['splits'].items():
                assert digest(path/(split+'.bin'))==record['sha']
    assert set(result['raw'])==set(MODELS)
    for name,h in result['raw'].items():
        assert digest(out/(name+'.npz'))==h
    return result


def panel(f257,f259,f311):
    text = np.fromfile(f257/'report.bin',dtype='<u2')
    assert text.size==load(f257/'verified.json')['splits']['report']['tokens']
    ids = np.lib.stride_tricks.sliding_window_view(text,8)[:120*N:120]
    with np.load(f259/'Mean.npz',allow_pickle=False) as old:
        np.testing.assert_array_equal(ids,old['ids'])
        wire,pred = old['wire'],old['pred'][:2]
    with np.load(f311/'membership.npz',allow_pickle=False) as saved:
        seen = saved['windows']
    assert seen.dtype==bool and seen.shape==(N,) and (~seen).sum()==8747
    hit = ids[~seen]==pred[0,~seen]
    record = load(f311/'verified.json')['phrases']['Mean']['absent']
    assert record==dict(n=len(hit),tokens=hit.size,correct=int(hit.sum()),exact=int(hit.all(1).sum()))
    assert record['exact']==8477
    return ids,wire,pred,seen


def score(ids,reference,answer,donated,seen):
    """Keep repeated windows at their original positions and track whole-phrase flips."""
    old = np.count_nonzero(reference!=ids,axis=1)==0
    correct = np.count_nonzero(answer==ids,axis=1)
    exact = correct==ids.shape[1]
    other = np.count_nonzero(donated==ids,axis=1)
    same = np.count_nonzero(answer==reference,axis=1)
    def tally(ix):
        _,fixed,damaged,kept = np.bincount(2*old[ix]+exact[ix],minlength=4).tolist()
        return dict(n=len(ix),tokens=int(correct[ix].sum()),exact=kept+fixed,
                    donor=int(other[ix].sum()),agreement=int(same[ix].sum()),
                    fixed=fixed,damaged=damaged)
    groups = dict(all=np.arange(len(ids)),absent=np.flatnonzero(~seen),present=np.flatnonzero(seen))
    return {k:tally(ix) for k,ix in groups.items()},exact[~seen]


def readback(out,writer,ids,wire,pred,seen):
    with np.load(out/(writer+'.npz'),allow_pickle=False) as raw:
        payload = raw['wire']
        assert payload.shape==(N,1024) and payload.dtype==np.uint8
        v = np.ascontiguousarray(payload).view('<f2').reshape(-1,256).astype(float)
        np.testing.assert_allclose((v*v).sum(1),1,atol=.002,rtol=0)
        if writer=='Old':
            np.testing.assert_array_equal(payload,wire)
            np.testing.assert_array_equal(raw['Old'],pred[0])
            np.testing.assert_array_equal(raw['Old_donor'],pred[1])
        views,hits = {},{}
        partner = np.r_[N//2:N,:N//2]
        # A reader operating on bytes alone must give the same answer to duplicate packets.
        packets = np.ascontiguousarray(payload).view('V1024').ravel()
        _,first,group = np.unique(packets,return_index=True,return_inverse=True)
        for reader in MODELS:
            answer,donor = raw[reader],raw[reader+'_donor']
            for item in (answer,donor):
                assert item.shape==(N,8) and item.dtype==np.uint16 and item.max()<10000
            np.testing.assert_array_equal(donor,answer[partner])
            np.testing.assert_array_equal(answer,answer[first[group]])
            views[reader],hits[reader] = score(ids,pred[0],answer,donor,seen)
    return views,hits


def paired(hits):
    """Resample once per paired row. Compute quantiles on signed integer totals."""
    keys = ('Old','Eight')
    delta = {k:hits['Dual'].astype(np.int8)-hits[k] for k in keys}
    n = len(hits['Dual'])
    rng = np.random.default_rng(3221)
    draws = {k:np.empty(5000,dtype=np.int32) for k in keys}
    for offset in range(0,5000,100):
        ix = rng.integers(n,size=(100,n),dtype=np.int32)
        for k in keys:
            draws[k][offset:offset+100] = delta[k][ix].sum(1)
    return {k:dict(estimate=float(delta[k].sum()/n),
                   ci95=(np.percentile(draws[k],[2.5,97.5])/n).tolist()) for k in keys}


def decide(row,contrasts):
    ok = (10*row['exact']>=9*row['n'] and
          10*(row['tokens']-row['donor'])>=3*8*row['n'] and
          contrasts['Old']['ci95'][0]>-.05 and contrasts['Eight']['ci95'][0]>.50)
    return 'success' if ok else 'negative'


def main(out,f257,f259,f311,f314,f320):
    result = bindings(out,f257,f259,f311,f314,f320)
    data = panel(f257,f259,f311)
    views = {}
    for writer in MODELS:
        views[writer],hits = readback(out,writer,*data)
        if writer=='Old':
            contrasts = paired(hits)
    assert views==result['views'] and contrasts.keys()==result['contrasts'].keys()
    for key,expected in contrasts.items():
        saved = result['contrasts'][key]
        assert expected.keys()==saved.keys()
        for k,v in expected.items():
            assert np.shape(saved[k])==np.shape(v)
            np.testing.assert_allclose(saved[k],v,rtol=0,atol=1e-12,equal_nan=False)
    row = views['Old']['Dual']['absent']
    assert result['decision']==decide(row,contrasts)
    print('F322 CPU recount passed',result['decision'],'archived absent',row,contrasts)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(*map(Path,sys.argv[1:]))
