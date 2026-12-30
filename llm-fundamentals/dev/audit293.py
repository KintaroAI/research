"""Independent CPU recount from F293 packets, choices, costs and matched cue histories."""
from pathlib import Path
from hashlib import sha256
import sys
import numpy as np
from audit257 import digest,load
from audit280 import digits

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00281-subword-prefix.json'
ARMS = ('Mean','Hybrid','Pool','Synopsis')


def provenance(out,paths):
    cfg,data = load(out/'setup.json'),load(out/'verified.json')
    task = load(SPEC)
    assert digest(SPEC)==cfg['spec_sha256'] and digest(SPEC.with_suffix('.md'))==task['plan_sha256']
    assert data==load(out/'scores.json') and digest(out/'setup.json')==data['setup']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for g,a in zip(task['input']+task['control']+task['measurement'],cfg['observations'],strict=True):
        assert g['group']==a['group'] and g['metric']==a['metric'] and a['count']>=g['min_count']
        assert g['op']=='==' and g['limit']==a['value']==0
    for p,i in zip(paths,(257,258,263,280,284),strict=True):
        assert digest(p/'verified.json')==cfg[f'f{i}'] and load(p/'verified.json')==load(p/'scores.json')
    for k,v in data['raw'].items():
        assert digest(out/(k+'.npz'))==v
    return cfg,data


def checks(out,f257,f258,cache,f228,f242,cfg,result):
    from subword_pairs import prepare
    for k,x in load(f257/'verified.json')['splits'].items():
        assert digest(f257/(k+'.bin'))==x['sha']
    rows,panels = prepare(f257,cache,f228,f242)
    x = dict(np.load(out/'examples.npz'))
    for i,row in enumerate(rows):
        j = row['lo'][0][0]
        c = x['context'][i]
        np.testing.assert_array_equal(c,panels[i,:,1,j-544:j])
        np.testing.assert_array_equal(x['labels'][i],panels[i,:,:,j])
        assert x['cues'][i]==543-row['token_gap']<512
        assert np.flatnonzero(c[0]!=c[1]).tolist()==[x['cues'][i]]
    raw = np.fromfile(f257/'report.bin',dtype='<u2')
    np.testing.assert_array_equal(x['text'],np.stack([raw[i*960:i*960+576] for i in range(2048)]))
    n = (f257/'train.bin').stat().st_size//2
    rng = np.random.default_rng(2931)
    np.testing.assert_array_equal(x['starts'],rng.integers(n-575,size=131072))
    order = np.concatenate([rng.permutation(131072) for _ in range(8)]).reshape(-1,128)
    assert sha256(order).hexdigest()==cfg['order']
    i = np.arange(1,8193)
    rates = np.where(i<=256,i/256,.55+.45*np.cos(np.pi*(i-256)/7936))*.001
    initial = set()
    for k in ARMS:
        r = result['training'][k]
        initial.add(r['initial'])
        assert len(r['cache'])==64 and set(map(int,r['history']))=={0,256,1024,2048,4096,8192}
        assert digest(out/(k+'.pt'))==r['weights']
        assert digest(out/(k+'-updates.npz'))==r['updates']
        with np.load(out/(k+'-updates.npz')) as u:
            np.testing.assert_array_equal(u['order'],order)
            np.testing.assert_allclose(u['rates'],rates,rtol=1e-6,atol=0.)
            assert u['stats'].shape==(8192,2) and np.isfinite(u['stats']).all() and u['stats'].min()>0
    assert len(initial)==1
    return x


def calc(t):
    a,b,c,d = t['names'].reshape(-1,4).T
    return t['cost'].mean(1),(a>b)&(d>c),((a-b)-(c-d))*.5


def interval(v,r):
    np.testing.assert_allclose(v.mean(),r['estimate'],atol=1e-12,rtol=0)
    rng = np.random.default_rng(2931)
    # Draw in a different partition.
    samples = np.concatenate([v[rng.integers(len(v),size=(250,len(v)))].mean(1) for _ in range(20)])
    q = np.quantile(samples,[.025,.975])
    np.testing.assert_allclose(q,r['ci95'],atol=1e-12,rtol=0)
    return q[0]


def measures(out,inputs,result):
    stats = result['stats']
    raw = {k:dict(np.load(out/('results-'+k+'.npz'))) for k in stats}
    data = {k:calc(v) for k,v in raw.items()}
    full = data['Full'][1]
    for k,z in raw.items():
        rates,ok,effect = data[k]
        assert z['cost'].shape==z['pred'].shape==(2048,32) and z['names'].shape==(512,2,2)
        assert np.isfinite(z['cost']).all() and z['cost'].min()>=0 and z['pred'].max()<10000
        assert z['names'].max()<=0 and np.isfinite(z['names']).all()
        v = stats[k]
        acc = (z['pred']==inputs['text'][:,-32:]).mean()
        assert v['median']==np.median(effect) and v['accuracy']==acc and v['paired']==ok.sum()
        assert v['retained']==(full&ok).sum() and v['first']==z['cost'][:,0].mean()
        assert abs(v['bits']-rates.mean())<1e-12
        assert v['by_group']==[ok[:128].sum(),ok[128:256].sum(),ok[256:].sum()]
    assert not data['Tail'][1].any() and not data['Tail'][2].any()
    gap = data['Tail'][0].mean()-data['Full'][0].mean()
    qualified = gap>0 and full.sum()>=256
    assert result['qualified']==qualified
    for k in ARMS:
        size = 96 if k=='Hybrid' else 1024
        with np.load(out/(k+'.npz')) as f:
            for key,n in [('text',2048),('names',1024)]:
                w = f[key]
                assert w.shape==(n*8,size) and w.dtype==np.uint8
                if k=='Hybrid':
                    assert digits(w,k).max()<=3
                else:
                    y = w.view('<f2').reshape(-1,256).astype('f8')
                    assert abs(np.linalg.norm(y,axis=1)-1).max()<.001
            assert f['text'].nbytes//2048+56==stats[k]['bytes']
            block = f['names'].reshape(512,2,8,size)
            changed = (block[:,0]!=block[:,1]).any(-1)
            assert np.all(np.where(changed)[1]==inputs['cues'][np.where(changed)[0]]//64)
            assert changed.sum()==stats[k]['different']
            if k in ('Mean','Hybrid'):
                cues = inputs['cues']
                expected = inputs['context'][np.arange(512),:,cues]
                got = f['restored'].reshape(512,2,512)[np.arange(512),:,cues]
                assert stats[k+'Open']['cue']==(expected==got).mean()
                assert stats[k+'Open']['cue_both']==(expected==got).all(1).sum()
        np.testing.assert_array_equal(raw[k+'Swap']['names'],raw[k]['names'][:,::-1])
        assert not data[k+'Zero'][1].any()
        savings = {}
        for ref,r in result['paired'][k].items():
            savings[ref] = interval(data[ref][0]-data[k][0],r['bits'])
            interval(data[k][1]*1.-data[ref][1],r['names'])
        ok = min(savings[t] for t in ('Tail','Recent',k+'Swap'))>0
        natural = ok and data[k][0].mean()<=data['Full'][0].mean()+gap/2
        recall = np.median(data[k][2])>0 and (data[k][1]&full).sum()*2>=full.sum()
        outcome = 'success' if natural and recall else 'negative'
        assert result['verdicts'][k]==dict(cost=natural,recall=recall,decision=outcome if qualified else 'inconclusive')
    assert result['decision']==result['verdicts']['Mean']['decision']


def audit(out,f257,f258,f263,f280,f284,cache,f228,f242):
    cfg,result = provenance(out,(f257,f258,f263,f280,f284))
    x = checks(out,f257,f258,cache,f228,f242,cfg,result)
    measures(out,x,result)
    print('F293 CPU recount passed',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    audit(*map(Path,sys.argv[1:]))
