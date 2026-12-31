"""F535. Independent open-stream replay of source, score, beam, costs and confidence gates."""
from pathlib import Path
import sys
import numpy as np

import audit535_source as source
from audit257 import load,digest
from audit519_search import rebuild

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00523-recsa-naturalguard.json'
eq = np.testing.assert_array_equal


def check(out,root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    for k,v in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for i,v in cfg['files'].items():
        name = next((root/f'exp_{int(i):05d}').glob('001_*'))
        assert digest(name/'verified.json')==v==digest(name/'scores.json')
        assert digest(name/'setup.json')==load(name/'verified.json')['setup']
    assert cfg['source']==digest(out/'source.json')
    seen = {o['group']:o for o in cfg['observations']}
    for stage in ('input','control','measurement'):
        for c in load(SPEC)[stage]:
            o = seen[c['group']]
            assert o['metric']=='errors' and o['value']==0 and o['count']>=c['min_count']
    result = load(out/'scores.json')
    assert result==load(out/'verified.json')
    for k,path in [('setup','setup.json'),('raw','outputs.npz'),('logits','logits.npy')]:
        assert digest(out/path)==result[k]
    return result


def scores(out,r):
    z = np.load(out/'logits.npy',mmap_mode='r')
    assert z.dtype==np.int16 and z.shape==(512,128,2,10000)
    for i,words in enumerate(z):
        raw = (words.view('<u2').astype('<u4')<<16).view('<f4').astype(float)
        assert np.isfinite(raw).all()
        eq(raw.argmax(-1),r['first'][i])
        raw -= raw.max(2,keepdims=True)
        highest = np.log(np.exp(raw).sum(2))
        selected = raw[np.arange(128),:,r['target'][i]]
        np.testing.assert_allclose((selected-highest)/np.log(2),r['log'][i],atol=1e-11,rtol=0)


def route(index,q):
    k,levels,_ = index
    live,count = [0],0
    for groups,children in levels:
        ranked = []
        for parent in live:
            for child in children[parent]:
                items = groups[child]
                value = k[items].sum(0)
                if len(items)>1:
                    value /= max(1.e-12,np.sqrt((value*value).sum()))
                ranked.append((-float(value@q),child))
        count += len(ranked)
        live = [j for _,j in sorted(ranked)[:8]]
    return np.array([groups[n][0] for n in live]),count


def search(raw,root,x):
    with np.load(root/'exp_00441/001_locate/pairs.npz') as file:
        lab,complete = file['labels'],file['complete']
    eq(raw['target'],x[:,-128:])
    eq(raw['name'],lab[raw['target']]>0)
    assert raw['offsets'][0]==0 and raw['offsets'][-1]==len(raw['keys'])==len(raw['slots'])
    for i,text in enumerate(x):
        a,b = raw['offsets'][i:i+2]
        slots,keys = raw['slots'][a:b],raw['keys'][a:b]
        idx = np.arange(24,16384-56)
        eq(slots,idx[(lab[text[idx]]>0)&complete[text[idx+1]]])
        last = 0
        for j,now in enumerate(range(16256,16384)):
            n = int(np.count_nonzero(slots<=now-512))
            local = (slots>now-512)&(slots<=now-56)
            assert n==raw['remote'][i,j] and local.sum()==raw['near'][i,j]
            if last!=n:
                index = rebuild(keys[:n],'G',0)
                last = n
            q = raw['queries'][i,j]
            rank,cost = route(index,q)
            eq(rank,raw['rank'][i,j])
            assert cost==raw['work'][i,j]
            assert slots[rank[0]]==raw['pos'][i,j]
            assert (slots[rank[0]]<15744)==raw['active'][i,j]
            remote = float(keys[rank[0]].astype(float)@q)
            near = max(keys[local].astype(float)@q,default=-2.)
            assert abs(remote-raw['reprice'][i,j])<1e-5 and abs(near-raw['best'][i,j])<1e-5
            y = lab[text[now+1]]
            miss = y>0 and y not in lab[text[slots[:n]]]
            assert miss==raw['absent'][i,j]
            assert (y>0 and not miss and y not in lab[text[now-511:now+1]])==raw['distant'][i,j]
    margin = raw['reprice'].astype(float)-raw['best']
    eq(raw['allow'],margin>1e-5)
    eq(raw['tie'],abs(margin)<=1e-5)
    eq(raw['log'][~raw['active'],0],raw['log'][~raw['active'],1])


def recount(raw,result):
    one = np.ones((512,128))
    on = raw['logit']> -2.21875
    guard = on & ((raw['reprice'].astype(float)-raw['best'])>1e-5)
    prob = on.astype(float)
    for i,row in enumerate(prob):
        if row.any():
            row *= sum(guard[i])/sum(on[i])
    chance = {'Always':one,'Local':one*0,'Learned':on*1.,'Uniform':prob,'Guard':guard*1.}
    masks = dict(overall=one.astype(bool),names=raw['name'],other=~raw['name'],
                 absent=raw['absent'],distant=raw['distant'])
    local,used = (raw['first']==raw['target'][:,:,None]).transpose(2,0,1)
    cost = -np.diff(raw['log'],axis=2)[:,:,0]
    draws = np.random.default_rng(5351).integers(128,size=(5000,512))+np.repeat(np.arange(4)*128,128)
    def same(a,b):
        np.testing.assert_allclose(a,b,atol=1.e-11,rtol=1.e-12)
    def compare(mask,z,item):
        numerator = np.where(mask,z,0.).sum(axis=1)
        den = mask.sum(axis=1)
        means = numerator[draws].sum(1)/den[draws].sum(1)
        same(item,[z[mask].mean(),*np.percentile(means,[2.5,97.5])])
    for k,p in chance.items():
        asks = on if k in ('Guard','Uniform') else p.astype(bool)
        bill = result['costs'][k]
        assert bill['caller']==(on.size if k in ('Guard','Uniform','Learned') else 0)
        assert bill['search']==asks.sum() and bill['visits']==(asks*raw['work']).sum()
        assert bill['eligible']==(asks*raw['remote']).sum()
        assert bill['recent']==((on*raw['near']).sum() if k=='Guard' else 0)
        assert bill['reprice']==(on.sum() if k=='Guard' else 0)
        same(bill['accepted'],p.sum())
        same(bill['applied'],p[raw['active']].sum())
        for name,m in masks.items():
            item = result['policies'][k][name]
            assert item['n']==m.sum()
            same(p[m].sum(),item['reads'])
            same(((1-p)*local+p*used)[m].sum(),item['correct'])
            same(p[m&used&~local].sum(),item['gained'])
            same(p[m&local&~used].sum(),item['lost'])
            same(p[m&(cost>2)].sum(),item['harm'])
            same(p[m&(cost< -2)].sum(),item['help'])
            same((-(1-p)*raw['log'][:,:,0]-p*raw['log'][:,:,1])[m].mean(),item['bits'])
            compare(m,p*cost,item['extra'])
            if k in ('Learned','Uniform'):
                compare(m,(p-guard)*cost,result['savings'][k][name])
    blocked = on&~guard
    assert result['refusal']==dict(worse=sum(cost[blocked]>0),helpful=sum(cost[blocked]<0),
                                  same=sum(cost[blocked]==0),tie=sum(raw['tie'][blocked]))
    gain = result['savings']['Learned']['overall']
    limits = [('overall',.002),('names',.05),('absent',.010)]
    def passed(i):
        return all(result['policies']['Guard'][k]['extra'][i]<=v for k,v in limits)
    d = 'success' if gain[1]>0 and passed(2) else 'inconclusive'
    if on.sum()*100>on.size*15 or not passed(0) or gain[0]<=0:
        d = 'negative'
    assert result['decision']==d
    g = result['savings']['Uniform']['overall']
    assert result['assignment']==('negative' if g[0]<=0 else 'inconclusive' if g[1]<=0 else 'success')


def main(out,root,cache):
    result = check(out,root)
    source.windows(out,root,cache)
    source.overlap(out,root)
    print('CPU source replay and exact training overlaps agree',flush=True)
    data = dict(np.load(out/'outputs.npz'))
    scores(out,data)
    search(data,root,np.load(out/'windows.npz')['ids'])
    recount(data,result)
    print('CPU replay passed for 65,536 searches, decisions, both distributions and all bounds')


if __name__=='__main__':
    assert __debug__
    main(*map(Path,sys.argv[1:]))
