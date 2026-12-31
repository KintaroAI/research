"""F481. Verify pair incidence, binary probe depths, traversal and uncertainty on CPU."""
from functools import lru_cache
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00469-subword-pairpost.json'
PIN = '5a6740c66bd2ad42f0088ce478abd9cba81e29fac0798b6310720ff9e69227a5'
ARMS = ('ShortPair','Hybrid','Pair','Pair8','Pair128')
FIELDS = ('terms','pairs','matched','rows','columns','offsets','singletons','pair_visits',
          'visits','unique','tags','ties','probes','bytes')
eq = np.testing.assert_array_equal


def near(a,b):
    np.testing.assert_allclose(a,b,rtol=0,atol=1e-13)


def unpack(index,tags,one):
    """Membership plus unique edges and the exact count proves completeness."""
    row,col,ptr,slots = [index[k] for k in ('rows','col','ptr','slots')]
    assert row.dtype==ptr.dtype==slots.dtype==np.uint32 and col.dtype==np.uint16
    assert len(row)==10001 and row[0]==0 and row[-1]==len(col)
    assert len(ptr)==len(col)+1 and ptr[0]==0 and ptr[-1]==len(slots)
    lengths = np.diff(ptr.astype('i8'))
    counts = (tags!=65535).sum(1)
    assert len(slots)==(counts*(counts-1)//2).sum()
    assert (row[:-1]<=row[1:]).all() and (lengths>0).all()
    left = np.repeat(np.arange(10000),np.diff(row.astype('i8')))
    assert (left<col).all() and (col<10000).all()
    assert ((left[1:]>left[:-1])|(col[1:]>col[:-1])).all()
    assert ((slots[:-1]<slots[1:])|np.isin(np.arange(1,len(slots)),ptr[1:-1])).all()
    for start in range(0,len(slots),131072):
        ids = slots[start:start+131072]
        idx = np.searchsorted(ptr,np.arange(start,start+len(ids)),side='right')-1
        assert (tags[ids]==left[idx,None]).any(1).all()
        assert (tags[ids]==col[idx,None]).any(1).all()
    size = sum(a.nbytes for a in index.values())
    assert size==40008+6*len(col)+4*len(slots)
    assert tags.nbytes==16*len(tags)
    single = sum(v.nbytes for v in one)
    return dict(rows=row.nbytes,col=col.nbytes,ptr=ptr.nbytes,slots=slots.nbytes,
                tags=tags.nbytes,pair=size+tags.nbytes,singleton=single+tags.nbytes,
                hybrid=size+single+tags.nbytes,lists=len(col),postings=len(slots),
                lookup=524288,build_codes=len(tags)*112,build_permutation=len(tags)*224)


@lru_cache(None)
def depths(n):
    """For a particular row length, compute hit and gap depths once."""
    hit = np.zeros(n,'i2')
    miss = np.zeros(n+1,'i2')

    def visit(start,size,d):
        if not size:
            miss[start] = d
            return
        left = size//2
        hit[start+left] = d+1
        visit(start,left,d+1)
        visit(start+left+1,size-left-1,d+1)

    visit(0,n,0)
    return hit,miss


def candidates(keys,weights,index):
    row,col,ptr,slots = [index[k] for k in ('rows','col','ptr','slots')]
    checks = 0
    pairs = {}
    for a,b in combinations(keys,2):
        lo,hi = int(row[a]),int(row[a+1])
        j = int(np.searchsorted(col[lo:hi],b))
        hit,miss = depths(hi-lo)
        if lo+j<hi and int(col[lo+j])==b:
            checks += int(hit[j])
            left,end = ptr[lo+j:lo+j+2]
            pairs[(a,b)] = slots[left:end]
        else:
            checks += int(miss[j])
    n = len(keys)
    static = {x:weights[x[0]]+weights[x[1]] for x in pairs}
    return pairs,static,[n,n*(n-1)//2,len(pairs),2*max(0,n-1),checks,2*len(pairs)]


def check(arm,packet,keys,weights,tags,one,truth):
    pairs,weight,details = packet
    factor = {'Pair8':8,'Pair128':128}.get(arm,32)
    cap = factor*(len(tags)-1).bit_length()
    blocks = []

    def consume(groups,remaining):
        visits = 0
        for slots in groups:
            if not remaining:
                break
            n = min(remaining,len(slots))
            if not n:
                continue
            ids = np.floor((np.arange(n)+.5)*len(slots)/n).astype(int)
            blocks.append(slots[ids])
            remaining -= n
            visits += n
        return visits

    order = sorted(pairs,key=lambda t:(len(pairs[t]),t))
    if arm!='ShortPair':
        order.sort(key=weight.get,reverse=True)
    used = consume((pairs[t] for t in order),cap if arm!='Hybrid' else cap*3//4)
    visits = used
    extra = 0
    if arm=='Hybrid':
        ptr,slots = one
        words = {k:slots[ptr[k]:ptr[k+1]] for k in keys}
        extra = 2*len(keys)
        visits += consume(sorted(words.values(),key=len),cap-used)
    ids = np.unique(np.concatenate(blocks)) if blocks else np.zeros(0,'i8')
    touched = truth in ids
    count = len(ids)
    scores = np.zeros(count)
    columns = np.sort(tags[ids],axis=1)
    for j in range(8):
        scores += weights[columns[:,j]]
    if count<8:
        ids = np.r_[ids,np.setdiff1d(np.arange(8),ids)[:8-count]]
        scores = np.pad(scores,(0,8-count))
    top = np.lexsort((ids,-scores))[:8]
    ties = int((scores==scores[top[-1]]).sum())
    total = sum(details[3:])+extra+visits+8*count
    size = 4*(details[3]+details[5]+extra+visits)+2*(details[4]+8*count)
    assert count<=visits<=cap
    return ids[top],touched,details+[extra,used,visits,count,8*count,ties,total,size]


def audit_bank(out,orig,n,b,queries,loc,letters,rates):
    label = f'n{n}b{b}'
    tags = orig[label+'Tags']
    one = orig[label+'Ptr'],orig[label+'Slots']
    rank = dict(np.load(out/(label+'-rank.npz')))
    pack = dict(np.load(out/(label+'-pairs.npz')))
    meta = unpack(pack,tags,one)
    inverse = np.argsort(orig[label+'Order'])
    for name in ('Full','Rescore32','Rescore128'):
        for field in ('Top','Work'):
            eq(rank[name+field],orig[f'n{n}'+name+field][b*1536:(b+1)*1536])
    weights = np.zeros(65536)
    for i,text in enumerate(queries):
        keys = sorted(k for k in set(map(int,text)) if letters[k])
        answer = inverse[loc[i]%1024] if loc[i]//1024==b else -1
        assert rank['truth'][i]==answer
        assert rank['shared'][i]==(sum(k in keys for k in tags[answer]) if answer>=0 else -1)
        packet = candidates(keys,rates,pack)
        weights[keys] = rates[keys]
        for name in ARMS:
            top,touched,work = check(name,packet,keys,weights,tags,one,answer)
            assert np.array_equal(rank[name+'Top'][i],top),(name,b,i)
            assert rank[name+'Touched'][i]==touched
            assert np.array_equal(work,rank[name+'Work'][i]),(name,b,i)
        weights[keys] = 0.
    return rank,meta


def decision(info,ci,space):
    row = info['Pair']
    maximum = info['Full']['hits']
    enough = row['retained']/maximum>=.95 and row['hits']>=maximum
    enough &= all(a>b for a,b in zip(row['banks'],info['Rescore32']['banks'],strict=True))
    confident = ci['net'][1]>0 and ci['gain'][1]>0 and ci['individual'][1]>.90
    storage = max(p['pair']/p['singleton'] for p in space)<=4
    traffic = max(row[g]['probes']/info['Full'][g]['visits'] for g in ('present','absent'))<.5
    return dict(perfect='success' if row['lost']==0 else 'negative',
                practical='negative' if not enough else 'success' if confident else 'inconclusive',
                cost='success' if storage and traffic else 'negative',traffic=traffic,storage=storage)


def counts(banks,report):
    data = {k:np.vstack((banks[0][k],banks[1][k])).reshape((-1,*v.shape[1:]))
            for k,v in banks[0].items()}
    truth = data['truth']
    valid = truth>=0
    eq(np.flatnonzero(valid),np.r_[:768,2304:3072])
    shared = data['shared'][valid]
    eq(report['shared'],np.bincount(shared,minlength=9))
    gold = data['FullTop']
    yes = (gold==truth[:,None]).any(1)
    hits = {}
    for arm in (*ARMS,'Full','Rescore32','Rescore128'):
        r = report['rows'][arm]
        top = data[arm+'Top']
        mark = (top==truth[:,None]).any(1)
        work = data[arm+'Work']
        touched = data[arm+'Touched'] if arm in ARMS else work[:,4]>0
        hits[arm] = mark[valid]
        assert r['hits']==mark.sum() and r['first']==(top[:,0]==truth).sum()
        assert r['retained']==(mark&yes).sum() and r['lost']==(yes&~mark).sum()
        assert r['added']==(mark&~yes).sum()
        assert r['padded_hits']==(mark&~touched).sum() and r['reached']==touched.sum()
        eq(r['by_shared'],np.bincount(shared[hits[arm]],minlength=9))
        eq(r['banks'],hits[arm].reshape(2,768).sum(1))
        for group,take in [('present',valid),('absent',~valid)]:
            fields = FIELDS if arm in ARMS else ('visits','unique','tags','ties')
            for j,k in enumerate(fields):
                assert r[group][k]==work[take,j].mean()
                assert r[group]['maximum'][k]==work[take,j].max()
            assert r[group]['exact']==(top[take]==gold[take]).all(1).sum()
            overlap = [len(set(a)&set(b)) for a,b in zip(top[take],gold[take],strict=True)]
            near(r[group]['overlap'],np.mean(overlap))
    rng = np.random.default_rng(4811)
    d = rng.integers(768,size=(5000,1536))
    d[:,768:] += 768
    full = hits['Full'].astype(float)
    z = hits['Pair'].astype(float)
    for k,v in zip(('full','individual','coverage','net','gain'),
                   (full,z*full,z,z-.90*full,z-hits['Rescore32']),strict=True):
        point,population = v.mean(),v[d].mean(1)
        if k=='individual':
            point /= full.mean()
            population /= full[d].mean(1)
        near(report['ci'][k],[point,*np.quantile(population,[.025,.975])])
    assert decision(report['rows'],report['ci'],report['space'])==report['decision']


def main(out,corpus,panel,archive):
    cfg = load(out/'setup.json')
    report = load(out/'verified.json')
    assert load(out/'scores.json')==report and digest(out/'setup.json')==report['setup']
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md')) and digest(SPEC)==cfg['spec_sha256']
    assert digest(archive/'verified.json')==cfg['f479']==PIN
    assert digest(archive/'records.npz')==load(archive/'verified.json')['raw']
    assert digest(panel/'verified.json')==cfg['f471'] and digest(corpus/'verified.json')==cfg['f257']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert len(report['raw'])==16 and report['shared']==90000
    for k,h in report['raw'].items():
        assert digest(out/(k+'.npz'))==h
    with np.load(archive/'records.npz') as src:
        args = [src[k] for k in ('query','loc','letters','weights')]
        for n in (1024,8192,65536,524288):
            current = report['sizes'][str(n)]
            banks,space = zip(*(audit_bank(out,src,n,b,*args) for b in (0,1)),strict=True)
            assert list(space)==current['space']
            counts(banks,current)
            print('Verified all pair lists, probes, controls and paired counts',n,flush=True)
    assert report['decision']==report['sizes']['524288']['decision']
    print('Pair posting decisions',report['decision'],flush=True)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    main(*map(Path,sys.argv[1:]))
