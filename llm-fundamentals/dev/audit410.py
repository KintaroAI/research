"""F410. Rebuild the shortlist, selected packet, answer and paired gates without torch."""
from pathlib import Path
import sys

import numpy as np

import audit405
from audit257 import digest,load

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00398-subword-rerank.json'
eq = np.testing.assert_array_equal
LABELS = ('Sum1','Sum4','Sum16','Sum128','Child','Damaged')


def choose(q,k,q2,k2):
    """Threshold the top 128, keeping every boundary tie until ordered."""
    n = len(q)
    assert len(k)>=128
    candidates = np.empty((n,128),dtype='i8')
    winners = {tag:np.empty(n,dtype='i8') for tag in LABELS}
    keys = np.ascontiguousarray(k.T,dtype='f8')
    seen = {}
    first = [seen.setdefault(tuple(row),j) for j,row in enumerate(k)]
    rng = np.random.default_rng(4101)
    offsets = 1+rng.integers(15,size=n)
    for start in range(0,n,128):
        sl = slice(start,start+128)
        z = q[sl].astype('f8')@keys
        if len(seen)<len(k):
            z = z[:,first]
        threshold = np.partition(z,-128,axis=-1)[:,-128]
        pick = candidates[sl]
        for j,row in enumerate(z):
            valid = np.flatnonzero(row>=threshold[j])
            pick[j] = valid[np.argsort(-row[valid],kind='stable')[:128]]
        score = np.take_along_axis(z,pick,axis=1)
        other = np.einsum('ad,abcd->abc',q2[sl].astype('f8'),k2[pick].astype('f8')).max(2)
        bad = np.array([np.roll(row[:16],d) for row,d in zip(other,offsets[sl],strict=True)])
        variants = [(score+other)[:,:budget] for budget in (1,4,16,128)]
        variants.extend([other[:,:16],score[:,:16]+bad])
        for tag,x in zip(LABELS,variants,strict=True):
            winners[tag][sl] = pick[np.arange(len(x)),x.argmax(1)]
    return candidates,winners


def recount(place,words,truth,q,unique):
    at = np.arange(len(q))
    correct = place==at
    whole = np.equal(words,truth).all(1)
    both = correct&whole
    match = np.equal(q[place],q).all(1)
    values = dict(found=correct.sum(),exact=whole.sum(),joint=both.sum(),quote=match.sum(),
                  ids=np.count_nonzero(words==truth),same_story=((at^place)<8).sum(),
                  half=((at^place)<4).sum(),found_unique=correct[unique].sum(),joint_unique=both[unique].sum())
    return values,np.column_stack([correct,both])


def intervals(result,hits):
    order = ['Sum1','Damaged','Child','Sum4','Sum128']
    diff = np.hstack([hits['Sum16'].astype(int)-hits[k] for k in order])
    stories = diff.reshape(-1,8,diff.shape[1]).sum(1)
    n = len(stories)
    gen = np.random.default_rng(4102)
    bootstrap = np.array([stories[gen.choice(n,n,replace=True)].sum(0) for _ in range(5000)])
    bands = np.vstack([stories.sum(0),np.percentile(bootstrap,[2.5,97.5],axis=0)])/(n*8)
    for i,k in enumerate(order):
        eq(result['paired'][k+'Place'],bands[:,2*i])
        eq(result['paired'][k+'Joint'],bands[:,2*i+1])
    passed = dict(place=bands[1,0]>=.05,joint=bands[1,1]>=.005,
                  damage_place=bands[1,2]>0,damage_joint=bands[1,3]>0)
    assert passed==result['checks']
    assert result['decision']==('success' if all(passed.values()) else 'negative')


def audit(out,f257,f348,f357,f367,f381,f398,f405):
    cfg = load(out/'setup.json')
    assert cfg['f405']==digest(f405/'verified.json') and cfg['spec_sha256']==digest(SPEC)
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    old = load(f405/'setup.json')['qualification']['Hybrid']
    assert cfg['qualification']==old and cfg['tree']==old['tree'] and cfg['reader']==old['reader']
    q,truth,before = audit405.evidence(f405,f257,f348,f357,f367,f381,f398)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert digest(out/'results.npz')==result['raw'] and result['literal']==before['rows']['Literal']
    _,count,_ = audit405.exact_keys(q)
    unique = count==1
    n = len(q)
    assert n==result['queries']==65536 and unique.sum()==result['unique']
    at = np.arange(n)
    with np.load(f398/'Hybrid-audit.npz') as saved:
        decoded = saved['pred'].reshape(n,16)[:,8:]
    with np.load(f398/'Hybrid.npz') as local:
        matrix = local['matrix'].reshape(n,7,2)
    with np.load(f405/'Hybrid.npz') as prev,np.load(out/'results.npz') as z:
        key,query = z['children'],z['query']
        assert key.shape==(16384,2,128) and query.shape==(n,128)
        for x in (key,query):
            assert x.dtype==np.float32 and np.max(abs(np.linalg.norm(x,axis=-1)-1))<1e-5
        short,winners = choose(prev['query'],prev['key'],query,key)
        eq(short,z['shortlist'])
        eq(winners['Sum1'],prev['ranks'][:,-1,0])
        eq(z['Sum1Address'],prev['ChosenAddress'])
        eq(z['Sum1Words'],prev['ChosenWords'])
        eq(z['Sum1Scores'],prev['ChosenScores'])
        given = (prev['GivenHalfAddress']==at)&np.all(prev['GivenHalfWords']==truth,axis=1)
        for k in (1,4,16,128):
            possible = (short[:,:k]==at[:,None]//4).any(1)
            eq(possible,prev['ranks'][:,-1,1]<=k)
            assert result['ceilings'][str(k)]==dict(halves=possible.sum(),joint=(given&possible).sum())
        print('CPU verified all candidate sets, rankings and ceilings',flush=True)
        hits = {}
        for tag,selected in winners.items():
            logits = z[tag+'Scores']
            assert logits.shape==(n,2,2) and np.isfinite(logits).all()
            # Recompute the first local binary choice even when the target story lost.
            values = 20*np.einsum('ijk,ik->ij',key[selected].astype('f8'),query.astype('f8'))
            np.testing.assert_allclose(logits[:,0],values,atol=1e-5,rtol=0)
            path = (logits[:,:,1]>logits[:,:,0]).astype('i8')
            place = selected*4+path[:,0]*2+path[:,1]
            eq(z[tag+'Address'],place)
            eq(z[tag+'Words'],decoded[place])
            original = (place//8==at//8)
            idx = at[original]
            eq(logits[original,0],matrix[idx,1+place[original]//4%2])
            eq(logits[original,1],matrix[idx,3+place[original]//2%4])
            measurements,hits[tag] = recount(place,decoded[place],truth,q,unique)
            assert measurements==result['rows'][tag]
            changed = hits[tag].astype(int)-hits['Sum1']
            for col,label in enumerate(('place','joint')):
                assert result['changes'][tag][label]==dict(gained=(changed[:,col]==1).sum(),
                                                         lost=(changed[:,col]==-1).sum())
    intervals(result,hits)
    print('F410 CPU audit passed',len(hits),'paths',n,'queries',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    audit(*map(Path,sys.argv[1:]))
