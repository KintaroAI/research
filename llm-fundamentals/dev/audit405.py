"""Independent CPU ranking, decoding checks and paired recount for F405."""
from pathlib import Path
import sys

import numpy as np

import audit381 as earlier
from audit257 import digest,load

WIDTHS = [2,16,128,1024,16384]
HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00393-subword-bankread.json'
eq = np.testing.assert_array_equal


def evidence(out,f257,f348,f357,f367,f381,f398):
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    old,ids,freq,_ = earlier.inputs(f381,f257,f348,f357)
    for k in ('f257','f348','f357','draws','device','torch','numpy','unchanged_assignments'):
        assert cfg[k]==old[k]
    for k,folder in [('f367',f367),('f381',f381),('f398',f398)]:
        assert digest(folder/'verified.json')==cfg[k]
        record = load(folder/'scores.json')
        assert record==load(folder/'verified.json') and record['setup']==digest(folder/'setup.json')
        for f,h in record['raw'].items():
            assert digest(folder/f)==h
        if k!='f367':
            assert record['decision']=='success'
            for tag in (('Three',) if k=='f381' else ('Hybrid','Shuffled')):
                assert record['training'][tag]['weights']==cfg['endpoints'][tag]==digest(folder/(tag+'.pt'))
    check = cfg['qualification']['Hybrid']
    assert check['hit']>=check['damaged']+.05
    assert set(result['raw'])=={'Hybrid.npz','Shuffled.npz','Three.npz'}
    for filename,h in result['raw'].items():
        assert digest(out/filename)==h
    keys,words = earlier.literals(f381,ids,freq)
    q,a = np.split(ids.reshape(-1,16),2,axis=1)
    eq(keys.reshape(-1,6),q[:,:6])
    eq(words.reshape(-1,8),a)
    return q,a,result


def rank(query,key,widths):
    """Recompute every rank from FP32 key and query archives in CPU double precision."""
    assert query.dtype==key.dtype==np.float32
    assert len(query)==4*len(key) and len(key)==widths[-1]
    result = np.empty((len(query),len(widths),3),dtype='i4')
    keys = np.ascontiguousarray(key.T,dtype='f8')
    for start in range(0,len(query),256):
        x = query[start:start+256].astype('f8')@keys
        assert np.isfinite(x).all()
        rows = np.arange(len(x))
        targets = (start+rows)//4
        for j,width in enumerate(widths):
            base = targets-targets%width
            idx = np.arange(width)
            z = x if width==len(key) else x[rows[:,None],base[:,None]+idx]
            result[start+rows,j,0] = z.argmax(1)+base
            for pos,at in enumerate((targets%width,targets%width^(width//2)),start=1):
                chosen = z[rows,at,None]
                rank = np.count_nonzero(z>chosen,axis=1)
                rank += np.count_nonzero((z==chosen)&(idx<=at[:,None]),axis=1)
                result[start+rows,j,pos] = rank
    return result


def exact_keys(x):
    positions = {}
    for i,ids in enumerate(x):
        positions.setdefault(tuple(ids),[]).append(i)
    first,count = [np.empty(len(x),dtype='i8') for _ in range(2)]
    for slots in positions.values():
        count[slots] = len(slots)
        first[slots] = slots[0]
    return first,count,len(positions)


def recount(ranks,unique):
    rows = {}
    for j,w in enumerate(WIDTHS):
        rows[str(w)] = {}
        for k in (1,16,128):
            c = ranks[:,j,1]<k+1
            rows[str(w)][str(k)] = dict(all=int(c.sum()),unique=int((c&unique).sum()),
                                         damaged=int((ranks[:,j,2]<k+1).sum()))
    return rows


def audit(out,f257,f348,f357,f367,f381,f398):
    q,truth,result = evidence(out,f257,f348,f357,f367,f381,f398)
    n = len(q)
    at = np.arange(n)
    assert result['queries']==n==65536
    literal,count,groups = exact_keys(q[:,:6])
    assert result['prefix_unique']==(count==1).sum() and result['prefixes']==groups
    source,count,groups = exact_keys(q)
    unique = count==1
    assert result['unique']==unique.sum() and result['distinct']==groups
    hits,rows = {},{}
    def check(name,pos,words):
        ok = at==pos
        exact = np.count_nonzero(words!=truth,axis=1)==0
        joint = exact&ok
        hits[name] = joint
        rows[name] = dict(found=ok.sum(),quote=np.all(q[pos]==q,axis=1).sum(),exact=exact.sum(),
                          joint=joint.sum(),ids=(truth==words).sum(),found_unique=(ok&unique).sum(),
                          joint_unique=(joint&unique).sum(),same_story=((at^pos)<8).sum())
    check('Literal',literal,truth[literal])
    check('Exact',source,truth[source])
    for arm,folder in [('Three',f381),('Hybrid',f398),('Shuffled',f398)]:
        prior = 'Three' if arm=='Three' else 'Hybrid'
        with np.load(folder/(prior+'-audit.npz')) as saved:
            decoded = saved['pred'].reshape(n,16)[:,8:]
        with np.load(out/(arm+'.npz')) as z,np.load(folder/(arm+'.npz')) as archive:
            key,query = z['key'],z['query']
            for x in (key,query):
                assert x.shape[1]==128 and np.max(abs(np.linalg.norm(x,axis=-1)-1))<1e-5
            ranks = rank(query,key,WIDTHS)
            eq(ranks,z['ranks'])
            assert recount(ranks,unique)==result['lookup'][arm]
            first_turn = archive['matrix'].reshape(n,7,2)[:,0].argmax(1)
            eq(ranks[:,0,0],at//8*2+first_turn)
            hits[arm+'16'] = ranks[:,-1,1]<=16
            hits[arm+'Bad16'] = ranks[:,-1,2]<=16
            if arm!='Shuffled':
                check(arm+'Direct',at,decoded)
                winner = ranks[:,-1,0].astype('i8')
                matrix = archive['matrix'].reshape(n,7,2)
                for kind,selected in [('Chosen',winner),('GivenHalf',at//4),('Damaged',winner^8192)]:
                    scores = z[kind+'Scores']
                    assert scores.shape==(n,2,2) and np.isfinite(scores).all()
                    picks = (scores[:,:,1]>scores[:,:,0]).astype('i8')
                    place = (selected*2+picks[:,0])*2+picks[:,1]
                    eq(place,z[kind+'Address'])
                    eq(decoded[place],z[kind+'Words'])
                    local = (selected//2==at//8)
                    which = np.nonzero(local)[0]
                    eq(scores[local,0],matrix[which,1+selected[local]%2])
                    eq(scores[local,1],matrix[which,3+place[local]//2%4])
                    check(arm+kind,place,decoded[place])
        print(arm,'CPU ranks and stored addresses verified',flush=True)
    assert rows==result['rows']
    diffs = [('Hybrid16','HybridBad16'),('HybridChosen','HybridDamaged'),('Hybrid16','Three16'),
             ('HybridChosen','ThreeChosen'),('Hybrid16','Shuffled16')]
    labels = ['Damage16','DamageJoint','Three16','ThreeJoint','Shuffled16']
    panel = np.column_stack([(hits[x].astype(int)-hits[y]).reshape(-1,8).sum(1) for x,y in diffs])
    rng = np.random.default_rng(4051)
    draws = [panel[rng.choice(len(panel),len(panel))].sum(0) for _ in range(5000)]
    bands = np.vstack([panel.sum(0),np.percentile(draws,[2.5,97.5],axis=0)])/n
    for j,k in enumerate(labels):
        eq(result['paired'][k],bands[:,j])
    checks = dict(half=4*hits['Hybrid16'].sum()>=n,joint=10*hits['HybridChosen'].sum()>=rows['HybridDirect']['joint'],
                  margin_half=bands[1,0]>0,margin_joint=bands[1,1]>0)
    assert checks==result['checks']
    assert result['decision']==('success' if all(checks.values()) else 'negative')
    print('F405 CPU audit passed',n,'queries',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==8
    audit(*map(Path,sys.argv[1:]))
