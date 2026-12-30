"""Independent CPU check of the F398 serialization, route, paired contrasts and gates."""
from pathlib import Path
import sys

import numpy as np

import audit381 as early
from audit381_paths import decisions
from audit257 import digest,load
from audit280 import pack_reference

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00386-subword-twinroots.json'
A,N,M,S = early.A,early.N,early.M,early.S
eq = np.testing.assert_array_equal


def training(out,cfg,summary,rates):
    hist = summary['training']
    assert hist.keys()=={'Hybrid','Shuffled'}
    assert hist['Hybrid']['features']==hist['Shuffled']['features']
    for name,item in hist.items():
        assert item['initial']==cfg['qualification']['initial']
        weights = out/(name+'.pt')
        assert weights.stat().st_size==item['bytes'] and digest(weights)==item['weights']
        f = out/(name+'-steps.npz')
        assert digest(f)==item['log']
        steps = item['steps']
        checkpoints = {str(x) for x in (0,500,2000,4000,8000,S,steps) if x<=steps}
        with np.load(f) as z:
            eq(z['rates'],rates[:steps])
            assert z['trace'].shape==(steps,5) and np.isfinite(z['trace']).all()
            assert np.min(z['trace'])>=0 and np.max(z['trace'][:,2:])<=1
            assert set(z)==checkpoints|{'trace','rates'}
            for point in checkpoints:
                decision = z[point]
                assert decision.shape==(M,8) and decision.max()<8 and decision.min()>=0
                found = (decision==np.arange(8)).mean()
                assert found==item['history'][point]
        if name!='Shuffled' and steps>=4000 and max(item['history'][s] for s in ('2000','4000'))<.25:
            assert steps==4000 and item['reason']=='pilot below 25%'
        else:
            assert item['reason']==('complete' if steps==S else 'timeout')


def evidence(out,f257,f348,f357,f367,f381):
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for name,h in cfg['code'].items():
        assert digest(HERE/(name+'.py'))==h
    old,ids,freq,rates = early.inputs(f381,f257,f348,f357)
    for k in ('f257','f348','f357','draws','device','torch','numpy','unchanged_assignments'):
        assert cfg[k]==old[k]
    for k,folder in [('f367',f367),('f381',f381)]:
        assert digest(folder/'verified.json')==cfg[k]
        record = load(folder/'scores.json')
        assert record==load(folder/'verified.json') and record['setup']==digest(folder/'setup.json')
        for f,h in record['raw'].items():
            assert digest(folder/f)==h
        for arm,item in record['training'].items():
            assert item['reason']=='complete' and item['weights']==digest(folder/(arm+'.pt'))
    check = cfg['qualification']
    assert check['opportunities']>=100 and check['acc']-check['donor']>=.30
    assert check['gradient']>0 and check['ties']<M
    assert check['writer_bytes']==(f367/'Hybrid.pt').stat().st_size
    assert record['decision']=='success'
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    for filename,h in result['raw'].items():
        assert digest(out/filename)==h
    training(out,cfg,result,rates)
    return ids,freq,result,record


def audit(out,f257,f348,f357,f367,f381):
    ids,freq,result,record = evidence(out,f257,f348,f357,f367,f381)
    keys,words = early.literals(f381,ids,freq)
    cue,truth = np.split(ids.reshape(N,8,16),2,axis=2)
    unique = np.stack([(np.all(cue[:,j,None]==cue,axis=-1).sum(axis=1)==1) for j in range(8)],axis=-1)
    assert result['queries']==N*8 and result['unique']==unique.sum()
    rows,per = {},{}
    def check(name,loc,decoded):
        rows[name] = early.counts(loc,decoded,truth,unique)
        found = loc==A
        hit = decoded==truth
        per[name] = np.column_stack([(found&hit.all(-1)).sum(1),hit.sum((1,2)),found.sum(1)])
    def full(name,keys,answers):
        place = early.lookup(cue,keys)
        check(name,place,answers[np.arange(N)[:,None],place])
    check('LiteralDirect',A,words)
    full('LiteralPrefix',keys,words)
    full('ExactPrefix',cue,truth)
    packet = np.fromfile(out/'Hybrid.bin',dtype='u1').reshape(N,192)
    assert result['bytes']==packet.nbytes==record['bytes']['Three']==record['bytes']['Literal']
    left = np.arange(N)[:,None]
    for name,base,modes in [('Three',f381,('Three',)),('Hybrid',out,('Hybrid','Swap','Shuffled','Wrong'))]:
        with np.load(base/(name+'-audit.npz')) as z:
            if name=='Hybrid':
                eq(pack_reference(z['root'],'Hybrid').reshape(N,192),packet)
            else:
                assert early.reference(z['root'].view('<f2').reshape(N,2,256),3).tobytes()==(f381/'Three.bin').read_bytes()
            decoded = z['pred']
            assert decoded.shape==(N,128) and decoded.min()>=0 and decoded.max()<10000
        k,a = np.split(decoded.reshape(N,8,16),2,axis=2)
        check(name+'Oracle',A,a)
        full(name+'Full',k,a)
        for mode in modes:
            with np.load(base/(mode+'.npz')) as z:
                expected = early.partner(cue) if mode=='Wrong' else cue
                assert str(z['cue_digest'])==early.sha(expected)
                if mode!='Three':
                    wire = np.hstack([packet[:,96:],packet[:,:96]]) if mode=='Swap' else packet
                    assert str(z['wire_digest'])==early.sha(wire)
                matrix = z['matrix']
                assert matrix.shape==(N,8,7,2) and np.isfinite(matrix).all()
                for width in ((1,2) if mode==name else (1,)):
                    loc,logs = decisions(matrix,width)
                    eq(logs,z['log'+str(width)])
                    eq(loc,z['address'+str(width)])
                    if mode=='Swap':
                        # Map a physical half back to the original address.
                        loc = (loc+4)%8
                        eq(matrix[:,:,0],original[:,:,0,::-1])
                        for j,other in enumerate((2,1,5,6,3,4),start=1):
                            eq(matrix[:,:,j],original[:,:,other])
                        ties = (original[:,:,0,0]==original[:,:,0,1])
                        assert result['ties']==ties.sum()
                        eq(loc[~ties],where[~ties])
                    reply = a[left,loc]
                    eq(reply,z['answer'+str(width)])
                    if mode=='Hybrid' and width==1:
                        original,where = matrix,loc
                    check(mode+('Beam' if width==2 else ''),loc,reply)
    assert rows==result['rows']
    for k in ('Three','ThreeBeam','ThreeFull','ThreeOracle','LiteralPrefix','LiteralDirect','ExactPrefix'):
        assert rows[k]==record['rows'][k]
    h,t = per['Hybrid'],per['Three']
    delta = np.column_stack([(h-t)[:,:2],(h-per['Shuffled'])[:,2],(h-per['Wrong'])[:,2]])
    rng = np.random.default_rng(3981)
    draws = np.array([delta[rng.choice(N,N,replace=True)].sum(0) for _ in range(5000)])
    bounds = np.vstack([delta.sum(0),np.percentile(draws,[2.5,97.5],axis=0)])/(N*np.array([8,64,8,8]))
    checks = {}
    for j,name in enumerate(('joint','ids','shuffled','wrong')):
        eq(result['paired'][name],bounds[:,j])
        checks[name] = bool(bounds[1,j]>=(.02 if j<2 else .30))
    checks.update(found=20*rows['Hybrid']['found']>=19*8*N,
                  preserved=10*rows['Hybrid']['joint']>=7*rows['HybridOracle']['joint'])
    assert checks==result['checks']
    decision = 'success' if all(checks.values()) else 'negative'
    if any(item['steps']<S for item in result['training'].values()):
        decision = 'inconclusive'
    assert decision==result['decision']
    print('F398 CPU audit passed',len(rows),'reads',N*8,'questions',decision)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    audit(*map(Path,sys.argv[1:]))
