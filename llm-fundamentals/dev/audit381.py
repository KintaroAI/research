"""Independent CPU replay of F381 inputs, storage, traversal and gates. No torch dependency."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from audit257 import digest,load
from audit357 import reference
from audit374 import expected_huffman

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00369-subword-traverse.json'
N = 8192
M = 512
S = 16384
A = np.tile(np.arange(8),(N,1))
eq = np.testing.assert_array_equal


def sha(x):
    return sha256(np.ascontiguousarray(x)).hexdigest()


def inputs(out,f257,f348,f357):
    cfg = load(out/'setup.json')
    assert digest(SPEC)==cfg['spec_sha256']
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    for name,folder in (('f257',f257),('f348',f348),('f357',f357)):
        assert digest(folder/'verified.json')==cfg[name]
        record = load(folder/'scores.json')
        assert record==load(folder/'verified.json') and record['setup']==digest(folder/'setup.json')
    assert digest(f348/'source.json')==load(f348/'setup.json')['source']
    assert digest(f348/'panel.npz')==load(f348/'source.json')['panels']['source']
    with np.load(f348/'panel.npz') as z:
        eq(np.sort(z['arrival'].flatten()),np.arange(N+M))
        ids = np.vstack([z['windows'][row,:128] for row in z['arrival']]).astype('i8')
    assert ids.min()>=0 and ids.max()<10000 and len(np.unique(ids,axis=0))==N+M
    for name in ('Control','Three'):
        fit = record['training'][name]
        assert digest(f357/(name+'.pt'))==fit['weights'] and fit['reason']=='complete'
        check = cfg['qualification'][name]
        assert (f357/(name+'.pt')).stat().st_size==check['writer_bytes']
        assert check['opportunities']>=100 and check['acc']-check['donor']>=.3 and check['gradient']>0
    train = load(f257/'verified.json')['splits']['train']
    assert digest(f257/'train.bin')==train['sha']
    src = np.memmap(f257/'train.bin',dtype='<u2',mode='r')
    starts = np.random.default_rng(3811).integers(0,len(src)-128,size=131072,endpoint=True)
    chunks = np.lib.stride_tricks.sliding_window_view(src,128)[starts].astype('i8')
    rng = np.random.default_rng(3812)
    order = []
    for _ in range(8):
        epoch = np.arange(131072)
        rng.shuffle(epoch)
        order.append(epoch)
    # Ranks of random numbers give the order of the shuffled query labels.
    uniforms = np.random.default_rng(3813).random((S*64,8))
    permutation = np.argsort(uniforms,axis=-1,kind='stable')
    assert cfg['unchanged_assignments']==np.equal(permutation,np.arange(8)).mean()
    t = np.arange(1,S+1)
    w = np.pi*(t-500)/(S-500)
    rates = .0005*np.where(t<=500,t/500,.1+.9*(1+np.cos(w))*.5)
    schedules = dict(starts=starts,rows=chunks,pilot=ids[:M],report=ids[M:],
                     batches=np.stack(order),swap=permutation,rates=rates.astype('f4'))
    assert cfg['draws']=={k:sha(v) for k,v in schedules.items()}
    return cfg,ids[M:],train['frequencies'],rates.astype('f4')


def training(out,cfg,summary,rates):
    hist = summary['training']
    assert hist.keys()=={'Control','Three','Shuffled'}
    assert hist['Three']['features']==hist['Shuffled']['features']!=hist['Control']['features']
    for name,item in hist.items():
        assert item['initial']==cfg['qualification']['Three']['initial']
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


def literals(out,ids,freq):
    raw = (out/'Packed.bin').read_bytes()
    assert len(raw)==N*224
    bits = np.unpackbits(np.frombuffer(raw,dtype='u1'),bitorder='little').reshape(N,128,14)
    eq(bits.astype('i8')@(2**np.arange(14)),ids)
    alternate = expected_huffman(freq,ids)
    assert (out/'Huffman.bin').read_bytes()==alternate
    short = (out/'Literal.bin').read_bytes()
    assert len(short)==N*192
    # Big-endian radix digits are exactly six zero-padded four-digit integers.
    prefixes,answers = [],[]
    for start in range(0,len(short),24):
        cell = short[start:start+24]
        code = '%024d'%int.from_bytes(cell[:10],'big')
        assert len(code)==24
        prefixes.append([int(code[i:i+4]) for i in range(0,24,4)])
        payload = int.from_bytes(cell[10:],'little')
        answers.append([(payload>>(j*14))&16383 for j in range(8)])
    keys = np.array(prefixes).reshape(N,8,6)
    words = np.array(answers).reshape(N,8,8)
    eq(keys,ids.reshape(N,8,16)[:,:,:6])
    eq(words,ids.reshape(N,8,16)[:,:,8:])
    return keys,words


def decisions(matrix,width):
    """Walk all queries at once from the score table. The computation uses only retained branches."""
    scores = matrix.reshape(-1,7,2)
    rows = np.arange(len(scores))[:,None]
    location = np.zeros((len(rows),1),'i8')
    likelihood = np.zeros_like(location,'f8')
    logs = []
    for level,start in enumerate((0,1,3)):
        z = scores[rows,start+location].astype('f8')
        logs.append(z)
        z += (likelihood-np.logaddexp(z[...,0],z[...,1]))[:,:,None]
        address = np.stack((2*location,2*location+1),-1).reshape(len(rows),-1)
        cumulative = z.reshape(len(rows),-1)
        keep = 1 if level==2 else width
        ranks = np.argsort(-cumulative,axis=-1,kind='stable')[:,:keep]
        ranks.sort(axis=1)
        likelihood = cumulative[rows,ranks]
        location = address[rows,ranks]
    return location.reshape(-1,8),np.concatenate(logs,1).reshape(*matrix.shape[:2],-1,2)


def partner(q):
    moved = np.roll(q,len(q)//2,axis=0)
    return np.stack([np.roll(row,-i,axis=0) for i,row in enumerate(moved)])


def lookup(q,k):
    return np.stack([(q[:,j,None,:k.shape[-1]]!=k).sum(-1).argmin(-1) for j in range(8)],axis=1)


def counts(address,pred,truth,eligible):
    correct = address==A
    exact = np.count_nonzero(pred!=truth,axis=-1)==0
    return dict(found=np.count_nonzero(correct),joint=np.count_nonzero(exact&correct),
                found_unique=np.count_nonzero(eligible&correct),joint_unique=np.count_nonzero(eligible&correct&exact),
                exact=np.count_nonzero(exact),ids=np.count_nonzero(pred==truth),
                by_position=[np.count_nonzero(correct[:,j]) for j in range(8)],
                cumulative=[np.count_nonzero((address^A)<(1<<n)) for n in (2,1,0)])


def audit(out,f257,f348,f357):
    setup,ids,freq,rates = inputs(out,f257,f348,f357)
    result = load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    for filename,h in result['raw'].items():
        assert digest(out/filename)==h
    assert result['bytes'].keys()=={'Packed','Literal','Huffman','Three','Control'}
    for k,count in result['bytes'].items():
        assert count==(out/(k+'.bin')).stat().st_size
    training(out,setup,result,rates)
    keys,answers = literals(out,ids,freq)
    cue,truth = np.split(ids.reshape(N,8,16),2,axis=2)
    unique = np.stack([(np.all(cue[:,j,None]==cue,axis=-1).sum(axis=1)==1) for j in range(8)],axis=-1)
    assert result['queries']==N*8 and result['unique']==unique.sum()
    addresses,metrics = {},{}
    def check(name,where,decoded):
        metrics[name] = counts(where,decoded,truth,unique)
        addresses[name] = where
    def matched(name,k,words):
        chosen = lookup(cue,k)
        check(name,chosen,words[np.arange(N)[:,None],chosen])
    check('LiteralDirect',A,answers)
    matched('LiteralPrefix',keys,answers)
    matched('ExactPrefix',cue,truth)
    for label,bits,heads in [('Three',3,('Three','Shuffled','Wrong')),('Control',16,('Control',))]:
        with np.load(out/(label+'-audit.npz')) as z:
            roi = z['root'].view('<f2').reshape(N,2,256)
            assert reference(roi,bits).tobytes()==(out/(label+'.bin')).read_bytes()
            restored = z['pred']
            assert restored.shape==(N,128) and restored.max()<10000
        k,reply = np.split(restored.reshape(N,8,16),2,axis=2)
        check(label+'Oracle',A,reply)
        matched(label+'Full',k,reply)
        for h in heads:
            with np.load(out/(h+'.npz')) as z:
                assert str(z['cue_digest'])==sha(partner(cue) if h=='Wrong' else cue)
                matrix = z['matrix']
                assert matrix.shape==(N,8,7,2) and np.isfinite(matrix).all()
                for width in ((1,2) if h==label else (1,)):
                    loc,logs = decisions(matrix,width)
                    eq(loc,z['address'+str(width)])
                    eq(logs,z['log'+str(width)])
                    response = reply[np.arange(N)[:,None],loc]
                    eq(response,z['answer'+str(width)])
                    check(h+('Beam' if width==2 else ''),loc,response)
    assert metrics==result['rows']
    left = (addresses['Three']==A).sum(1)
    bounds = {}
    for label in ('Shuffled','Wrong'):
        diff = left-(addresses[label]==A).sum(1)
        rng = np.random.default_rng(3811)
        draws = [diff[rng.choice(N,size=N,replace=True)].sum() for _ in range(5000)]
        interval = np.percentile(draws,[2.5,97.5])/(N*8)
        eq(result['paired'][label],[diff.sum()/(N*8),*interval])
        bounds[label.lower()] = bool(interval[0]>=.30)
    bounds.update(found=bool(5*left.sum()>=3*N*8),
                  preserved=10*metrics['Three']['joint']>=7*metrics['ThreeOracle']['joint'])
    assert bounds==result['checks']
    expected = 'success' if all(bounds.values()) else 'negative'
    if any(result['training'][k]['steps']<S for k in ('Three','Shuffled')):
        expected = 'inconclusive'
    assert result['decision']==expected
    print('F381 audit passed',len(metrics),'reads on',N*8,'questions',expected)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==5
    audit(*map(Path,sys.argv[1:]))
