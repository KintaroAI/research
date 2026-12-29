"""Re-score saved text groups and boundary logits independently. No model calls."""
import hashlib,json,sys
from pathlib import Path
import numpy as np

p,cache=map(Path,sys.argv[1:])
load=lambda path:json.loads(path.read_text())
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
r=load(p/'verified.json')
assert r==load(p/'scores.json') and r['setup']==sha(p/'setup.json')
print('FP32 bytes',r['bytes'])
x=np.fromfile(cache/'report.bin',dtype='u1',count=32*8192+1,offset=384*8192)
gold=x[:-1].reshape(4096,8,8)
y=x[64::64]
base=None
print('method | boundary bpb, agreement, top error | relative state, mse, donor, reverse | bytes,8,64,donor | cost')
for k,res in r['results'].items():
    path=p/(k+'.npz')
    assert sha(path)==res['rows']
    a=np.load(path)
    assert np.array_equal(a['target'],y)
    logits=a['logits'].astype(np.float64)
    pred=logits.argmax(1)
    assert np.array_equal(pred,a['guess'])
    loss=(np.logaddexp.reduce(logits,axis=1)-logits[np.arange(len(y)),y])/np.log(2.)
    np.testing.assert_allclose(loss,a['loss'],atol=1e-4,rtol=0)
    z=res['boundary']
    if base is None:
        assert k=='Native'
        base=pred
    assert z['agree']==(pred==base).mean() and z['byte_error']==(pred!=y).mean()
    assert abs(z['bpb']-loss.mean())<1e-5
    print(k,'%.5f %.4f %.4f'%(loss.mean(),z['agree'],z['byte_error']),end=' ')
    if k=='Native':
        print()
        continue
    if k!='Children':
        assert sha(p/(k+'.pt'))==res['weights']
        assert sha(p/(k+'.bin'))==res['payload'] and (p/(k+'.bin')).stat().st_size==4096*1024
    assert np.array_equal(gold,a['gold'])
    for lab,target in [('pred','words'),('reassigned','reassigned'),('reversed','reversed')]:
        if lab not in a:
            continue
        hit=a[lab]==gold
        q=res[target]
        assert q['byte']==hit.sum()/hit.size and (hit.sum(2)==8).mean()==q['exact8']
        assert q['exact64']==(hit.sum((1,2))==64).mean()
        assert q['child_slots']==(hit.sum((0,2))/(hit.shape[0]*8)).tolist()
    assert np.array_equal(a['reassigned'].reshape(32,-1),np.roll(a['pred'].reshape(32,-1),1,axis=0))
    for part in ('state','child','donor','reverse'):
        if part not in a:continue
        u,v=a[part].reshape(-1,2).sum(0)
        stats=res[part]
        assert abs(stats['mse']-u/(8*4096))<1e-12 and abs(stats['relative']-u/v)<1e-12
    print('%.5f %.5f %.5f %.5f | %.4f %.4f %.4f %.4f | %s'%(res['state']['relative'],res['state']['mse'],res['donor']['mse'],res.get('reverse',{'mse':-1})['mse'],res['words']['byte'],res['words']['exact8'],res['words']['exact64'],res['reassigned']['byte'],res.get('seconds',0)))
    print('cost',res.get('parameter_bytes',0),'trace',res.get('trace',{}),'slots',np.round(res['words']['child_slots'],4),'sample',bytes(a['pred'][0]))
print('reference example',bytes(gold[0]))
print(r['decision'],r['checks'])
