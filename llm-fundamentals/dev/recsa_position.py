"""F503. Control for positional extrapolation before pricing long dense attention."""
import sys
from pathlib import Path
import numpy as np
import torch
import recsa_tail as tail
import recsa_scales as s
from subword_common import HERE,load,digest,write,observations,stream

SPEC = HERE.parent/'tasks/00491-recsa-position.json'
MODULES = tail.MODULES+['recsa_scales','recsa_position','test_recsa_position','audit503']
eq = np.testing.assert_array_equal
old = tail.old


def sources(args):
    f431,f433,f435,f480,f492 = args[-5:]
    setup,panel,_ = old.fast.base.sources(SPEC,MODULES,*args[:-5])
    old.length.archives(setup,f431,f433)
    idx,batch,rate = old.train.batches(args[0])
    refs,_ = old.controls(setup,f435,idx,rate)
    del batch
    for n,folder in [(480,f480),(492,f492)]:
        r = load(folder/'verified.json')
        assert r==load(folder/'scores.json') and digest(folder/'setup.json')==r['setup']
        previous = load(folder/'setup.json')
        assert all(setup['code'][k]==v for k,v in previous['code'].items())
        assert all(setup[k]==previous[k] for k in ('f257','f431','f433','f435','device_id'))
        setup['f'+str(n)] = digest(folder/'verified.json')
    assert previous['f480']==setup['f480']
    assert r['raw']==digest(f492/'outputs.npz')
    assert load(f480/'verified.json')['LocalLong']['reach']['Gap16384']==dict(far=128,inside=0,outside=0)
    modelpath = old.train.savepoint(f435,'DenseLong',16384)
    assert digest(modelpath)==load(f435/'verified.json')['DenseLong']['states'][-1]
    seq = torch.tensor(stream(args[0],'report').astype('i8'),device='cuda')
    data = old.prompt.make(panel,args[0])
    anchor = refs['Dense']
    with np.load(f492/'outputs.npz') as a:
        eq(a['16384ends'],s.ends(s.N))
        eq(a['16384targets'],a['4096targets'])
        raw = dict(reset=a['DenseLong4096'],target=a['16384targets'],
                   Lead4k=anchor['Lead4096_scores'],tgt=data['tgt'])
        anchor.update(bits=a['DenseLong16384'],choice=a['DenseLong16384choice'])
    return setup,seq,data,old.fit.ev.load_reader(modelpath),raw,anchor


def measure(raw,seq,data,model,name):
    rot = s.rotations(name,s.N,'cuda')
    saved = s.words(model,seq,rot)
    saved['freq'] = s.frequency(name,s.N,'cuda').cpu().numpy()
    print(name,'words',saved['bits'].mean(),flush=True)
    for case in s.CASES:
        result = s.names(model,data,case,rot)
        saved.update({case+'_'+k:v for k,v in result.items()})
        print(name,case,s.strict(result['scores']).sum(),flush=True)
    assert all(np.isfinite(z).all() for z in saved.values())
    raw.update({name+'_'+k:v for k,v in saved.items()})


def compare(raw,anchor):
    for k in ('bits','choice'):
        eq(raw['Original_'+k],anchor[k])
    for case in s.CASES:
        for k in ('scores','q','cue'):
            eq(raw['Original_'+case+'_'+k],anchor[case+'16384_'+k])
        far = old.blocks.outside(raw['Original_'+case+'_q'],raw['Original_'+case+'_cue'])
        assert np.all(far==(case=='Gap'))


@torch.no_grad()
def main(mode,out,*args):
    setup,seq,data,model,raw,anchor = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        from test_recsa_position import fixtures
        fixtures('cuda')
        x = seq[:s.N].unsqueeze(0)
        y = x.clone()
        y[:,12000:] = (y[:,12000:]+41)%10000
        for name in s.NAMES:
            model.rot = s.rotations(name,s.N,'cuda')
            at = torch.tensor([11999],device='cuda')
            a,b = [s.prompt.batch_read(model,u,at,None)[0] for u in [x,y]]
            assert torch.equal(a,b)
        measure(raw,seq,data,model,'Original')
        compare(raw,anchor)
        setup['observations'] = observations(SPEC,dict(archives=(0,3),anchors=(0,256),angles=(0,4),
                                                       future=(0,4),coverage=(0,128),decision=(0,4)))
        write(path,setup)
        print('Reproduced original prices, scores and positions')
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and not any(o['value'] for o in prev['observations'])
    for name in s.NAMES:
        measure(raw,seq,data,model,name)
        if name=='Original':
            compare(raw,anchor)
    file = out/'outputs.npz'
    if mode=='run':
        with file.open('xb') as f:
            np.savez(f,**raw)
    else:
        with np.load(file) as saved:
            assert set(saved.files)==set(raw)
            for k,v in raw.items():
                eq(v,saved[k],strict=True)
    result = s.summary(raw)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(**result,raw=digest(file),setup=digest(path)))
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
