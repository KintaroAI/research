"""F492. Contrast unrestricted histories with resetting Dense to its trained range."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_layerwise as old
import recsa_prefix as test
from subword_common import HERE,load,digest,write,observations,stream

SPEC = HERE.parent/'tasks/00480-recsa-tail.json'
MODULES = old.MODULES+['recsa_prefix','recsa_tail','test_recsa_tail','audit492']
eq = np.testing.assert_array_equal


def sources(args):
    f431,f433,f435,f480 = args[-4:]
    setup,_,readers = old.fast.base.sources(SPEC,MODULES,*args[:-4])
    old.length.archives(setup,f431,f433)
    idx,_,rate = old.train.batches(args[0])
    old.controls(setup,f435,idx,rate)
    r = load(f480/'verified.json')
    assert r==load(f480/'scores.json') and r['setup']==digest(f480/'setup.json')
    parent = load(f480/'setup.json')
    assert all(setup['code'][k]==v for k,v in parent['code'].items())
    assert all(setup[k]==parent[k] for k in ('device_id','f415','f420','f433','f431','f435'))
    assert r['orders']==test.ORDERS
    setup['f480'] = digest(f480/'verified.json')
    base,pools = readers['Learned']
    controls = {}
    for arm in test.LONG:
        root = f480 if arm in test.ORDERS else f435
        ref = load(root/'verified.json')[arm]
        assert digest(root/(arm+'.npz'))==ref['raw']
        controls[arm] = np.load(root/(arm+'.npz'))['4096'][0]
        checkpoint = old.train.savepoint(root,arm,16384)
        assert digest(checkpoint)==ref['states'][-1]
        if arm in test.ORDERS:
            model = test.Split(base,pools,test.ORDERS[arm])
            model.load_state_dict(torch.load(checkpoint,weights_only=True,map_location='cpu'))
        else:
            model = old.fit.ev.load_reader(checkpoint)
        readers[arm] = (model,pools if arm=='LearnedLong' else None)
    seq = torch.tensor(stream(args[0],'report').astype('i8'),device='cuda')
    assert len(seq)>test.ends(65536)[-1] and 0<=seq.min()<=seq.max()<10000
    setup['report'] = digest(args[0]/'report.bin')
    return setup,seq,readers,controls


@torch.no_grad()
def qualify(readers,seq,controls):
    from test_recsa_tail import fixtures
    fixtures()
    rot = test.prompt.bench.rotations(4096,'cuda')
    shift = test.prompt.bench.rotations(65536,'cuda')
    assert torch.equal(rot,shift[:,:4096])
    assert not torch.equal(rot,shift[:,-4096:])
    x = seq[:4096].view(1,-1)
    future = x.clone()
    future[:,3584:] = (future[:,3584:]+997)%10000
    past = x.clone()
    past[:,:2048] = (past[:,:2048]+1)%10000
    for name,reader in readers.items():
        z = test.logits(*reader,x,rot,count=4096)
        changed = test.logits(*reader,future,rot,count=4096)
        assert torch.equal(changed[:,:3584],z[:,:3584])
        if name not in test.LONG:
            continue
        bits,_ = test.forecast(z,seq[1:4097])
        eq(bits.cpu().numpy(),controls[name])
        # Check the shifted implementation at both an equivalent and a different origin.
        model,pools = reader
        with torch.autocast('cuda',dtype=torch.bfloat16):
            twin = model.read(test.rotated(model,x,rot,0,pools)[:,-512:])
        assert torch.equal(twin,z[:,-512:])
        offset = test.logits(*reader,x,shift,61440)
        assert torch.equal(twin,offset)==(name=='LearnedLong')
        if name=='LocalLong':
            assert torch.equal(twin,test.logits(*reader,past,rot))
        print(name,'matches 4096 archived losses')
    return observations(SPEC,dict(archives=(0,3),matched=(0,28),original=(0,5),
                                  causal=(0,7),prior=(0,3),decisions=(0,4)))


def main(mode,out,*args):
    setup,seq,readers,controls = sources(args)
    out.mkdir(exist_ok=True,parents=True)
    path = out/'setup.json'
    if mode=='preflight':
        setup['observations'] = qualify(readers,seq,controls)
        write(path,setup)
        return
    prev = load(path)
    assert all(prev[k]==v for k,v in setup.items()) and all(q['value']==0 for q in prev['observations'])
    raw = {}
    for n in test.LENGTHS:
        idx = test.ends(n)
        raw[str(n)+'ends'] = idx
        raw[str(n)+'targets'] = seq.cpu().numpy()[idx[:,None]+np.arange(-511,1)]
    for arm in test.ARMS:
        cases = [*map(str,test.LENGTHS),'Swap']
        if arm in test.LONG:
            cases.append('Shift')
        for case in cases:
            raw[arm+case],raw[arm+case+'choice'] = test.compute(readers[arm],seq,case)
            print(arm,case,float(raw[arm+case].mean()),flush=True)
        torch.cuda.empty_cache()
    record = out/'outputs.npz'
    if mode=='run':
        with record.open('xb') as handle:
            np.savez(handle,**raw)
    else:
        with np.load(record) as saved:
            assert set(saved.files)==set(raw)
            for k,v in raw.items():
                eq(v,saved[k],strict=True)
    results,verdict = test.summary(raw)
    write(out/('scores.json' if mode=='run' else 'verified.json'),
          dict(setup=digest(path),raw=digest(record),results=results,decision=verdict))
    print(verdict)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
