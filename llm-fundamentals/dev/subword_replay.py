"""F496. A portable subword QKV pack and a frozen, all-layer cross-check."""
import sys
from pathlib import Path
import numpy as np
import torch

import subword_policy as p
from subword_ranking import compare
from subword_common import bind,digest,load,HERE,write,stream,observations
from subword_model import Reader

SPEC = HERE.parent/'tasks/00484-subword-replay.json'
MODULES = ['subword_replay','subword_ranking','subword_policy','attention_replay','search_tree',
           'recsa_core','test_subword_replay','audit496']
eq = np.testing.assert_array_equal


def inputs(f257,f435):
    setup = bind(f257,SPEC,MODULES)
    scores = load(f435/'verified.json')
    prev = load(f435/'setup.json')
    assert scores==load(f435/'scores.json') and digest(f435/'setup.json')==scores['setup']
    assert all(digest(HERE/(k+'.py'))==v for k,v in prev['code'].items())
    ref = scores['DenseLong']
    assert digest(f435/'DenseLong.npz')==ref['raw']
    terminal = f435/'DenseLong-16384.pt'
    assert digest(terminal)==ref['states'][-1]
    setup.update(f435=digest(f435/'verified.json'),checkpoint=digest(terminal))
    model = Reader().eval().requires_grad_(False)
    model.load_state_dict(torch.load(terminal,weights_only=True,map_location='cpu'))
    model.cuda()
    freq = torch.arange(4096,device='cuda')[:,None]*10000.**(-torch.arange(32,device='cuda')/32)
    model.rot = torch.stack((freq.cos(),freq.sin()))
    def rows(split,n):
        seq = torch.tensor(stream(f257,split)[:n*4096+1].astype('i8'),device='cuda')
        return seq.unfold(0,4097,4096)
    return setup,model,rows('validation',1),rows('report',16)


def capture(model,x,folder,name,verify=False):
    z,pack = p.forward(model,x,'Full',True)
    native = model(x)[0]
    assert torch.equal(native,z)
    files = {}
    for part,item in pack.items():
        target = folder/f'{name}-{part}.npy'
        if verify:
            eq(np.load(target),item,strict=True)
        else:
            assert not target.exists()
            np.save(target,item)
        files[part] = dict(sha256=digest(target),shape=list(item.shape),dtype=str(item.dtype),
                           bytes=target.stat().st_size)
    print('Saved' if not verify else 'Recreated',name,'head data')
    stats,ref = p.screen(pack)
    current = p.alignment(pack,ref)
    return files,{name+'_stats':stats,name+'_reference':ref,name+'_vectorized':current}


def manifest(folder,cases,checkpoint,verify=False):
    data = dict(version=1,cases=cases,model='F435 DenseLong',weights=checkpoint,
                tokens='F257 subword IDs',width=64,precision='FP32',positions=4096)
    target = folder/'manifest.json'
    if verify:
        assert load(target)==data
    else:
        write(target,data)
    for name in cases:
        saved = np.load(folder/f'{name}-qkv.npy',mmap_mode='r')
        for h in range(4):
            for i in range(4):
                query,text = p.cpu.load_head(folder,name,i+1,h+1)
                eq(saved[i,h],query)
                assert text.shape==(4096,)
    return digest(target)


def qualify(out,model,rows,report,setup,f435):
    from test_subword_replay import fixtures
    fixtures()
    x = report[:1,:4096]
    original = np.load(f435/'DenseLong.npz')['4096'][0]
    with torch.autocast('cuda',dtype=torch.bfloat16):
        z = model(x)[0]
        bf = p.price(z,report[0,1:])['bits']
    eq(bf,original)
    drift = p.price(model(x)[0],report[0,1:])['bits'].mean()-original.mean()
    assert abs(drift)<.01
    print('BF16 anchor reproduced. FP32 change in bits',drift)
    x = rows[:1,:4096]
    changed = x.clone()
    changed[:,3053:] = (changed[:,3053:]+907)%10000
    for k in p.ALL:
        a,b = [p.forward(model,v,k) for v in [x,changed]]
        assert torch.equal(a[:3053],b[:3053]) and not torch.equal(a[3053:],b[3053:])
    pilot = out/'pilot'
    pilot.mkdir(exist_ok=False)
    files,_ = capture(model,x,pilot,'validation')
    setup['pilot'] = manifest(pilot,dict(validation=dict(files=files)),setup['checkpoint'])
    setup['observations'] = observations(SPEC,dict(archives=(0,2),historical=(0,2),output=(0,1024),
                              transfer=(0,5),causal=(0,6),rigid=(0,4),pack=(0,16)))
    write(out/'setup.json',setup)
    print('Screen and frozen reader ready')


@torch.inference_mode()
def main(mode,out,f257,f435):
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    setup,model,v,r = inputs(f257,f435)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        qualify(out,model,v,r,setup,f435)
        return
    check = load(out/'setup.json')
    assert all(check[k]==value for k,value in setup.items()) and all(x['value']==0 for x in check['observations'])
    verify = mode=='verify'
    pack = out/'pack'
    pack.mkdir(exist_ok=verify)
    cases,raw = {},dict(target=r[:,1:].cpu().numpy())
    for name,rows in [('validation',v),('report',r)]:
        files,trace = capture(model,rows[:1,:4096],pack,name,verify)
        cases[name] = dict(files=files)
        raw.update(trace)
    assert cases['validation']==load(out/'pilot'/'manifest.json')['cases']['validation']
    md = manifest(pack,cases,setup['checkpoint'],verify)
    for method in p.ALL:
        rows = [p.price(p.forward(model,row[None,:4096],method),row[1:]) for row in r]
        raw.update({method+'_'+k:np.stack([entry[k] for entry in rows]) for k in rows[0]})
        print(method,'bits',raw[method+'_bits'].mean(),flush=True)
    stats = out/'outputs.npz'
    if verify:
        with np.load(stats) as saved:
            assert set(saved.files)==set(raw)
            for k,values in raw.items():
                eq(saved[k],values,strict=True)
    else:
        with stats.open('xb') as file:
            np.savez(file,**raw)
    result = compare(raw)
    print('offline',result['ranking'],'complete',result['forecast']['complete']['order'],result['decision'])
    write(out/('verified.json' if verify else 'scores.json'),
          dict(result,setup=digest(out/'setup.json'),raw=digest(stats),pack=md))


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('run','verify','preflight')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
