"""F468. Verify dynamic sampling on advancing chronological tree caches."""
from pathlib import Path
import sys
import torch
import numpy as np

import recsa_compact as compact
from recsa_generate import Generator,eager,draws,prefixes,fingerprint,depth,sizes,digest as cells
from subword_common import HERE,load,write,digest,observations,stream


SPEC = HERE.parent/'tasks/00456-recsa-rolling.json'
MODULES = compact.MODULES+['recsa_step','recsa_generate','recsa_rolling','test_recsa_rolling','audit468']
NS = (*compact.before.TEST,262144)


def sources(spec,modules,*args):
    setup,_,models = compact.before.sources(spec,modules,*args[:-2])
    for n,root in zip((456,464),args[-2:]):
        old = load(root/'setup.json')
        score = load(root/'verified.json')
        assert score==load(root/'scores.json') and score['setup']==digest(root/'setup.json')
        assert score['raw']==digest(root/'outputs.npz')
        assert all(setup['code'][k]==v for k,v in old['code'].items())
        assert (score['Learned'] if n==456 else score)['decision']=='success'
        setup['f'+str(n)] = digest(root/'verified.json')
    return setup,models


def shape(n):
    return (1,2048) if n==NS[-1] else (8,256)


def record(x,steps,seed,reader,graph,check):
    noise = draws(seed,steps)
    g = torch.from_numpy(noise).cuda()
    z,ids,suffix,prefix = eager(reader,x,g,True)
    graph.prepare(x,g)
    assert cells(graph.cache,0,graph.start)==prefix
    if not graph.graphs:
        graph.compile()
        assert len(graph.graphs)==len(set(graph.schedule))<=len(sizes(graph.n))
    graph.poison(-11.)
    graph.generate()
    graph.validate(z,ids,suffix,prefix)
    if check:
        graph.rewind()
        graph.poison(19.)
        graph.generate()
        graph.validate(z,ids,suffix,prefix)
        graph.rewind()
        graph.noise[0,(int(ids[0])+1)%10000] = 10000.
        graph.generate()
        assert int(graph.ids[0])==(int(ids[0])+1)%10000
    p,ref,high,_ = eager(reader,x,g,False)
    for raw,chosen in ((z,ids),(p,ref)):
        cpu = (raw.float().cpu().numpy()+noise).argmax(-1)
        np.testing.assert_array_equal(cpu,chosen.cpu().numpy())
        assert torch.isfinite(raw).all()
    result = dict(seed=seed,prefix=prefix,suffix=suffix,wide_state=high,
                  raw=fingerprint([z]),wide=fingerprint([p]),
                  prompt=fingerprint([x[:,:graph.start+1]]),
                  same=prefixes(ids.cpu().numpy(),ref.cpu().numpy()))
    return result,dict(compact=ids.cpu().numpy(),wide=ref.cpu().numpy(),
                       scores=z.view(torch.uint16).cpu().numpy(),
                       reference=p.view(torch.uint16).cpu().numpy())


def layouts(data):
    rows = []
    for n in NS:
        batch,steps = shape(n)
        levels = len(sizes(n))
        assert {depth(i+1,levels) for i in range(n-steps,n)}<=set(range(1,levels+1))
        for i in range(batch):
            start = 65537*i
            assert start+n<=len(data)
            rows.append((n,steps,i,start,468000+len(rows)))
    assert len(rows)==len(set(r[-1] for r in rows))==33
    return rows


def checks(reader,data,items):
    # 65K reaches the 4096-leaf carry.
    n,k,_,at,seed = next(r for r in items if r[0]==65536)
    graph = Generator(reader,n,k)
    x = data[None,at:at+n]
    anchor,_ = record(x,k,seed,reader,graph,True)
    assert prefixes(np.arange(5),np.arange(5))==5
    assert prefixes(np.arange(5),np.array([0,1,4,3,4]))==2
    return dict(anchor=anchor,observations=observations(SPEC,dict(
        archives=(0,2),windows=(0,len(items)),future=(0,2),carries=(0,4),
        sampling=(0,2),budget=(0,5))))


def main(mode,out,*args):
    setup,models = sources(SPEC,MODULES,*args)
    reader = models['Learned']
    data = torch.tensor(stream(args[0],'report')[:8*65537].astype('i8'),device='cuda')
    items = layouts(data)
    out.mkdir(exist_ok=True,parents=True)
    if mode=='preflight':
        write(out/'setup.json',dict(setup,**checks(reader,data,items)))
        print('Checked 33 windows, independent samples and all four cascades.')
        return
    gate = load(out/'setup.json')
    assert all(gate[k]==v for k,v in setup.items()) and all(o['value']==0 for o in gate['observations'])
    table,archive = {},{}
    for n in NS:
        _,k = shape(n)
        graph = Generator(reader,n,k)
        rows = []
        for current,steps,i,start,seed in items:
            if current!=n:
                continue
            x = data[None,start:start+n]
            item,raw = record(x,k,seed,reader,graph,i==0)
            if i==0 and n==65536:
                assert gate['anchor']==item
            rows.append(dict(item,start=start))
            archive.update({f'{n}_{i}_{key}':value for key,value in raw.items()})
        same = {str(m):sum(int(r['same']>=m) for r in rows) for m in (16,64,256,k)}
        print(mode,n,len(graph.graphs),same,[r['same'] for r in rows],flush=True)
        table[str(n)] = dict(graphs=len(graph.graphs),samples=k,matched=same,windows=rows)
        del graph
    path = out/'outputs.npz'
    if mode=='verify':
        saved = np.load(path)
        assert set(saved.files)==set(archive)
        for key,v in archive.items():
            np.testing.assert_array_equal(v,saved[key])
    else:
        assert mode=='run'
        np.savez(path,**archive)
    result = dict(decision='success',table=table,setup=digest(out/'setup.json'),raw=digest(path))
    write(out/('verified.json' if mode=='verify' else 'scores.json'),result)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
