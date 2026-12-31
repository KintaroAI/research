"""F552. Compare three ways of dropping the lexical dependency on F543."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_continuous as prev
import recsa_contstory as src
import recsa_gridindex as grid
import recsa_gridpilot as pilot
import recsa_gridread as read
import recsa_gridscore as score
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00540-recsa-grid.json'
CODE = ('recsa_grid','recsa_gridindex','recsa_gridpilot','recsa_gridread',
        'recsa_gridscore','test_recsa_grid','audit552')
F543 = 'exp_00543/001_continuous'
CHUNK = 32


def inputs(old,root,cache):
    cfg = prev.inputs(old,root,cache)
    archived = load(old/'setup.json')
    assert all(archived[k]==v for k,v in cfg.items())
    ref = load(old/'verified.json')
    assert ref==load(old/'scores.json') and ref['setup']==digest(old/'setup.json')
    assert set(ref['decision'].values())=={'success'}
    assert digest(old/'pilot.npz')==archived['pilot']
    assert all(digest(old/file)==h for file,h in ref['files'].items())
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    cfg.update(f543=digest(old/'verified.json'),f543_spec=cfg['spec_sha256'],spec_sha256=digest(SPEC))
    word = {}
    fields = ('raw','peak','normal','top','loss','at','count','nodes','work')
    for group in src.GROUPS:
        with np.load(old/(group+'-scores.npz')) as raw:
            word[group] = {k:raw[k] for k in fields}
        entry = word[group]
        for j in range(3):
            a = (entry['normal'][:,j]-entry['raw'][:,j])/np.log(2.)
            np.testing.assert_allclose(a,entry['loss'][:,j],rtol=0.,atol=2.e-11)
        assert ref[group]['tree']==int(entry['work'].sum())
        assert ref[group]['nodes']==int(entry['nodes'].sum())
        for i,name in enumerate(['Age4','Scan','Tree','ScanFloor','TreeFloor']):
            gain = entry['loss'][:,0]-entry['loss'][:,i]
            assert abs(gain.mean()-ref[group][name]['saved'][0])<1.e-12
    return cfg,word


def store(out,name,record,verify,files):
    path = out/(name+'.npz')
    if verify:
        with np.load(path) as old:
            assert set(old.files)==set(record)
            for k,v in record.items():
                src.EQ(v,old[k])
    else:
        assert not path.exists()
        np.savez_compressed(path,**record)
    files[path.name] = digest(path)


def search(out,model,panel,lex,word,verify,files):
    data = {}
    for group in prev.MATCHES:
        search_data = data[group] = {}
        x = panel[group][src.PILOT:]
        for name in grid.ARMS:
            rows,samples = [],{}
            for i in range(0,len(x),CHUNK):
                sl = slice(i,i+CHUNK)
                if name=='Fixed':
                    inputs = [grid.fixed(line) for line in x[sl]]
                else:
                    inputs = grid.inputs(x[sl],name,word[group]['count'][sl],lex)
                found,sample = grid.lookup(model,inputs)
                rows.append(found)
                if i%grid.SAMPLE==0:
                    samples.update({k+str(i):v for k,v in sample.items()})
                if (i+CHUNK)%512==0:
                    print('indexed',group,name,i+CHUNK,flush=True)
            combined = search_data[name] = prev.join(rows)
            store(out,group+'-'+name,dict(combined,**samples),verify,files)
        src.EQ(search_data['Grid']['count'],word[group]['count'])
        src.EQ(search_data['Visible']['count'],word[group]['count'])
        src.EQ(search_data['Fixed']['query_hash'],search_data['Visible']['query_hash'])
    for name in grid.ARMS:
        src.EQ(data['Interrupted'][name]['query_hash'],data['Removed'][name]['query_hash'])
    data['Intact'] = data['Removed']
    return data


def forecast(reader,x,earlier,centers):
    accumulated = []
    examples = {}
    for i in range(0,len(x),4):
        sl = slice(i,i+4)
        ids = prev.pilot.gpu(x[sl,:src.N])
        pos = prev.pilot.gpu(centers[sl])
        z = read.forecasts(reader,ids,pos)
        values,guarded = read.forecast(z)
        before = {k:v[sl] for k,v in earlier.items()}
        targets = prev.pilot.gpu(x[sl,-src.COUNT:])
        packed = read.pack(z,targets,values,before)
        actual = -guarded.gather(-1,targets[:,None,:,None].expand(-1,3,-1,-1))[...,0].log2()
        np.testing.assert_allclose(actual.cpu().numpy(),read.costs(packed,before)[:,3:],rtol=0.,atol=2.e-11)
        accumulated.append(packed)
        if i in (0,1024):
            examples[f'z{i}'] = z[0].view(torch.uint16).cpu().numpy()
        del values,guarded,z
        if (i+4)%256==0:
            print('reader histories',i+4,flush=True)
    return prev.join(accumulated),examples


@torch.no_grad()
def main(mode,out,root,cache):
    assert __debug__ and mode in ('preflight','run','verify')
    initial,verify = mode=='preflight',mode=='verify'
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.54)
    before = root/F543
    cfg,word = inputs(before,root,cache)
    if not initial:
        prior = load(out/'setup.json')
        assert all(prior[k]==v for k,v in cfg.items())
        assert prior['pilot']==digest(out/'pilot.npz')
        assert all(o['value']==0 for o in prior['observations'])
    lex = dict(np.load(root/src.F534/'lex.npz'))
    panel = dict(np.load(before/'panel.npz'))
    reader = prev.ev.load_reader(src.path(root,435)/'DenseLong-16384.pt')
    locator = prev.train.frozen(root)
    trained = torch.load(root/src.F534/'Hard-4096.pt',map_location='cpu',weights_only=True)
    assert torch.equal(locator.words.cpu(),trained['words'])
    locator.load_state_dict(trained)
    snapshots = [vector(m) for m in (reader,locator)]

    def unchanged():
        for m,old in zip((reader,locator),snapshots,strict=True):
            assert torch.equal(vector(m),old)

    if initial or verify:
        controls,fields = pilot.qualify(before,root,reader,locator,panel,lex,word)
        out.mkdir(exist_ok=True,parents=True)
        proofs = {}
        store(out,'pilot',fields,verify,proofs)
        cfg.update(controls,pilot=proofs['pilot.npz'])
        cfg['observations'] = observations(SPEC,dict(archives=(0,3),positions=(0,2048),
             pilot=(int(min(cfg['oracle'].values())<.10),64),
             replay=(int(not prev.pilot.equivalent(cfg['drift'])),1536),
             visible=(0,12),ranking=(0,1152),projection=(0,10000),decisions=(0,score.fixtures())))
        unchanged()
        if initial:
            write(out/'setup.json',cfg)
            print('F552 qualification',cfg['observations'],flush=True)
            return
        assert cfg==prior
    files = {}
    loc = search(out,locator,panel,lex,word,verify,files)
    outcomes = {}
    for group in src.GROUPS:
        print('reading',group,flush=True)
        centers = np.stack([loc[group][k]['at'] for k in grid.ARMS],axis=1)
        results,examples = forecast(reader,panel[group][src.PILOT:],word[group],centers)
        store(out,group+'-outputs',dict(results,**examples),verify,files)
        outcomes[group] = results
        gains = word[group]['loss'][:,:1]-read.costs(results,word[group])
        print(group,'savings',gains.mean((0,2)),flush=True)
    unchanged()
    report = score.evaluate(panel,lex,word,loc,outcomes)
    report.update(files=files,setup=digest(out/'setup.json'))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('F552',report['decision'],report['criteria']['Fixed'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
