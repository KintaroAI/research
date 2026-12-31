"""F577. Different stories, same conditional openings with a two-thirds contribution."""
from pathlib import Path
import sys
import torch
import numpy as np
import recsa_protected as previous
import recsa_contstory as src
import recsa_contcheck as source
import recsa_contpilot as old
import recsa_grid as grid
import recsa_damped_search as search
import recsa_damped_read as read
import recsa_damped_score as score
import recsa_damped_pilot as pilot
from test_recsa_damped import cases
from subword_common import HERE,digest,load,write,observations,vector

SPEC = HERE.parent/'tasks/00565-recsa-damped.json'
CODE = ('recsa_damped','recsa_damped_pilot','recsa_damped_read','recsa_damped_score',
        'recsa_damped_search','test_recsa_damped','audit577')
F558 = 'exp_00558/001_protected'
F568 = 'exp_00568/001_headcache'


def inputs(root):
    earlier = root/F558
    reader,locator,panel,_,cfg = previous.load_data(earlier,root)
    locator = locator.to('cuda:1')
    for path,name in [(earlier,'f558'),(root/F568,'f568')]:
        proof = load(path/'verified.json')
        recorded = load(path/'setup.json')
        assert proof==load(path/'scores.json') and proof['setup']==digest(path/'setup.json')
        for file,h in proof['files'].items():
            f = file if file.endswith('.npz') else file+'.npz'
            assert digest(path/f)==h
        if name=='f558':
            assert all(recorded[k]==v for k,v in cfg.items() if k!='device')
            assert recorded['device']==torch.cuda.get_device_name(1)
        for k,h in recorded['code'].items():
            assert digest(HERE/(k+'.py'))==h
            cfg['code'][k] = h
        cfg[name] = digest(path/'verified.json')
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    cfg.update(locator_device=torch.cuda.get_device_name(1),spec_sha256=digest(SPEC))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in CODE})
    refs = {}
    for tag in src.GROUPS:
        with np.load(earlier/(tag+'.npz')) as r:
            refs[tag] = {k:r[k] for k in ('address','key_hash','query_hash')}
    return reader,locator,panel,refs,cfg


def forecasts(reader,x,at):
    fields,samples = [],{}
    for i in range(0,len(x),4):
        s = slice(i,i+4)
        history = old.gpu(x[s,:src.N])
        sample = i in (0,1024)
        z,code,raw = read.forecasts(reader,history,old.gpu(at[s]),sample=sample)
        packed = score.pack(z,old.gpu(x[s,-src.COUNT:]),code)
        short = at[s]>=15360
        for j in (1,2):
            src.EQ(packed['raw'][:,1+j][short],packed['raw'][:,1][short])
            src.EQ(packed['normal'][:,1+j][short],packed['normal'][:,1][short])
        fields.append(packed)
        if sample:
            samples['z'+str(i)] = z[0].view(torch.uint16).cpu().numpy()
            samples['v'+str(i)] = raw.view(torch.uint16).cpu().numpy()
        if (i+4)%256==0:
            print('reader histories',i+4,flush=True)
    return dict(grid.prev.join(fields),**samples)


@torch.no_grad()
def main(mode,out,root):
    assert __debug__ and mode in ('preflight','run','verify')
    initial,verify = mode=='preflight',mode=='verify'
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.54,0)
    torch.cuda.set_per_process_memory_fraction(.16,1)
    reader,locator,panel,refs,cfg = inputs(root)
    print('F577 locator',cfg['locator_device'],'reader',cfg['device'],flush=True)
    models = (reader,locator)
    snapshots = [vector(m) for m in models]
    def untouched():
        for m,v in zip(models,snapshots,strict=True):
            assert torch.equal(vector(m),v)
    if not initial:
        setup = load(out/'setup.json')
        assert all(setup[k]==v for k,v in cfg.items())
        assert setup['pilot']==digest(out/'pilot.npz')
        assert all(v['value']==0 for v in setup['observations'])
    if initial or verify:
        lex = dict(np.load(root/src.F534/'lex.npz'))
        support = source.check(root/F558,root,panel,lex)
        assert support==load(root/F558/'setup.json')['pilot']['support']
        benefit,checks,fields = pilot.qualify(reader,locator,panel,lex,refs)
        out.mkdir(exist_ok=True,parents=True)
        proofs = {}
        grid.store(out,'pilot',fields,verify,proofs)
        cfg.update(oracle=benefit,drift=checks,support=support,pilot=proofs['pilot.npz'])
        cfg['observations'] = observations(SPEC,dict(archives=(0,2),histories=(0,2048),
             pilot=(int(min(benefit.values())<.10),64),search=(0,384),cache=(0,2),
             replay=(int(not old.equivalent(checks)),1536),future=(0,12),protection=(0,10000),
             decisions=(0,cases())))
        untouched()
        if initial:
            write(out/'setup.json',cfg)
            print('F577 qualification',cfg['observations'],flush=True)
            return
        assert cfg==setup
    files,records,index = {},{},{}
    for tag in src.GROUPS:
        if tag=='Intact':
            src.EQ(panel[tag][:,:src.BANK],panel['Removed'][:,:src.BANK])
            src.EQ(panel[tag][:,-160:],panel['Removed'][:,-160:])
            index[tag] = index['Removed']
            search.reference(refs[tag],index[tag],slice(None))
            continue
        print('indexing',tag,flush=True)
        lookup = index[tag] = search.panel_search(locator,panel[tag][128:],refs[tag])
        grid.store(out,tag+'-search',lookup,verify,files)
    src.EQ(index['Interrupted']['query_hash'],index['Removed']['query_hash'])
    for tag in src.GROUPS:
        print('reading',tag,flush=True)
        data = records[tag] = forecasts(reader,panel[tag][128:],index[tag]['at'])
        grid.store(out,tag+'-outputs',data,verify,files)
        cost = score.costs(data)
        print(tag,'savings',(cost[:,:1]-cost[:,1:]).mean((0,2)),flush=True)
    untouched()
    report = score.evaluate(panel,records)
    report.update(files=files,setup=digest(out/'setup.json'))
    if verify:
        assert report==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),report)
    print('F577',report['decision'],report['criteria'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
