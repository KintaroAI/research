"""F543. Continuous causal replay across intact, interrupted and missing sources."""
from pathlib import Path
import sys
import numpy as np
import torch

import recsa_contstory as src
import recsa_contindex as index
import recsa_contread as read
import recsa_contmeasure as score
import recsa_contcheck as check
import recsa_contpilot as pilot
import recsa_wordtrain as train
import recsa_words as before
import recsa_eval as ev
from recsa_mining import save
from subword_common import bind,digest,load,write,observations,vector,HERE,fingerprint

SPEC = HERE.parent/'tasks/00531-recsa-continuous.json'
CODE = ('recsa_continuous','recsa_contstory','recsa_contcheck','recsa_contindex',
        'recsa_contread','recsa_contmeasure','recsa_contpilot','test_recsa_continuous',
        'audit543','audit444','recsa_partition','audit541_precision')
CHUNK = 32
MATCHES = ('Interrupted','Removed')
REUSED = ('count','levels','nodes','at','cos','work')


def inputs(out,root,cache):
    f534,f541 = root/src.F534,root/src.F541
    cfg = bind(src.path(root,257),SPEC,CODE)
    previous = before.inputs(f534,root,cache)
    at = load(f534/'setup.json')
    assert all(at[k]==v for k,v in previous.items())
    info = load(f541/'setup.json')
    assert info['f534']==digest(f534/'verified.json')
    for k,h in info['code'].items():
        assert digest(HERE/(k+'.py'))==h
        cfg['code'][k] = h
    for k,folder in [('f534',f534),('f541',f541)]:
        ref = load(folder/'verified.json')
        assert ref==load(folder/'scores.json') and ref['setup']==digest(folder/'setup.json')
        assert ref['Transfer']['raw']==digest(folder/'Transfer.npz')
        assert set(ref['decision'].values())=={'success'}
        cfg[k] = digest(folder/'verified.json')
    ref = load(f534/'verified.json')
    assert ref['training']['Hard']['weights'][-1]==digest(f534/'Hard-4096.pt')
    assert digest(f534/'panel.npz')==load(f534/'source.json')['files']['panel.npz']
    assert previous['f435']==digest(src.path(root,435)/'verified.json')
    origin = load(out/'source.json')
    assert all(origin[k]==v for k,v in src.spec(root).items())
    assert origin['rows']==digest(out/'rows.json') and origin['panel']==digest(out/'panel.npz')
    cfg.update(f435=previous['f435'],manifest=previous['manifest'],source=digest(out/'source.json'))
    return cfg


def join(items):
    return {k:np.concatenate([item[k] for item in items]) for k in items[0]}


def searches(out,locator,lex,panel,verify):
    hashes,metadata = {},{}
    for name in MATCHES:
        data = []
        for i in range(0,src.REPORT,CHUNK):
            j = src.PILOT+i
            entry = index.lookup(locator,lex,panel[name][j:j+CHUNK])
            path = out/f'{name}-{i:04d}.npz'
            hashes[path.name] = save(path,entry,verify)
            data.append({k:entry[k] for k in REUSED})
            if (i+CHUNK)%256==0:
                print(name,'indexed',i+CHUNK,flush=True)
        metadata[name] = join(data)
    metadata['Intact'] = metadata['Removed']
    return hashes,metadata


def reading(reader,x,at):
    rows,examples = [],[]
    for i in range(0,len(x),pilot.BATCH):
        sl = slice(i,i+pilot.BATCH)
        tokens = pilot.gpu(x[sl,:src.N])
        z = read.forecasts(reader,tokens,pilot.gpu(at[sl]))
        assert z.dtype==torch.bfloat16
        predictions,guarded = score.forecast(z)
        # Only here do costs see each true successor.
        account = score.cost(z,pilot.gpu(x[sl,-src.COUNT:]),predictions,guarded)
        binary = z.view(torch.uint16).cpu().numpy()
        account['hash'] = np.array([fingerprint(row) for row in binary])
        if i%512==0:
            examples.append(pilot.cpu(z[0]))
        rows.append(account)
        del guarded,predictions,z
        if (i+pilot.BATCH)%128==0:
            print('read',i+pilot.BATCH,'whole stories',flush=True)
    return join(rows),dict(sample=np.stack(examples))


@torch.no_grad()
def main(mode,out,root,cache):
    assert __debug__ and mode in ('preflight','run','verify')
    preflight,verify = mode=='preflight',mode=='verify'
    if preflight:
        src.prepare(out,root)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.38)
    cfg = inputs(out,root,cache)
    if not preflight:
        initial = load(out/'setup.json')
        assert all(initial[k]==v for k,v in cfg.items())
        assert initial['pilot']==digest(out/'pilot.npz')
        assert verify or all(o['value']==0 for o in initial['observations'])
    panel = dict(np.load(out/'panel.npz'))
    lex = dict(np.load(root/src.F534/'lex.npz'))
    reader = ev.load_reader(src.path(root,435)/'DenseLong-16384.pt')
    locator = train.frozen(root)
    state = torch.load(root/src.F534/'Hard-4096.pt',map_location='cpu',weights_only=True)
    assert torch.equal(locator.words.cpu(),state['words'])
    locator.load_state_dict(state)
    snapshots = [vector(m) for m in (reader,locator)]

    def check_frozen():
        for m,old in zip((reader,locator),snapshots,strict=True):
            assert torch.equal(vector(m),old)

    if preflight or verify:
        support = check.check(out,root,panel,lex)
        oracle,drift,controls = pilot.controls(root,reader,locator,panel,lex)
        cfg.update(oracle=oracle,drift=drift,support=support,pilot=save(out/'pilot.npz',controls,verify))
        cfg['observations'] = observations(SPEC,dict(archives=(0,4),alignment=(0,src.PILOT+src.REPORT),
             support=(0,support['events']),oracle=(int(min(oracle.values())<.10),64),
             replay=(int(not pilot.equivalent(drift)),1152),hidden=(0,12),search=(0,384),
             floor=(0,10000),thresholds=(0,score.fixtures())))
        check_frozen()
        if preflight:
            write(out/'setup.json',cfg)
            print('F543 setup gates',cfg['observations'],flush=True)
            return
        assert cfg==initial and all(o['value']==0 for o in cfg['observations'])
    hashes,meta = searches(out,locator,lex,panel,verify)
    selected = slice(src.PILOT,None)
    y,cue,held = [panel[k][selected] for k in ('target','cue','held')]
    hits = index.correct(panel['Interrupted'][selected],panel['source'][selected],y,cue,
                         meta['Interrupted']['at'],lex)
    assert not np.any(hits&~(cue[:,None,:]>=0))
    records = {}
    for group in src.GROUPS:
        print(group,'reader',flush=True)
        entry = meta[group]
        costs,examples = reading(reader,panel[group][selected],entry['at'])
        records[group] = dict(entry,**costs)
        name = group+'-scores.npz'
        hashes[name] = save(out/name,dict(records[group],**examples),verify)
        delta = costs['loss'][:,0:1]-costs['loss']
        print(group,'mean savings',delta.mean((0,2)),flush=True)
    check_frozen()
    hashes['hits.npz'] = save(out/'hits.npz',dict(hits=hits),verify)
    result = score.summary(y,cue,held,hits,records)
    result.update(setup=digest(out/'setup.json'),files=hashes)
    if verify:
        assert result==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),result)
    print('F543',result['decision'],flush=True)


if __name__=='__main__':
    main(sys.argv[1],*map(Path,sys.argv[2:]))
