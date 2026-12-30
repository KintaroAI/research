"""F314. Rebuild nested draws, transcripts, measurements and both decisions on CPU."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
import torch

from audit257 import digest,load
import audit263
import audit292
import audit296 as base

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00302-subword-dose.json'
FITS = {'Four':4,'Eight':8}


def read(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def extra(draws):
    """An occupancy bit per position. Refill collisions in ascending row order."""
    rng = np.random.default_rng(3141)
    first = draws['pos'].ravel()
    n = first.size
    bit = np.left_shift(np.uint64(1),np.arange(64,dtype=np.uint64))
    occupied = bit[first].copy()
    positions = [first]
    for _ in range(7):
        x = rng.integers(0,64,n)
        blocked = (occupied & bit[x])!=0
        while blocked.any():
            x[blocked] = rng.integers(0,64,int(blocked.sum()))
            blocked = (occupied & bit[x])!=0
        occupied |= bit[x]
        positions.append(x)
    ids = rng.integers(0,10000,n*7).reshape(n,7)
    return dict(pos=np.column_stack(positions),ids=np.column_stack([draws['ids'].ravel(),ids]))


def exposure(train,starts,placements,steps,width):
    """Rebuild raw blocks, then count IDs after applying all substitutions.

    Hash every scheduled row before the first F296 substitution. Only the
    executed prefix counts towards exposure when an arm stops at 10k.
    """
    starts = starts.reshape(-1)
    assert len(starts)==len(placements['pos'])==len(placements['ids'])
    cut = steps*32
    assert 0<cut<=len(starts)
    counts = {k:np.zeros(10000,dtype='i8') for k in ('source','actual','added','removed')}
    counts.update(positions=np.zeros(64,dtype='i8'),changed=0)
    prepared = sha256()
    for begin in range(0,len(starts),16384):
        sl = slice(begin,begin+16384)
        x = train[starts[sl,None]+np.arange(64)]
        pos = placements['pos'][sl,:width]
        ids = placements['ids'][sl,:width]
        rows = np.arange(len(x))
        original = x[rows[:,None],pos]
        n = min(len(x),max(0,cut-begin))
        counts['source'] += np.bincount(x[:n].ravel(),minlength=10000)
        for i in range(width-1,0,-1):
            x[rows,pos[:,i]] = ids[:,i]
        prepared.update(x)
        np.testing.assert_array_equal(x[rows,pos[:,0]],original[:,0])
        x[rows,pos[:,0]] = ids[:,0]
        counts['actual'] += np.bincount(x[:n].ravel(),minlength=10000)
        counts['added'] += np.bincount(ids[:n].ravel(),minlength=10000)
        counts['removed'] += np.bincount(original[:n].ravel(),minlength=10000)
        counts['positions'] += np.bincount(pos[:n].ravel(),minlength=64)
        counts['changed'] += int(np.count_nonzero(ids[:n]!=original[:n]))
    np.testing.assert_array_equal(counts['source']+counts['added']-counts['removed'],counts['actual'])
    assert counts['actual'].sum()==64*cut and counts['positions'].sum()==width*cut
    return counts,prepared.hexdigest()


def relative(lost,previous,correct,first,report):
    level = report['64']
    tokens,spans = level['all'],level['spans']
    return dict(losses=lost<previous,natural=correct>first,
                tokens=tokens['correct']>=tokens['base']-tokens['n']//100,
                exact=spans['correct']>=spans['base']-spans['n']//20)


def changes(before,after):
    return dict(prevented=len(before-after),persistent=len(before&after),
                new=len(after-before),reduction=1-len(after)/len(before))


def check_marker(folder,name,record,p):
    path = folder/(name+'-markers.npz')
    assert digest(path)==record['markers'][name]
    bank = read(path)
    depth = 0 if name=='F259' else 3
    audit292.check_files(bank,depth)
    assert bank['legacy'].shape==(7830,) and bank['legacy'].dtype==np.uint16
    assert bank['legacy'].max()<10000
    metrics,marks = audit292.recount(p,bank)
    arm = record['arms'][name]
    assert metrics==arm['markers'] and base.legacy(p,bank)==arm['legacy']
    assert metrics['primary']['observed']==5239
    streams = record['streams'][name]
    assert len(streams['natural'])==1+depth
    assert all(len(bytes.fromhex(h))==32 for h in [streams['probe'],*streams['natural']])
    return bank,marks


def table(path):
    params = torch.load(path,map_location='cpu',weights_only=True)
    assert all(torch.isfinite(t).all() for t in params.values())
    x = params['base.table.weight']
    assert x.shape==(14098,256)
    return x[:10000].numpy()


def report(path,ids,arm):
    raw = read(path)
    np.testing.assert_array_equal(raw['ids'],ids)
    assert audit263.measure(raw)==arm['report']
    audit263._edges(raw,arm['report']['descent'])
    audit263._recount(raw,arm['report']['levels'])
    return raw['pred']


def bindings(out,f257,f259,f263,f292,f296):
    previous,old = base.bindings(f296,f257,f259,f263,f292)
    result,cfg = load(out/'verified.json'),load(out/'setup.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert cfg['f296']==digest(f296/'verified.json')
    for k in ('f257','f259','f263','f292','numpy','torch','device','starts','rates','draws','legacy'):
        assert cfg[k]==old[k]
    assert old['code'].items()<=cfg['code'].items()
    assert {'audit314','subword_dose','test_subword_dose'}<=cfg['code'].keys()
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    spec = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    gates = spec['input']+spec['control']+spec['measurement']
    for g,row in zip(gates,cfg['observations'],strict=True):
        assert (g['group'],g['metric'])==(row['group'],row['metric'])
        assert g['op']=='==' and g['limit']==row['value']==0 and row['count']>=g['min_count']
    errors = load(out/'agreement.json')
    assert errors.keys()==FITS.keys() and all(0<=x<=1e-5 for x in errors.values())
    for k in ('updates','prepared'):
        assert cfg[k].keys()==FITS.keys()
    for k in ('updates','arms','streams','markers','judgments','damage','files','exposure'):
        assert result[k].keys()==FITS.keys()
    return result,cfg,previous,old


def schedule(out,f257,f263,f296,result,cfg,previous,old,groups):
    # Rebuild the RNG-2631 offsets, cosine schedule and both RNG-2961 draws.
    train,starts,rates,pos,ids = base.inputs(f296,f257,f263,old,previous)
    control = previous['updates']['Uniform']
    assert control['steps']==30000
    base.trace(f296,'Uniform',control,old,f263,starts,rates)
    placements = extra(dict(pos=pos,ids=ids))
    assert sha256(placements['pos']).hexdigest()==cfg['positions']
    assert sha256(placements['ids']).hexdigest()==cfg['values']
    seq = np.arange(960000,dtype='i8').reshape(30000,32)
    for arm,width in FITS.items():
        info = result['updates'][arm]
        assert cfg['updates'][arm]['initial']==old['updates']['Uniform']['initial']
        assert 0<info['seconds']<=5400
        base.trace(out,arm,info,cfg,f263,seq,rates)
        counts,h = exposure(train,starts,placements,info['steps'],width)
        assert h==cfg['prepared'][arm]
        base.check_exposure(out,result,arm,counts,groups)


def main(out,f257,f259,f263,f292,f296):
    result,cfg,previous,old = bindings(out,f257,f259,f263,f292,f296)
    p = read(f292/'panel.npz')
    stream = audit292.source(p,f257)
    groups = audit292.bands(p)
    schedule(out,f257,f263,f296,result,cfg,previous,old,groups)

    ids = stream[768*np.arange(2048)[:,None]+np.arange(64)]
    reference = {'Reference':f263/'Mean','Uniform':f296/'Uniform'}
    first = table(f259/'Mean.pt')
    banks,answers,lost,correct = {},{},{},{}
    for name in ('F259',*reference,*FITS):
        source,record = (out,result) if name in FITS else (f296,previous)
        bank,marks = check_marker(source,name,record,p)
        if name not in FITS:
            banks[name] = bank
        if name=='F259':
            assert cfg['legacy']==previous['streams'][name]['natural'][0]
            np.testing.assert_array_equal(bank['legacy'],bank['natural'][0])
            original = marks
            continue
        path = reference.get(name,out/name)
        last = table(path.with_suffix('.pt'))
        assert not np.array_equal(last,first)
        audit292.check_pair(record['damage'][name],p,original,marks,bank,first,last)
        eligible = groups['primary']
        missing = lost[name] = set(eligible[(original[0][eligible]>=24)&(marks[0][eligible]==0)])
        now = correct[name] = int(marks[2][eligible].sum())
        arm = record['arms'][name]
        pred = answers[name] = report(path.with_suffix('.npz'),ids,arm)
        absolute = base.counts(ids,answers['Reference'],pred,groups)
        assert absolute==arm['tokens']
        if name=='Reference':
            assert len(missing)==old['card']['losses']==813
            assert arm['report']==load(f263/'verified.json')['arms']['Mean']
            continue
        assert arm['change']==changes(lost['Reference'],missing)
        steps = record['updates'][name]['steps']
        gate = base.decision(steps,len(lost['Reference']),len(missing),now,absolute)
        if name=='Uniform':
            assert len(missing)==274
        else:
            one = base.counts(ids,answers['Uniform'],pred,groups)
            assert arm['uniform']==one and arm['change_one']==changes(lost['Uniform'],missing)
            checks = relative(len(missing),len(lost['Uniform']),now,correct['Uniform'],one)
            gate.update(relative=checks,prefer=all(gate['checks'].values()) and all(checks.values()))
        assert gate==record['judgments'][name]
    base.cross_card(old,p,banks,f292)
    assert result['decision']==result['judgments']['Four']['decision']
    print('F314 CPU recount passed. Primary',result['decision'],'losses',
          {k:len(x) for k,x in lost.items()},'natural',correct)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==7
    main(*map(Path,sys.argv[1:]))
