"""F316. CPU-only recount using the F302 dual equations and literal parser."""
from pathlib import Path
import sys

import numpy as np

from audit257 import digest,load
import audit302 as old

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00304-subword-doseroles.json'
FITS = ('Four','Eight')
SUFFIXES = ('packets','fit','fields','margins','votes')


def bindings(out,f257,f263,f285,f296,f297,f300,f302,f314):
    reference,prior = old.bindings(f302,f257,f263,f285,f296,f297,f300)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    old.markers(f296,prior[296],pieces,reference['markers'])
    cfg,result = load(out/'setup.json'),load(out/'verified.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    spec = load(SPEC)
    assert cfg['spec_sha256']==digest(SPEC) and spec['plan_sha256']==digest(SPEC.with_suffix('.md'))
    gates = spec['input']+spec['control']+spec['measurement']
    for rule,value in zip(gates,cfg['observations'],strict=True):
        assert (rule['group'],rule['metric'])==(value['group'],value['metric'])
        assert rule['op']=='==' and rule['limit']==value['value']==0 and value['count']>=rule['min_count']
    base = load(f302/'setup.json')
    assert cfg['f302']==digest(f302/'verified.json') and cfg['f314']==digest(f314/'verified.json')
    for k in ('device','torch','tokenizers','numpy','f257','f263','f285','f296','f297','f300'):
        assert cfg[k]==base[k]
    assert set(cfg['code'])==set(base['code'])|{'subword_doseroles','audit316','test_subword_doseroles'}
    for k,h in cfg['code'].items():
        assert digest(HERE/(k+'.py'))==h
    assert result['steps']==cfg['steps'] and set(result['steps'])==set(result['arms'])=={'Uniform',*FITS}
    assert result['steps']['Uniform']==reference['steps']['Uniform']==30000
    assert cfg['weights']['Uniform']==base['weights']['Uniform']
    assert result['arms']['Uniform']==reference['arms']['Uniform']
    assert result['arms']['Uniform']['fields']['p']['correct']==1073
    assert set(result['paired'])==set(result['judgments'])==set(FITS)
    assert set(result['raw'])=={name+'-'+suffix for name in FITS for suffix in SUFFIXES}
    for k,h in result['raw'].items():
        assert digest(out/(k+'.npz'))==h
    dose,setup = load(f314/'verified.json'),load(f314/'setup.json')
    assert dose==load(f314/'scores.json') and dose['setup']==digest(f314/'setup.json')
    for k in ('device','f257','f263','f296'):
        assert setup[k]==cfg[k]
    control = load(f296/'setup.json')
    for k in ('f259','f292','starts','rates','draws','legacy'):
        assert setup[k]==control[k]
    markers = {k:reference['markers'][k] for k in ('F259','Reference','Uniform')}
    for arm in FITS:
        assert setup['updates'][arm]['initial']==control['updates']['Uniform']['initial']
        assert result['steps'][arm]==dose['updates'][arm]['steps'] in (10000,30000)
        assert digest(f314/(arm+'.pt'))==cfg['weights'][arm]==dose['updates'][arm]['weights']
        path = f314/(arm+'-markers.npz')
        assert digest(path)==dose['markers'][arm]
        with np.load(path,allow_pickle=False) as f:
            pred = f['pred'].reshape(10000,32)
        counts = (pred==np.arange(10000)[:,None]).sum(1)
        markers[arm] = {w:int(counts[pieces.index((' '+w).encode())]) for w in old.labels.ACTORS}
    assert markers==result['markers']
    return result,pieces


def check_gain(before,after,verdict):
    """Recount strict thresholds with integer net repairs and half-votes."""
    assert before['arguments'].shape==after['arguments'].shape==(3072,)
    assert before['expanded'].shape==after['expanded'].shape==(1536,2,4)
    repairs = int(after['arguments'].sum())-int(before['arguments'].sum())
    votes = int(2*after['expanded'].sum())-int(2*before['expanded'].sum())
    assert verdict['checks']['arguments']==(10*repairs>3072)
    assert verdict['checks']['expanded']==(20*votes>24576)


def main(out,f257,f263,f285,f296,f297,f300,f302,f314):
    result,pieces = bindings(out,f257,f263,f285,f296,f297,f300,f302,f314)
    a = old.read(f285/'panel.npz')
    fit = old.read(f297/'fit.npz')
    old.dual.check_fit(fit,a,f257)
    legacy = old.read(f297/'keys-F263.npz')
    draws = old.dual.draws()
    for name in ('Uniform',*FITS):
        folder = f302 if name=='Uniform' else out
        packets,bank,fields,margins,votes = [old.read(folder/(name+'-'+k+'.npz')) for k in SUFFIXES]
        for k in 'qpe':
            assert bank[k].shape==(len(fit[k]),1024) and packets[k].shape==(len(a[k]),1024)
        report = result['arms'][name]
        assert set(report['weights'])=={f'{h}_{s}' for h in range(8) for s in 'qpe'}
        assert all(len(bytes.fromhex(v))==32 for v in report['weights'].values())
        old.fields(a,packets,fields,pieces,report['fields'])
        old.fidelity(a,packets,report['fidelity'])
        old.replay(a,fit,bank,packets,legacy,margins,votes)
        old.decisions(draws,votes,report)
        rows = old.outcomes(a,draws,fields,votes,report)
        if name=='Uniform':
            before = rows
        else:
            gain = result['paired'][name]
            old.compare(a,draws,before,rows,gain)
            expected = old.judgment(result['steps'][name],gain,report['ordinary']['scores']['Expanded'])
            check_gain(before,rows,expected)
            assert expected==result['judgments'][name]
        print('Checked',name,flush=True)
    assert result['decision']==result['judgments']['Four']['decision']
    print('F316 independent CPU recount passed',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==10
    main(*map(Path,sys.argv[1:]))
