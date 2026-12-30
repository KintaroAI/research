"""F297. Frozen F285 features with independently fitted CPU compatibility probes."""
from pathlib import Path
import sys

import numpy as np
import tokenizers
import torch

from bridge_probe import vectors
import handoff_panel as cases
import handoff_search as old
import roleprobe_panel as panel
import roleprobe_score as score
import subword_handoff as writers
import subword_open as reader
from subword_common import HERE,bind,digest,load,observations,write
from subword_consequence import key_wire

SPEC = HERE.parent/'tasks/00285-subword-roleprobe.json'
MODULES = [*writers.MODULES,'roleprobe_panel','roleprobe_score','subword_roleprobe',
           'test_subword_roleprobe','audit297']


def inputs(f257,f258,f263,f283,f284,f285):
    meta = bind(f257,SPEC,MODULES)
    assert '4090' in meta['device']
    meta['tokenizers'] = tokenizers.__version__
    for number,path in [(258,f258),(263,f263),(283,f283),(284,f284),(285,f285)]:
        rec,cfg = load(path/'verified.json'),load(path/'setup.json')
        assert rec==load(path/'scores.json')
        assert (rec['training'] if number==258 else rec)['setup']==digest(path/'setup.json')
        for key in ('f257','f258','f263','f283','f284'):
            if key in cfg and key in meta:
                assert meta[key]==cfg[key]
        for key,h in cfg['code'].items():
            if key in meta['code']:
                assert meta['code'][key]==h
        meta['f'+str(number)] = digest(path/'verified.json')
        if number==258:
            assert digest(path/'terminal.pt')==rec['training']['weights']
        elif number==263:
            assert digest(path/'Mean.pt')==rec['updates']['Mean']['weights']
        elif number==283:
            assert digest(path/'maps-8192.pt')==rec['training']['weights']['8192']
        elif number==284:
            for arm in old.ARMS:
                assert digest(path/(arm+'.pt'))==rec['training'][arm]['weights']
        else:
            assert cfg['device']==meta['device']
            for name,h in rec['raw'].items():
                assert digest(path/(name+'.npz'))==h
    with np.load(f285/'panel.npz') as f:
        archive = dict(f)
    fit,pieces = panel.generate(f257,archive)
    for side in panel.SIZES:
        fit[side+'text'] = np.array([b''.join(pieces[i] for i in seq) for seq in fit[side]])
    return meta,archive,fit,pieces


@torch.no_grad()
def capture(rows,f258,f263,f283,f284):
    """No actor, ordering or role metadata reaches a frozen writer."""
    assert set(rows)==set(panel.SIZES)
    dense,original,fixed,live = writers.models(f258,f263,f283,f284)
    bank = {name:{} for name in old.READERS}
    for side,ids in rows.items():
        bank['F258'][side] = reader.language(dense,ids)[1]
        root = bank['F263'][side] = reader.send(original,ids,16)[0]
        for arm in old.ARMS:
            bank['F283'+arm][side] = key_wire(fixed[arm],root)
            packet = bank['Root'+arm][side] = reader.send(live[arm].tree,ids,16)[0]
            bank['F284'+arm][side] = key_wire(live[arm].key,packet)
    return bank


def preflight(out,meta,archive,fit,pieces,f258,f263,f283,f284,f285):
    out.mkdir(parents=True,exist_ok=True)
    lex = old.lexical_rows(archive,pieces,cases.Parser(pieces))
    for sides in ('qp','qe'):
        old.analytic(archive,old.controls(archive,lex,sides))
    score.controls(fit,archive)
    archive_check = capture({k:archive[k] for k in panel.SIZES},f258,f263,f283,f284)
    for name,values in archive_check.items():
        with np.load(f285/('keys-'+name+'.npz')) as existing:
            for s,k in values.items():
                np.testing.assert_array_equal(k,existing[s])
    n = dict(sources=6,fit=17920,folds=8,writers=11,isolation=8,shuffle=8,
             oracle=1536,artificial=8,decision=7)
    meta['observations'] = observations(SPEC,{k:(0,v) for k,v in n.items()})
    write(out/'setup.json',meta)
    print('All 11 F285 writers replayed Q, P and E. Synthetic controls passed in every held fold.')


def features(name,data):
    out = {}
    for key,rows in data.items():
        values = rows.astype('f8') if name=='F258' else vectors(rows)
        assert np.isfinite(values).all()
        out[key] = values
    return out


def main(mode,out,f257,f258,f263,f283,f284,f285):
    assert mode in ('preflight','run','verify')
    torch.set_float32_matmul_precision('highest')
    setup,archive,fit,pieces = inputs(f257,f258,f263,f283,f284,f285)
    if mode=='preflight':
        return preflight(out,setup,archive,fit,pieces,f258,f263,f283,f284,f285)
    known = load(out/'setup.json')
    assert known.pop('observations') and known==setup
    verify = mode=='verify'
    files = dict(fit=reader.store(out,'fit',fit,verify))
    raw = capture({s:fit[s] for s in panel.SIZES},f258,f263,f283,f284)
    torch.cuda.empty_cache()
    print('Frozen key extraction complete. Fitting the CPU probes.',flush=True)
    previous = {}
    for tag in ('main','event'):
        with np.load(f285/('scores-'+tag+'.npz')) as f:
            previous[tag] = {k:v for k,v in f.items() if k.endswith('_roles')}
    scores,weights,rows = {},{},{}
    for name in old.READERS:
        keys = raw.pop(name)
        files['keys-'+name] = reader.store(out,'keys-'+name,keys,verify)
        with np.load(f285/('keys-'+name+'.npz')) as f:
            test = features(name,f)
        data,scores[name],weights[name],rows[name] = score.evaluate(
            fit,archive,features(name,keys),test,previous,name)
        files['scores-'+name] = reader.store(out,'scores-'+name,data,verify)
        print(name,{regime:{key:round(cell['estimate'],4)
            for key,cell in record['main'].items() if key in ('raw','linear','factored')}
            for regime,record in scores[name].items()},flush=True)
    effects = score.effects(rows)
    primary = scores[score.PRIMARY]['held']['main']['factored']
    result = dict(setup=digest(out/'setup.json'),raw=files,readers=scores,weights=weights,
                  effects=effects,decision=primary['decision'],
                  matched_advantage=effects['factored']['F284Shift']['ci95'][0]>0)
    if verify:
        assert result==load(out/'scores.json')
        write(out/'verified.json',result)
    else:
        write(out/'scores.json',result)
    print('F284 Synopsis, held actors',primary)


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    main(sys.argv[1],*map(Path,sys.argv[2:]))
