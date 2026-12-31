"""F564. Replay the reader on a fixed clock that does not know resumption time."""
from pathlib import Path
import sys
import numpy as np
import torch
from subword_common import HERE,load,write,digest,observations,vector
from recsa_mining import save
from recsa_protected import load_data
from recsa_reconnect_read import pilot
from recsa_phase_data import eq,GROUPS,timeline,original
from recsa_phase_read import read
from recsa_phase_score import measures,crop

SPEC=HERE.parent/'tasks/00552-recsa-phase.json'
EXTRA=('recsa_phase recsa_phase_read recsa_phase_data recsa_phase_score test_recsa_phase '
       'audit564 recsa_lookback_policy audit558').split()


def qualify(lm,locator,panel,roads,refs):
    from test_recsa_phase import tests
    tests()
    quality=pilot(lm,panel)
    for tag in GROUPS:
        r=read(lm,locator,roads[tag][128:160],np.full(32,384),True)
        f=refs[tag]
        eq(r['address'][:,8:12],f['address'][:32])
        for k in ('Tree','Local32','Local512','Local96','V96','V512','Local','History','Always',
                  'History_calls','Equal_calls'):
            eq(r[k][2::4],f[k][:32])
        print('F564 aligned forecasts and prices match',tag,flush=True)
    return quality


@torch.no_grad()
def main(mode,out,root):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.225)
    out.mkdir(exist_ok=True,parents=True)
    base=root/'exp_00558/001_protected'
    lm,locator,panel,_,cfg=load_data(base,root)
    refs,cfg['f563']=original(root)
    roads,end,left=timeline(panel,root,cfg)
    cfg.update(spec_sha256=digest(SPEC),f558=digest(base/'verified.json'))
    cfg['code'].update({k:digest(HERE/(k+'.py')) for k in EXTRA})
    assert load(SPEC)['plan_sha256']==digest(SPEC.with_suffix('.md'))
    path=out/'setup.json'
    old=[vector(m) for m in (lm,locator)]
    if mode=='preflight':
        cfg['pilot']=qualify(lm,locator,panel,roads,refs)
        cfg['observations']=observations(SPEC,dict(bindings=(0,3),histories=(0,2176),pilot=(0,128),
                                   identity=(0,96),timing=(0,16),statistics=(0,10)))
        write(path,cfg)
        print('F564 passed',cfg['pilot'])
        return
    prior=load(path)
    assert all(prior[k]==v for k,v in cfg.items()) and all(r['value']==0 for r in prior['observations'])
    verify=mode=='verify'
    raw={}
    for tag in GROUPS:
        print('Reading',tag,flush=True)
        r=read(lm,locator,roads[tag][128:],end[128:])
        eq(crop(r['target'],end[128:]-128),panel['target'][128:])
        r.update(end=end[128:],left=left[128:])
        raw[tag]=r
    for m,v in zip((lm,locator),old):
        assert torch.equal(vector(m),v)
    stats=measures(raw,refs,end[128:],left[128:],panel['source'][128:])
    stats.update(files={tag:save(out/(tag+'.npz'),x,verify) for tag,x in raw.items()},setup=digest(path))
    print(stats['decision'],stats['gate'],stats['ci'])
    if verify:
        assert stats==load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),stats)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:4]))
