"""F347. Delay elimination of the youngest trees in F341's fixed-cost forest."""
from pathlib import Path
import resource
import time
import sys
import numpy as np

import entry_beam as beam
import entry_probe as probe
import test_subword_entry as checks
import subword_forest as frozen
from subword_countwords import store
from audit257 import load,digest
from subword_holdout import write


HERE=Path(__file__).resolve().parent
SPEC=HERE.parent/'tasks/00335-subword-entry.json'
MODULES=frozen.MODULES|{'entry_beam','entry_probe','subword_entry','test_subword_entry','audit347'}


def inputs(root):
    assert digest(SPEC.with_suffix('.md'))==load(SPEC)['plan_sha256']
    tree=root/'exp_00341/001_forest'
    h=digest(tree/'verified.json')
    assert h=='8496fb9d6d0ae5a1c490ca6ccddaa3546a6a8bc531634e113355555dc9e9fc49'
    record=load(tree/'verified.json')
    assert record==load(tree/'scores.json') and digest(tree/'setup.json')==record['setup']
    for k in ('Regroup','Regroup-paths'):
        assert digest(tree/(k+'.npz'))==record['raw'][k]
    earlier=load(tree/'setup.json')
    meta,src,_,codes,book,q,_,_=frozen.inputs(root)
    assert earlier.pop('observations') and earlier==meta
    cfg=dict(meta,f341=h,spec_sha256=digest(SPEC),code={k:digest(HERE/(k+'.py')) for k in MODULES})
    bank=frozen.base.codec.read(codes,book)[0]
    assert np.isfinite(bank).all() and bank.shape==(98304,512)
    cut,mass=probe.exact(q,bank)
    baseline=dict(np.load(src/'Grouped98304.npz'))
    np.testing.assert_allclose(cut,baseline['cut'],rtol=0,atol=1e-12)
    np.testing.assert_allclose(mass[0].sum(0),record['mass'],rtol=0,atol=1e-9)
    print('Verified full scan and F341. Tail support',mass[:,:,3:].sum(1).tolist())
    return cfg,tree,codes,book,q,bank,cut,mass,baseline


def previous(tree,slots,packed,row):
    with np.load(tree/'Regroup.npz') as z:
        np.testing.assert_array_equal(slots,z['slots'],strict=True)
        np.testing.assert_array_equal(packed,z['packed'],strict=True)
    with np.load(tree/'Regroup-paths.npz') as z:
        for k in ('visits','leaves','scores'):
            np.testing.assert_array_equal(row[k],z[k+'16'],strict=True)


def qualify():
    probe.placements()
    checks.seats()
    checks.route()
    checks.thresholds()
    tests=dict(archives=7,packets=98304,placements=6,baseline=768,route=2,seats=4,support=36,bounds=5)
    return [dict(group=k,count=n,metric='errors',value=0) for k,n in tests.items()]


def main(mode,out,root):
    out.mkdir(parents=True,exist_ok=True)
    pre=mode=='preflight'
    replay=mode=='verify'
    cfg,tree,codes,book,q,bank,cut,mass,baseline=inputs(root)
    cfg['observations']=qualify()
    if not pre:
        assert cfg==load(out/'setup.json')
    logs={k:[] for k in beam.METHODS}
    rows={k:[] for k in (*beam.METHODS,'Grouped')}
    raw={}
    elapsed={}
    for offset in beam.OFFSETS:
        tic=time.monotonic()
        slots,packed=beam.build(bank,offset)
        key='offset'+str(offset)
        elapsed[key]=dict(build=time.monotonic()-tic)
        fields=dict(slots=slots,packed=packed)
        for method in beam.METHODS:
            tic=time.monotonic()
            row=beam.search(q,slots,packed,method)
            row['scores']=frozen.base.use(book,codes,row['leaves'],q)
            elapsed[key][method]=time.monotonic()-tic
            assert np.isfinite(row['scores']).all()
            if offset==0 and method=='Plain':
                previous(tree,slots,packed,row)
                if pre:
                    return write(out/'setup.json',cfg)
            logs[method].append(dict(changes=row['changes'],counts=row['counts']))
            rows[method].append(probe.hits(row['leaves'],row['scores'],cut,offset))
            fields.update({method+'_'+k:v for k,v in row.items()})
        rows['Grouped'].append(probe.hits(baseline['leaves16'],baseline['scores16'],cut,offset))
        raw[key]=store(out,key,fields,replay)[0]
        print('Completed offset',offset,'build and route seconds',round(sum(elapsed[key].values()),2))
    assert beam.forest.stamp(codes)==cfg['packets']
    arrays={k:np.stack(v) for k,v in rows.items()}
    views={k:probe.view(x,mass,logs.get(k)) for k,x in arrays.items()}
    delta={k:probe.compare(arrays['Three']-x,mass) for k,x in arrays.items() if k!='Three'}
    result=dict(setup=digest(out/'setup.json'),decision=probe.decision(delta),raw=raw,views=views,
                support=mass[:,:,3:].sum(1).tolist(),delta=delta)
    if replay:
        assert result==load(out/'scores.json')
    elapsed['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write(out/('replay-time.json' if replay else 'time.json'),elapsed)
    write(out/('verified.json' if replay else 'scores.json'),result)
    print({k:[round(v[t]['estimate'],5) for t in ('late','old','total')] for k,v in views.items()})
    print(result['decision'])


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
