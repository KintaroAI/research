"""F00078. Test a longer half-life under otherwise identical document-order learning."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

import ordered_split as ordered
from ordered_split import te, slow

HALF_LIFE=128


@contextmanager
def average_rate(half_life):
    """Only fast.online reads this coefficient in the training path. Restore on exit."""
    if half_life<=0:
        raise ValueError('Expected a positive half-life')
    source=ordered.fast.rc
    previous=source.RATE
    assert previous==1-2**(-1/32)
    try:
        source.RATE=1-2**(-1/half_life)
        yield source.RATE
    finally:
        source.RATE=previous


def same_archive(a,b,fields):
    with np.load(a) as x,np.load(b) as y:
        for field in fields:
            np.testing.assert_array_equal(x[field],y[field])


def check_states(a,b):
    """Compare Live, its optimizer and clocks. Saved is the intervention."""
    def read(f):
        return torch.load(f,weights_only=True,map_location='cpu')
    x,y=read(a),read(b)
    if isinstance(x,list):
        slow.compare(x[0],y[0])
        old,new=x[1]['model'],y[1]['model']
    else:
        old,new=x.pop('saved'),y.pop('saved')
        slow.compare(x,y)
    assert old.keys()==new.keys() and any(not torch.equal(old[k],new[k]) for k in old)


def comparison(args,ref):
    result=json.loads((args.out/'summary.json').read_text())
    for field in ('script','seed','source','alarm_source','data','schedule','rule'):
        assert ref[field]==result[field]
    report=dict(script=te.digest(Path(__file__).read_bytes()),seed=result['seed'],
                pilot=te.digest((args.pilot/'summary.json').read_bytes()),
                current=te.digest((args.out/'summary.json').read_bytes()),half_life=HALF_LIFE,
                orders={})
    for key in ('SG','GS'):
        old,new=[s['starts'][key] for s in (ref,result)]
        for field in ('alarm','delay','start','parameters','observed','probes'):
            assert old[field]==new[field]
        assert new['autonomous'] and new['delay']<=128
        for stage,fields in [('fork',('signals','local','streaks')),('fixed',('live','choice'))]:
            name=key+'-'+stage
            check_states(args.pilot/(name+'.pt'),args.out/(name+'.pt'))
            same_archive(args.pilot/(name+'.npz'),args.out/(name+'.npz'),fields)
        for tick,probes in ref['arms'][key]['fixed']['probes'].items():
            for p,x in probes.items():
                assert x['live']==result['arms'][key]['fixed']['probes'][tick][p]['live']
        report['orders'][key]=dict(delay=new['delay'],old_fraction=2**(-new['delay']/32),
                new_fraction=2**(-new['delay']/HALF_LIFE),before=ref['decisions'][key],
                after=result['decisions'][key],single_identical=True)
    return report


def experiment(a):
    ref=json.loads((a.pilot/'summary.json').read_text())
    assert ref['script']==te.digest(Path(ordered.__file__).read_bytes())
    if a.action=='page':
        from split_page import render
        render(a.out,'F00078')
    else:
        with average_rate(HALF_LIFE):
            ordered.experiment(a)
    report=comparison(a,ref)
    target=a.out/'comparison.json'
    if a.action=='run':
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    else:
        assert report==json.loads(target.read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('out','base','alarm','pilot'):
        cli.add_argument('--'+name,type=Path,required=True)
    experiment(cli.parse_args())
