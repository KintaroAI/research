"""F00084. Change the weight initialization only, keeping every document in order."""
import argparse
import json
from pathlib import Path

import numpy as np

import slower_average as avg
from slower_average import ordered, te, HALF_LIFE
from second_opening import SEED


def reference(a):
    path=a.pilot/'summary.json'
    pilot=json.loads(path.read_text())
    metadata=json.loads((a.pilot/'comparison.json').read_text())
    assert metadata['current']==te.digest(path.read_bytes())
    assert metadata['script']==te.digest(Path(avg.__file__).read_bytes())
    assert metadata['half_life']==HALF_LIFE==128
    assert pilot['script']==te.digest(Path(ordered.__file__).read_bytes())
    assert pilot['passed'] and pilot['schedule']=='ordered' and pilot['seed']==te.SEED
    second=json.loads((a.second/'summary.json').read_text())
    assert second['passed'] and second['seed']==SEED!=te.SEED
    return pilot,second


def match(previous,other,current):
    for k in ('source','script','alarm_source','schedule','rule','data','device','torch'):
        assert previous[k]==current[k]
    assert current['seed']==other['seed']!=previous['seed']
    for key in ('SG','GS'):
        old,new=previous['starts'][key],current['starts'][key]
        assert other['starts'][key]['start']==new['start']!=old['start']
        assert new['parameters']==old['parameters']
        if new['autonomous']:
            for field in ('alarm','delay','observed'):
                assert old[field]==new[field]


def check(a,pilot,second):
    current=json.loads((a.out/'summary.json').read_text())
    match(pilot,second,current)
    report=dict(script=te.digest(Path(__file__).read_bytes()),half_life=HALF_LIFE,orders={},
                sources={name:te.digest((getattr(a,name)/'summary.json').read_bytes())
                         for name in ('pilot','second','out')})
    for key in ('SG','GS'):
        file=key+'-fork.npz'
        with np.load(a.pilot/file) as x,np.load(a.out/file) as y:
            for field in ('local','streaks'):
                np.testing.assert_array_equal(x[field][:len(y[field])],y[field])
            assert not np.array_equal(x['signals'][:,0],y['signals'][:,0])
        report['orders'][key]={label:d['decisions'][key] for label,d in
                               [('pilot',pilot),('current',current)]}
    target=a.out/'audit.json'
    if a.action=='run':
        target.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    else:
        assert report==json.loads(target.read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for field in ('out','base','alarm','pilot','second'):
        cli.add_argument('--'+field,type=Path,required=True)
    args=cli.parse_args()
    first,second=reference(args)
    if args.action=='page':
        from split_page import render
        render(args.out,'F00084')
    else:
        with avg.average_rate(HALF_LIFE):
            ordered.experiment(args,seed=SEED)
    check(args,first,second)
