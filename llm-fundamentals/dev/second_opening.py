"""F00067. Same training code, predeclared new seed with a longer alarm delay."""
import argparse
import json
from pathlib import Path
import local_split as pilot

SEED = 2841
TRIAL = 'trial2841'


def validate_reference(state, reference):
    assert state['passed'] and state['seed']==pilot.te.SEED
    assert state['schedule']=='original'
    assert state['script']==pilot.te.digest(Path(pilot.__file__).read_bytes())
    assert state['alarm_source']==pilot.te.digest(reference)
    cases=json.loads(reference)['stages'][TRIAL]
    assert cases['passed'] and cases['seed']==SEED
    for key,delay in (('SG',27),('GS',15)):
        signal=cases['cases'][TRIAL+'-'+key+'-0']['current']
        assert signal['delay']==delay and signal['passed']


def compare(before,after):
    assert after['seed']==SEED and after['schedule']==TRIAL
    for key in ('SG','GS'):
        assert after['starts'][key]['start']!=before['starts'][key]['start']
        assert after['starts'][key]['parameters']==before['starts'][key]['parameters']
    for k in ('source','script','alarm_source'):
        assert after[k]==before[k]
    for k in ('base','raw','shuffled'):
        assert after['data'][k]==before['data'][k]
    for k in 'SG':
        assert after['data']['schedule'][k]!=before['data']['schedule'][k]


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('out','base','alarm','pilot'):
        cli.add_argument('--'+name,type=Path,required=True)
    a=cli.parse_args()
    first=json.loads((a.pilot/'summary.json').read_text())
    validate_reference(first,(a.alarm/'summary.json').read_bytes())
    if a.action=='page':
        from split_page import render
        render(a.out,'F00067')
    else:
        pilot.experiment(a,SEED,TRIAL)
    compare(first,json.loads((a.out/'summary.json').read_text()))
