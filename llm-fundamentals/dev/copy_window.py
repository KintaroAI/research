"""F00082. Choose a parent by the same recent errors that triggered growth."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import third_branch as branch
from third_branch import te, slow


def recent(history):
    if len(history)<4:
        raise ValueError('Need four completed excerpts')
    costs=torch.stack(history[-4:]).double().sum((0,1))
    assert costs.shape==(2,) and torch.isfinite(costs).all()
    return int(costs.argmin())


def audit(a):
    path=a.prior/'summary.json'
    previous=json.loads(path.read_text())
    run=json.loads((a.out/'summary.json').read_text())
    for field in ('gate','source','screen','seed','torch','device'):
        assert previous[field]==run[field]
    records={}
    for key,prior in previous['arms'].items():
        arm=run['arms'][key]
        for field in ('prior','margins','at'):
            assert arm['split'][field]==prior['split'][field]
        assert arm['initial']==prior['initial']
        cut=arm['split']['at']
        with np.load(a.out/(key+'.npz')) as new,np.load(a.prior/(key+'.npz')) as old:
            for field in ('choice','routed','live','saved'):
                np.testing.assert_array_equal(new[field][:cut],old[field][:cut])
            advantage=(old['live']-old['saved'])[cut-4:cut]
            parent=int(advantage.mean()>0)
            assert parent==arm['split']['parent']
            assert prior['split']['parent']==int(advantage[-1]>0)
            same=parent==prior['split']['parent']
            assert same==(key=='GS')
            if same:
                assert arm==prior and set(new.files)==set(old.files)
                for field in new.files:
                    np.testing.assert_array_equal(new[field],old[field])
                states=[torch.load(d/(key+'.pt'),map_location='cpu',weights_only=True)
                        for d in (a.prior,a.out)]
                slow.compare(*states)
            records[key]=dict(parent=parent,identical=same,last=float(advantage[-1]),
                              last_four=float(advantage.mean()))
    result=dict(prior=te.digest(path.read_bytes()),current=te.digest((a.out/'summary.json').read_bytes()),
                script=te.digest(Path(__file__).read_bytes()),records=records)
    dst=a.out/'audit.json'
    if a.action=='run':
        dst.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    else:
        assert result==json.loads(dst.read_text())


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for name in ('base','second','plain','ordered','altered','prior','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    args=cli.parse_args()
    if args.action=='page':
        from third_branch_page import render
        render(args,'F00082','last four excerpts')
    else:
        branch.experiment(args,selector=recent)
    audit(args)
