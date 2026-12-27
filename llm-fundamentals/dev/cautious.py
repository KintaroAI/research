"""F00049. Same observations as F00048, increase the weight on the shorter context."""
import argparse
import json
from pathlib import Path

import numpy as np
import suffix_tree as st
from check_suffix_tree import audit

FACTOR = 8


def cautious(tree):
    # score() uses D only in the parent mass. The raw arrays remain unchanged.
    # The largest possible effective mass is 27*8=216, which fits in uint8.
    assert st.N*FACTOR<256
    result = st.Tree()
    for i,row in tree.levels.items():
        assert int(row['distinct'].max())<=st.N
        result.levels[i]=dict(row,distinct=row['distinct']*FACTOR)
    return result


def shifts(old, new):
    s = old['S']['tree8']-new['S']['tree8']
    g = new['G']['tree8']-old['G']['tree8']
    return dict(old_gain=s, new_cost=g, passed=s>=.10 and g<=.05)


def run(a):
    verify = a.action=='verify'
    if not verify:
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError('Use an empty folder')
        a.out.mkdir(parents=True,exist_ok=True)
    src = json.loads((a.tree/'summary.json').read_text())
    inputs = {k:st.archive(getattr(a,k),k!='base') for k in ('base','prior','ordered')}
    assert inputs==src['inputs'] and src['script']==st.text.digest(Path(st.__file__).read_bytes())
    ref = json.loads((a.base/'summary.json').read_text())
    train,probes,meta = st.text.corpora()
    assert meta==ref['data']
    previous = st.archive(a.tree,True)
    tree = st.Tree()
    report = dict(script=st.text.digest(Path(__file__).read_bytes()),previous=previous,
                  inputs=inputs,pure={},cases={},factor=FACTOR,prior=src['pure'])
    for phase in 'SG':
        tree.train(st.samples(train[phase]))
        assert tree.describe()==src['sizes'][phase]
        careful = cautious(tree)
        pure = {}
        for k in 'SG':
            rows = st.samples(probes[k])
            name = 'pure-'+phase+'-'+k
            baseline = tree.score(rows)
            st.write(a.tree,name,baseline,True)
            assert st.means(baseline)==src['pure'][phase][k]
            scores = careful.score(rows)
            for method in ('flat4','flat8','counts'):
                np.testing.assert_array_equal(baseline[method],scores[method])
            st.write(a.out,name,scores,verify)
            pure[k] = st.means(scores)
        report['pure'][phase]=pure
        print(phase,pure,flush=True)
    st.write(a.tree,'tree',tree.records(),True)
    report['audit']=audit(train,probes,careful.score,FACTOR)
    report['shift']=shifts(src['pure']['G'],pure)
    report['stopped']=bool(st.check_early(pure,src['baseline']))
    if not report['stopped']:
        st.mixed(a,careful,report,verify)
    else:
        report['decision']=dict(passed=False)
    report['recommend']=report['shift']['passed'] and report['decision']['passed']
    print(report['decision'],report['shift'],'recommend',report['recommend'],flush=True)
    path = a.out/'summary.json'
    if verify:
        assert json.loads(path.read_text())==report
    else:
        path.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('action',choices=['run','verify','page'])
    for key in ('base','prior','ordered','tree','out'):
        cli.add_argument('--'+key,type=Path,required=True)
    args = cli.parse_args()
    if args.action=='page':
        from cautious_page import render
        render(args)
    else:
        run(args)
