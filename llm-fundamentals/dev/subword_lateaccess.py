"""F490. Prospective access to a declined passage after eight outcomes."""
from pathlib import Path
import sys

import numpy as np

from subword_common import HERE, digest, load, observations, write
from subword_countwords import store
import lateaccess_data as data
import lateaccess_rule as rule
from test_subword_lateaccess import tests

SPEC = HERE.parent/'tasks/00478-subword-lateaccess.json'
MODULES = ('subword_lateaccess','lateaccess_data','lateaccess_rule','audit490',
           'test_subword_lateaccess','subword_silence','silence_rule','audit257',
           'subword_countwords','subword_common')


def qualify(root):
    tests()
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    cases = data.inputs(root)
    assert len(cases) == 10
    setup = dict(spec_sha256=digest(SPEC), numpy=np.__version__, cuts=data.CUTS,
                 sources={str(k):pair[1] for k,pair in data.PINS.items()},
                 threshold=float(rule.BARRIER), reveal=rule.EIGHT, seed=rule.SEED,
                 code={k:digest(HERE/(k+'.py')) for k in MODULES})
    setup['controls'] = {
        name:{scope:dict(n=len(row['lead']), hits=int(row['right'].sum()),
                         offered=int(row['offer'].sum()),
                         early=int((row['lead'] > data.CUTS['cut']).sum()))
              for scope,row in case.items()} for name,case in cases.items()}
    setup['observations'] = observations(SPEC,dict(
        archives=(0,3), conditions=(0,len(cases)), baseline=(0,2*len(cases)),
        damaged=(0,4), causal=(0,8), work=(0,4), bound=(0,4), decision=(0,4)))
    return cases, setup


def main(mode, out, root):
    out.mkdir(exist_ok=True, parents=True)
    setup = out/'setup.json'
    cases, cfg = qualify(root)
    if mode == 'preflight':
        write(setup, cfg)
        print('Frozen prices, candidate margins, permissions and scores reproduced over ten comparisons')
        return
    assert cfg == load(setup)
    verify = mode == 'verify'
    raw, answers = {}, {}
    for name in sorted(cases, reverse=verify):
        arrays, report = rule.study(cases[name], data.CUTS, reverse=verify)
        raw[name] = store(out, name, arrays, verify)[0]
        answers[name] = report
        print(name, report['decision'], flush=True)
    summary = dict(raw=raw, cases=answers, decision=rule.joint(answers), setup=digest(setup))
    if verify:
        assert summary == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'), summary)
    print('Primary decisions', summary['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1], *map(Path,sys.argv[2:]))
