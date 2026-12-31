"""F493. Compare visible evidence with a recent-only prediction before granting access."""
from pathlib import Path
import sys

import numpy as np
import torch

from subword_common import HERE,digest,load,observations,write
from subword_countwords import store
import visible_policy as rule
import visible_prices as prices
import visible_sources as data
from test_subword_visible import tests

SPEC = HERE.parent/'tasks/00481-subword-visible.json'
MODULES = ('visible_prices','visible_sources','visible_policy','subword_visible','test_subword_visible',
           'audit493','lateaccess_data','silence_rule','subword_silence','pairread_data',
           'subword_countwords','subword_common','subword_model','audit257')


def setup(root):
    assert load(SPEC)['plan_sha256'] == digest(SPEC.with_suffix('.md'))
    tests()
    paths, panels = data.inputs(root)
    model = prices.reader(paths[258])
    checks = prices.control(model,panels)
    cfg = dict(spec_sha256=digest(SPEC),seed=rule.SEED, torch=str(torch.__version__),
               threads=torch.get_num_threads(),numpy=np.__version__, device='cpu',
               sources={str(k):digest(d/'verified.json') for k,d in paths.items()},
               cuts=data.CUTS, weights=digest(paths[258]/'terminal.pt'), checks=checks,
               code={k:digest(HERE/(k+'.py')) for k in MODULES})
    cfg['observations'] = observations(SPEC,dict(
        archives=(0,len(paths)),isolation=(0,4),baselines=(0,8),numeric=(0,len(checks['numeric'])),
        useful=(0,len(checks['useful'])),causal=(0,24),controls=(0,4),decisions=(0,4)))
    return model,panels,cfg


def visible(model, case, scopes, reverse):
    observation = case['text'][:,64:96].copy()
    ids = {k:case[k]['ids'] for k in scopes}
    return prices.evidence(model,observation,ids,reverse)


def main(mode,out,root):
    out.mkdir(exist_ok=True,parents=True)
    model,panels,cfg = setup(root)
    f = out/'setup.json'
    if mode == 'preflight':
        write(f,cfg)
        print('CPU and original visible and continuation prices aligned on all 28 control groups')
        return
    assert cfg == load(f)
    verify = mode == 'verify'
    marks, locked = {}, {}
    def save(label, fields):
        marks[label] = store(out,label,fields,verify)[0]
    cal = panels['F476']
    first = visible(model,cal,['Missing'],verify)
    first['Lead'] = cal['Missing']['gap']
    eligible = first['Lead'] <= data.CUTS['cut']
    cut = rule.cutoff(first['MissingEvidence'],first['Lead'])
    count = int((eligible & (first['MissingEvidence'] > cut)).sum())
    assert count <= 46
    save('calibrate',first)
    print('Calibrated on F476 missing',cut,count,flush=True)
    cases = sorted(data.CASES[1:],reverse=verify)
    for name in cases:
        case = panels[name]
        signals = visible(model,case,data.SCOPES,verify)
        locked[name] = {}
        for k in data.SCOPES:
            signals[k+'Lead'] = case[k]['gap']
            rights = rule.commit(signals[k+'Evidence'],signals[k+'Lead'],cut)
            locked[name][k] = rights
            signals.update({k+p+'Prior':w for p,w in rights.items()})
        save(name+'-access',signals)
        print('Committed',name,flush=True)
    stats = {}
    for name in cases:
        prices_raw, stats[name] = rule.report(panels[name],locked[name],verify)
        save(name+'-cost',prices_raw)
        print(name,stats[name]['decision'],flush=True)
    summary = dict(raw=marks,cases=stats,setup=digest(f),decision=rule.aggregate(stats),
                   calibrate=dict(n=len(eligible),eligible=int(eligible.sum()),threshold=cut,count=count,
                                  positions=int(760*len(eligible)+126*eligible.sum())))
    if verify:
        assert summary == load(out/'scores.json')
    write(out/('verified.json' if verify else 'scores.json'),summary)
    print('Joint',summary['decision'])


if __name__ == '__main__':
    assert __debug__ and sys.argv[1] in ('preflight','run','verify')
    main(sys.argv[1],*map(Path,sys.argv[2:]))
