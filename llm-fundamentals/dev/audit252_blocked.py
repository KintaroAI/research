"""F252. Recount a stopped pilot without inventing any post-selection measurements."""
from pathlib import Path
import sys

import torch

import audit252
import path_position as study
from crossed_graph import digest,write


def blocked(out,*inputs):
    assert not torch.cuda.is_available(), 'CPU audit only'
    info,data,report,_ = study.bind(*inputs)
    raw = out/'pilots.json'
    saved = study.frozen.load(raw)
    trials = saved['trials']
    assert saved['choice'] is None
    assert audit252.choose(trials) is None and study.selection(trials) is None
    checks = study.previous.input_checks(data,report)
    facts = [dict(group=k,metric='errors',value=sum(checks[k]),count=len(checks[k]))
             for k in ('inputs','targets')]
    identity,formula = [],[]
    for name in ('Native',*study.RULES):
        native = study.crossed.sinusoid(256,'cpu')[:study.T]
        identity.append(int(not torch.equal(study.table(study.T,name,'cpu'),native)))
        for t in study.LONG:
            formula.append(study.formula(t,name,study.table(t,name,'cpu')))
    facts += [dict(group='identity',metric='errors',count=len(identity),value=sum(identity)),
              dict(group='formula',metric='max',count=len(formula),value=max(formula))]
    # No rule qualified. Bound each metric by the best measured worst case of any
    # rule over the two 8K controls and four long Dense pilots. Keep all three.
    bounds = {}
    for rule in study.RULES:
        rows = [trials[s][str(t)]['Native' if t==study.T else rule]
                for s in study.SEEDS for t in data]
        assert len(rows)==6 and not all(map(study.viable,rows))
        bounds[rule] = dict(wins=min(r['both'] for r in rows),median=min(r['median'] for r in rows),
                            bpb=max(r['bpb'] for r in rows))
    for name in ('wins','median','bpb'):
        op = 'max' if name=='bpb' else 'min'
        v = (min if op=='max' else max)(d[name] for d in bounds.values())
        facts.append(dict(group=name,metric=op,value=v,count=6))
    spec = study.frozen.load(study.SPEC)
    groups = spec['input']+spec['control']+spec['measurement']
    remaining = ['future','visible','damage','rms','precision']
    for rule in groups:
        if rule['group'] in remaining:
            facts.append(dict(group=rule['group'],metric=rule['metric'],value=None,count=0))
    assert sorted(m['group'] for m in facts)==sorted(r['group'] for r in groups)
    meta = dict(**info,choice=None,pilots=digest(raw),decision='blocked',observations=facts,
                auditor=digest(Path(__file__)),bounds=bounds,unmeasured=remaining,
                notes='CPU recount. Formula checks repeated on CPU. Each gate uses the best '
                      'worst case among rules. No post-selection controls or report probes.')
    write(out/'setup.json',meta)
    print('Independent CPU pilot recount, no viable rule',bounds)
    print('Controls after selection left unmeasured',remaining)
    print('Evidence',digest(out/'setup.json'))


if __name__=='__main__':
    blocked(*map(Path,sys.argv[1:]))
