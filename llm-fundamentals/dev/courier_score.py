"""F440. Forecast, ordered readback, matched exchanges and paired decisions."""
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel, SDPBackend

import courier_model as net
import listener_adapter as bridge
from listener_score import bootstrap, bits

MEANS = ('MeanA','MeanB')
THRESHOLDS = dict(MeanA=.02,MeanB=.02,Recent=.02,exchange=.02,strict=0.,neither=0.,
                  readA=.02,readB=.02)


def decision(stats):
    for key,t in THRESHOLDS.items():
        v = stats[key]['mean']
        if v<t or (t==0 and v<=0):
            return 'negative'
    if min(stats[k]['ci95'][0] for k in THRESHOLDS)<=0:
        return 'inconclusive'
    return 'success'


def both(a,b):
    if 'negative' in (a,b):
        return 'negative'
    return 'success' if a==b=='success' else 'inconclusive'


def decision_checks():
    stats = {k:dict(mean=v+.01,ci95=[.01,.04]) for k,v in THRESHOLDS.items()}
    assert decision(stats)=='success'
    stats['Recent']['ci95'][0] = 0
    assert decision(stats)=='inconclusive'
    stats['strict']['mean'] = 0
    assert decision(stats)=='negative' and both('success','negative')=='negative'


@torch.no_grad()
def panel_scores(lm,heads,wire,reverse,x,markers):
    records = {}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION),torch.autocast('cuda',dtype=torch.bfloat16):
        def adapt(src):
            return torch.cat([heads.predict(v) for v in src.split(net.BATCH)])
        prefix = adapt(wire)
        other = adapt(reverse)
        hits = []
        for v in wire.split(128):
            logits = heads.restore(lm,v[:,0])
            if not hits:
                records['example'] = logits[:2].float().cpu().numpy()
            hits.append(logits.argmax(-1))
        records['restore'] = torch.cat(hits).cpu().numpy().astype('<u2')
    idx = torch.as_tensor(markers['ending'],device='cuda')
    for label,z in [('direct',prefix),('ending',prefix[idx]),('reverse',other)]:
        raw = bridge.score(lm,z,x[:,16:])
        records.update({label+'_'+k:v for k,v in raw.items()})
    return records


def costs(records):
    return {name:bits({k:records[name+'_'+k] for k in ('total','chosen')})
            for name in ('direct','ending','reverse')}


def summarize(all_arms,source,markers):
    direct,rest,report = {},{},{}
    stories,exchanges = {},{}
    strict,held = markers['strict'],markers['held']
    has = held.any(1)
    m = markers['neither']
    for k,rec in all_arms.items():
        price = costs(rec)
        z = price['direct']
        now = z[:,:8]
        exact = rec['restore']==source[:,:15]
        delta = price['ending'][:,:8]-now
        direct[k] = now.mean(1)
        rest[k] = exact.mean(1)
        report[k] = dict(bits=float(now.mean()),first=float(now[:,0].mean()),
                         delayed=float(z[:,8:].mean()),strict=float(now[strict].mean()),
                         held=float(now[has].mean()),ordered=float(exact.mean()),
                         all=int(exact.all(1).sum()),positions=exact.mean(0).tolist(),
                         held_accuracy=float(exact[held].mean()),effects={})
        group = markers['eligible']
        exchanges[k,'exchange'] = delta.mean(1)*group,group.astype(float)
        exchanges[k,'neither'] = (delta*m).sum(1),m.sum(1)
        stories[k,'reverse'] = (price['reverse'][:,:8]-now).mean(1),np.ones(len(now))
    for k in net.WRITERS:
        for against in (*MEANS,'Recent'):
            stories[k,against] = direct[against]-direct[k],np.ones(len(source))
        for mean in MEANS:
            stories[k,'read'+mean[-1]] = rest[k]-rest[mean],np.ones(len(source))
        for name,keep in (('strict',strict),('held',has)):
            stories[k,name] = (direct['MeanB']-direct[k])*keep,keep.astype(float)
    stories['Joint','Predict'] = direct['Predict']-direct['Joint'],np.ones(len(source))
    stories['Joint','readPredict'] = rest['Joint']-rest['Predict'],np.ones(len(source))
    for group in (bootstrap(stories,4411),bootstrap(exchanges,4412,markers['cluster'])):
        for (k,name),value in group.items():
            report[k]['effects'][name] = value
    for k in net.WRITERS:
        report[k]['decision'] = decision(report[k]['effects'])
    return report
