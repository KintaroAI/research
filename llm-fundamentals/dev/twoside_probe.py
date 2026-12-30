"""F345. Check direction and other predictive capabilities separately."""
import direction_probe as dt
import sibling_probe as probe
from breadth_probe import delta


def verdict(balanced,both,smallest,lead,low,exact,margin):
    ordered=balanced>=.6 and both>.2 and smallest>.5 and lead>0
    protected=exact>=.85 and margin>=-.05-1e-12
    decision='negative' if not (ordered and protected) else 'success' if low>0 else 'inconclusive'
    return dict(direction=ordered,retention=protected,bounds=low>0,decision=decision)


def judge(views,keep,scores,forecast,exact):
    data={k:{name:dt.interval(t,keep) for name,t in d.items()} for k,d in scores.items()}
    gaps={k:dt.interval(scores['Ordered']['balanced']-v['balanced'],keep)
          for k,v in scores.items() if k!='Ordered'}
    d=data['Ordered']
    size=min(d[k]['estimate'] for k in ('original','reversed','left','right'))
    difference={j:delta(views['Ordered'][j]['intact'],views['Mixed'][j]['intact'])
                for j in ('f313','f328')}
    difference.update(forecast=probe.estimate(forecast['Ordered']-forecast['Mixed']),
                      exact=probe.estimate(exact['Ordered']-exact['Mixed']))
    decision=verdict(d['balanced']['estimate'],d['both']['estimate'],size,
           min(g['estimate'] for g in gaps.values()),min(g['ci95'][0] for g in gaps.values()),
           float(exact['Ordered'].mean()),min(b['estimate'] for b in difference.values()))
    return dict(directions=data,gaps=gaps,change=difference,**decision)


def controls():
    args=[.6,.21,.51,.01,.01,.85,-.05]
    assert verdict(*args)['decision']=='success'
    for i in range(7):
        bad=args.copy()
        bad[i]-=.01
        assert verdict(*bad)['decision']==('inconclusive' if i==4 else 'negative')
