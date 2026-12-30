"""F332. Gate key quality, joint return, and the effect of adding a predictive term."""
from breadth_probe import delta
import sibling_probe as prior


def check_panel(views,k):
    v=views[k]
    comparisons={'neutral':delta(v['intact'],v['neutral'])}
    for arm in ('Unpaired','Copy'):
        for metric in ('intact','joint'):
            comparisons[arm+metric]=delta(v[metric],views[arm][metric])
    checks=dict(score=v['intact']['estimate']>=.25,joint=v['joint']['estimate']>=.2,
              directions=min(v['directions'])>.125,breadth=sum(x>.125 for x in v['families'])>=6,
              spread=v['largest']<=.05,point=min(q['estimate'] for q in comparisons.values())>0)
    return dict(checks=checks,bounds=min(q['ci95'][0] for q in comparisons.values())>0,
                paired=comparisons)


def verdict(point,bounds,rate,diff):
    if not (point and rate>=.85 and diff>=-.05-1e-12):return 'negative'
    return 'success' if bounds else 'inconclusive'


def decisions(results,held):
    tasks={t:{a:r[t] for a,r in results.items()} for t in ('f313','f328')}
    result={}
    for k in ('Paired','Mixed'):
        x={t:check_panel(q,k) for t,q in tasks.items()}
        change=prior.estimate(held[k]-held['Copy'])
        result[k]=dict(tests=x,change=change,decision=verdict(
            all(all(r['checks'].values()) for r in x.values()),
            all(r['bounds'] for r in x.values()),float(held[k].mean()),change['estimate']))
    teacher={t:delta(q['Mixed']['intact'],q['Paired']['intact']) for t,q in tasks.items()}
    diff=prior.estimate(held['Mixed']-held['Paired'])
    gain=result['Mixed']['decision']=='success' and diff['estimate']>=-.02 and min(
         q['ci95'][0] for q in teacher.values())>0
    return dict(decision=result['Paired']['decision'],arms=result,teacher=teacher,
                teacher_gain=gain,teacher_copy=diff)


def controls():
    assert verdict(True,True,.85,-.05)=='success'
    assert verdict(False,True,.90,0.)=='negative'
    assert verdict(True,False,.85,-.05)=='inconclusive'
    assert verdict(True,True,.9,-.051)=='negative'
    assert verdict(True,True,.8499,0.)=='negative'
