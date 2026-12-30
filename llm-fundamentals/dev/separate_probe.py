"""F362. Require the same record to work for search, ordering and reconstruction."""
from breadth_probe import delta
from direction_probe import interval


def decision(search,gain,lower,independent,paired,forecast,retained,margin):
    if min(search)<.2 or min(gain)<.03-1e-12:return 'negative'
    if independent<.8 or paired<.85 or forecast<.55:return 'negative'
    if retained<.85 or margin<-.05-1e-12:return 'negative'
    return 'success' if min(lower)>0 else 'inconclusive'


def overall(labels):
    return 'negative' if 'negative' in labels else 'inconclusive' if 'inconclusive' in labels else 'success'


def compare(views,keep,d):
    measures={k:{name:interval(x,keep) for name,x in t.items()} for k,t in d.items()}
    def metrics(k):
        v=views[k]
        return [measures[k][j]['estimate'] for j in ('balanced','relative')]+[v['new']['exact']['estimate']]
    tests={}
    for k in ('Private','Isolated'):
        v=views[k]
        gains={j:delta(v[j]['intact'],views['Split'][j]['intact']) for j in ('f313','f328')}
        scores=[v[j]['intact']['estimate'] for j in gains]
        independent,paired,retained=metrics(k)
        verdict=decision(scores,[g['estimate'] for g in gains.values()],[g['ci95'][0] for g in gains.values()],
                       independent,paired,v['forecast']['estimate'],retained,
                       min(a-b for a,b in zip(metrics(k),metrics('Split'),strict=True)))
        tests[k]=dict(decision=verdict,gains=gains)
    return dict(tests=tests,directions=measures)


def controls():
    args=[[.2,.21],[.03,.04],[.01,.02],.80,.85,.55,.85,-.05]
    assert decision(*args)=='success'
    for i in range(8):
        bad=args.copy()
        if i<3:bad[i]=[.0,bad[i][1]]
        else:bad[i]-=.01
        assert decision(*bad)==('inconclusive' if i==2 else 'negative')
    assert overall(['success','inconclusive'])=='inconclusive'
    assert overall(['success','negative'])=='negative'
