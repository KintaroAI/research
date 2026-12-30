"""Score the frozen semantic target and compare search to both F327 baselines."""
import align_probe as gate
import sibling_probe as probe
from breadth_probe import delta


def rate(views,held,hit,k):
    tests,earlier={},{}
    for t in ('f313','f328'):
        panel={a:v[t] for a,v in views.items()}
        panel['Unpaired']=panel['Displaced']
        tests[t]=gate.check_panel(panel,k)
        earlier[t]=delta(panel[k]['intact'],panel['Sibling']['intact'])
    points=all(all(x['checks'].values()) for x in tests.values()) and min(
            x['estimate'] for x in earlier.values())>0
    bounds=all(x['bounds'] for x in tests.values()) and min(x['ci95'][0] for x in earlier.values())>0
    change=probe.estimate(held[k]-held['Copy'])
    forecast=probe.estimate(hit[k]-hit['Displaced'])
    decision=gate.verdict(points,bounds,float(held[k].mean()),change['estimate'])
    return dict(decision=decision,tests=tests,earlier=earlier,change=change,forecast=forecast)
