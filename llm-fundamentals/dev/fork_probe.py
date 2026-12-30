"""F340. Separate relative recovery of Mixed and F332 absolute gates."""
from breadth_probe import delta
from sibling_probe import estimate
import align_probe as prev


def verdict(intact,joint,improvement,predict,advantage,exact,change,largest,lower):
    gates=dict(intact=intact>=-.02,joint=joint>=-.02,search=improvement>0,predict=predict>=-.02,
               advantage=advantage>0,exact=exact>=.85,copy=change>=-.02,largest=largest<=.05)
    return dict(checks=gates,decision=('negative' if not all(gates.values()) else
                                      'success' if lower>0 else 'inconclusive'))


def decisions(views,held,hits):
    answers={}
    for k in ('Fork','Detach'):
        fx=estimate(hits[k]-hits['Mixed'])
        lead=estimate(hits[k]-hits['Sibling'])
        copy=estimate(held[k]-held['Paired'])
        tests={}
        for j in ('f313','f328'):
            v={name:a[j] for name,a in views.items()}
            tests[j]=dict(absolute=prev.check_panel(v,k),mixed=delta(v[k]['intact'],v['Mixed']['intact']),
                          **{i:delta(v[k][i],v['Paired'][i]) for i in ('intact','joint')})
        def worst(field,attr='estimate'):
            return min(r[field][attr] for r in tests.values())
        absolute=prev.verdict(all(all(r['absolute']['checks'].values()) for r in tests.values()),
                  all(r['absolute']['bounds'] for r in tests.values()),float(held[k].mean()),
                  float(held[k].mean()-held['Copy'].mean()))
        verdicts=verdict(worst('intact'),worst('joint'),worst('mixed'),fx['estimate'],lead['estimate'],
                    float(held[k].mean()),copy['estimate'],max(views[k][j]['largest'] for j in tests),
                    min(lead['ci95'][0],worst('mixed','ci95')[0]))
        answers[k]=dict(tests=tests,forecast=fx,sibling=lead,exact=copy,absolute=absolute,**verdicts)
    return dict(decision=answers['Fork']['decision'],arms=answers)


def controls():
    args=[-.02,-.02,.01,-.02,.01,.85,-.02,.05,.001]
    assert verdict(*args)['decision']=='success'
    for i in range(len(args)):
        bad=args.copy()
        bad[i]+=.01 if i==7 else -.01
        assert verdict(*bad)['decision']==('inconclusive' if i==8 else 'negative')
