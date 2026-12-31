"""F453. Prespecified contrasts for a reader practiced at different message counts."""
from chain_score import MIX, paired
from courier_score import both
from listener_score import bootstrap

WRITERS = ('Joint','Predict','MeanB','Recent')
PRACTICE = ('One','Two','Four','Blend')
LENGTHS = dict(One=(1,),Two=(2,),Four=(4,),Blend=(1,4))
LAYOUTS = ('1','2','4','Swap2','Swap3','Mixed','MixedSwap')
EARLY = dict(early2=.20,early_damage=.20)
TRANSFER = dict(two=.02,extra4=.02,frozen4=.02,**EARLY)
FOUR = dict(extra1=.02,extra4=.02,frozen4=.02,raw8=.02,damaged=.02,
            mean=.02,recent=.02,excess=0.,**EARLY)
SINGLE = dict(original1=-.02,matched1=-.02,raw2=.02)
GROUPS = ('four','single','transfer','mixed','joint')


def decide(e,gate):
    if any(e[k]['mean']<v for k,v in gate.items()):
        return 'negative'
    ok = all(e[k]['ci95'][0] > min(0.,v) for k,v in gate.items())
    return 'success' if ok else 'inconclusive'


def evaluate(cost,marks):
    x = {k:v[:,:8] for k,v in cost.items()}
    report = {k:dict(bits=float(v.mean()),first=float(v[:,0].mean()),
                     early=float(v[marks['early']].mean()),new=float(v[marks['new']].mean()),
                     delayed=float(cost[k][:,8:].mean())) for k,v in x.items()}
    raw = x['Raw16']-x['Raw64']
    assert raw.mean()>.02
    contrasts = {}
    methods = {}
    for w in WRITERS:
        for s in PRACTICE:
            k = w+s
            methods[k] = w,s
            four,one,mixed = (x[k+v] for v in ('4','1','Mixed'))
            change = x[w+'One1']-four
            report[k+'4']['retained'] = float(change.mean()/raw.mean())
            for label,ref in [('extra1',w+'One1'),('extra4',w+'One4'),('frozen4',w+'4'),
                              ('damaged',k+'Swap3'),('raw8','Raw8'),('two',k+'2'),
                              ('mean','MeanB'+s+'4'),('recent','Recent'+s+'4'),
                              ('raw16','Raw16')]:
                contrasts[k,label] = paired(x[ref]-four)
            contrasts[k,'excess'] = paired(change-.25*raw)
            contrasts[k,'early2'] = paired(x[k+'2']-four,marks['early'])
            contrasts[k,'early_damage'] = paired(x[k+'Swap2']-four,marks['early'])
            contrasts[k,'new'] = paired(change,marks['new'])
            contrasts[k,'delayed'] = paired((cost[w+'One1']-cost[k+'4'])[:,8:])
            for label,ref in [('original1',w+'1'),('matched1',w+'One1'),('raw2','Raw2')]:
                contrasts[k,label] = paired(x[ref]-one)
            for label,ref in [('mix16','Raw16'),('mix22','Raw22'),('mix_damage',k+'MixedSwap')]:
                contrasts[k,label] = paired(x[ref]-mixed)
    effects = {k:{} for k in methods}
    for (k,label),v in bootstrap(contrasts,4532).items():
        effects[k][label] = v
    results = {g:{} for g in GROUPS}
    for k,(w,s) in methods.items():
        e = effects[k]
        results['mixed'][k] = decide(e,MIX)
        if s=='Two':
            results['transfer'][k] = decide(e,TRANSFER)
        if w in ('Joint','Predict') and s!='One':
            a = results['single'][k] = decide(e,SINGLE)
            b = results['four'][k] = decide(e,FOUR)
            results['joint'][k] = both(a,b)
    return dict(summary=report,effects=effects,**results)


def combine(panels):
    return {g:{k:both(v,panels['other'][g][k]) for k,v in panels['base'][g].items()}
            for g in GROUPS}


def checks():
    e = {k:dict(mean=v+.001,ci95=[min(0.,v)+.0001,.3]) for k,v in (FOUR|SINGLE).items()}
    assert decide(e,FOUR)==decide(e,SINGLE)=='success'
    e['original1']['ci95'][0] = -.02
    assert decide(e,SINGLE)=='inconclusive'
    e['original1']['mean'] = -.021
    assert decide(e,SINGLE)=='negative'
    e['early_damage']['ci95'][0] = 0.
    assert decide(e,FOUR)=='inconclusive'
