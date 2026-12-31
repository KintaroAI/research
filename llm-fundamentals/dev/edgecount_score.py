"""F507. Keep all F501 gates and separately evaluate the two count interventions."""
from chain_score import paired
import edgepractice_score as previous
from listener_score import bootstrap

SHAPES = ('RightTreeRight','RightTreeLeft','LeftTreeLeft','LeftTreeRight')


def assess(x,tags,original,baseline):
    # F501 predictions are independently checked against the saved targets before use.
    ordinary = {k:v for k,v in x.items() if not k.endswith(('Flip','Erase'))}
    result = previous.assess(ordinary,tags,original)
    contrasts = {}
    for k in SHAPES:
        for tag,values in [('prior',baseline[k]),('flip',x[k+'Flip']),('erase',x[k+'Erase'])]:
            gap = values-x[k]
            contrasts[k,tag] = paired(gap)
            for name,mask in tags.items():
                contrasts[k,name+'_'+tag] = paired(gap,mask)
    table = {}
    for (k,label),entry in bootstrap(contrasts,4872).items():
        table.setdefault(k,{})[label] = entry
    result['counts'] = table
    return result


def effects(reports):
    def better(k,tags):
        return all(v['counts'][k][tag]['ci95'][0]>0 for v in reports.values() for tag in tags)
    return {k:dict(improved=better(k,['prior']),improved_earlier=better(k,['earlier_prior']),
                   oriented=better(k,['flip','erase']),
                   oriented_earlier=better(k,['earlier_flip','earlier_erase'])) for k in SHAPES}


def combine(reports):
    return dict(**previous.combine(reports),counts=effects(reports))


def checks():
    previous.checks()
    table = {k:{label:dict(ci95=[.001,.2]) for label in
                ('prior','earlier_prior','flip','erase','earlier_flip','earlier_erase')}
             for k in SHAPES}
    reports = dict(one=dict(counts=table))
    assert effects(reports)[SHAPES[0]]['oriented']
    table[SHAPES[0]]['flip']['ci95'][0] = 0
    assert not effects(reports)[SHAPES[0]]['oriented']
    assert effects(reports)[SHAPES[0]]['improved']
