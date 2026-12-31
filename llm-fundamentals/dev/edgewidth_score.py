"""F477. Compare usefulness against matched training before costing approximation to Direct."""
from bitmerge_score import PRIMARY
from chain_score import paired,decision
from courier_score import both
from edgewidth_fit import DESIGNS,NEW
from listener_score import bootstrap


def approach(effects,utility,direct):
    # The upper penalty bound for candidate versus Direct is the negative
    # lower bound for Direct cost minus candidate cost.
    if effects['direct']['mean']<=-.01:
        return 'negative'
    precise = 'success' if effects['direct']['ci95'][0]>-.01 else 'inconclusive'
    return both(both(utility,direct),both(decision(effects,{'bit28':.01}),precise))


def checks():
    seen = dict(bit28=dict(mean=.02,ci95=[.01,.03]),direct=dict(mean=0.,ci95=[-.009,.009]))
    assert approach(seen,'success','success')=='success'
    assert approach(seen,'success','negative')=='negative'
    seen['direct']['ci95'][0] = -.01
    assert approach(seen,'success','success')=='inconclusive'
    seen['direct']['mean'] = -.01
    assert approach(seen,'success','success')=='negative'


def assess(x,tags):
    old,new = tags['old'],tags['new']
    report = {k:dict(bits=float(c.mean()),first=float(c[:,0].mean()),old=float(c[old].mean()),
                     new=float(c[new].mean())) for k,c in x.items()}
    estimates = {}
    for k in DESIGNS:
        refs = dict(raw='Raw16',original='Original',latest=k+'Latest',broken=k+'Broken',
                    displaced=k+'Swap',huffman='Huffman',direct='Direct',bit28='Bit28')
        if k.startswith('Soft'):
            refs['signs'] = k+'Signs'
        for label,ref in refs.items():
            estimates[k,label] = paired(x[ref]-x[k])
        for label,m in [('old_latest',old),('new_latest',new),('old_swap',old)]:
            key = k+('Swap' if label=='old_swap' else 'Latest')
            estimates[k,label] = paired(x[key]-x[k],m)
        for c in ('Latest','Broken'):
            estimates[k,c+'Huffman'] = paired(x['Huffman']-x[k+c])
    for name,a,b in [('binary','Bit28','Bit112'),('soft','Soft28','Soft112'),
                     ('narrow','Bit28','Soft28'),('wide','Bit112','Soft112')]:
        # Higher capacity B. Positive means B costs less or gains more from correct training.
        gain = x[a]-x[b]
        estimates[name,'cost'] = paired(gain)
        for ref in ('Latest','Broken'):
            estimates[name,ref] = paired(gain+x[b+ref]-x[a+ref])
    effects = {}
    for (name,key),value in bootstrap(estimates,4694).items():
        effects.setdefault(name,{})[key] = value
    utility = {k:decision(effects[k],PRIMARY) for k in DESIGNS}
    outcome = {k:approach(effects[k],utility[k],utility['Direct']) for k in NEW}
    return dict(summary=report,effects=effects,utility=utility,approach=outcome)


def combine(reports):
    def aggregate(tag):
        return {k:both(v,reports['other'][tag][k]) for k,v in reports['base'][tag].items()}
    out = aggregate('approach')
    return dict(decision=out['Bit112'],utility=aggregate('utility'),approach=out)
