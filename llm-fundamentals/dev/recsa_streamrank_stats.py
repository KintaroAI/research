"""F553. Compare rankings and readers, keeping the whole arrival stream together."""
import numpy as np
from recsa_repeatread_stats import draws,interval
from recsa_sharedprice_stats import summary
from recsa_streamrank_data import MODES,READ

SAMPLE = draws()


def verdict(d,harmed,scale):
    point = (d['present'][0]>=.003*scale and d['balanced'][0]>=.0015*scale
             and d['original'][0]>0 and d['missing'][0]>=-.001 and harmed<=.02)
    clear = (min(d[k][1] for k in ('present','balanced','original'))>0 and d['missing'][1]>-.002)
    return 'negative' if not point else 'success' if clear else 'inconclusive'


def address(d):
    return 'negative' if min(v[0] for v in d.values())<30 else (
           'success' if min(v[1] for v in d.values())>0 else 'inconclusive')


def support(views,ix):
    table,answer = {},{}
    for k in MODES:
        row = views[k]
        x = row['hit'][ix[0]]
        success = x.any(1)
        table[k] = dict(first=int(x[:,0].sum()),two=int(success.sum()),
                        covered=int(row['covered'][ix[0]].sum()))
        assert not row['hit'][ix[1]].any()
        answer[k] = dict(first=x[:,0],two=success)
    assert len({m['covered'] for m in table.values()})==1
    effects = {}
    for field in ('first','two'):
        delta = answer['Found'][field]*1.-answer['Exact'][field]
        effects[field] = (3072*np.asarray(interval(delta,SAMPLE))).tolist()
    return dict(counts=table,gain=effects,decision=address(effects))


def attribution(views,ix,change):
    base = views['Exact']['hit'][ix[0]].any(1)
    new = views['Found']['hit'][ix[0]].any(1)
    groups = dict(retained=base&new,gained=~base&new,lost=base&~new,neither=~base&~new)
    return {k:dict(n=int(m.sum()),within=float(change[m].mean()) if m.any() else None,
                   total=float((change*m).mean())) for k,m in groups.items()}


def evaluate(name,panel,views,costs):
    ix = panel['pairs']
    out = dict(address=support(views,ix))
    for reader in READ:
        paired = {m:(panel['recent']-costs[reader,m])[ix] for m in MODES}
        table = {k:summary(v) for k,v in paired.items()}
        change = (paired['Found']-paired['Exact']).mean(2)
        benefits = dict(present=change[0],missing=change[1],balanced=change.mean(0),
                        original=(paired['Found']-paired['Original']).mean((0,2)))
        delta = {k:interval(v,SAMPLE) for k,v in benefits.items()}
        extra = (table['Found']['missing']['harmed']-table['Exact']['missing']['harmed'])/3072
        result = verdict(delta,extra,1 if name=='Even' else .5)
        out[reader] = dict(rows=table,delta=delta,extra_harm=extra,decision=result,
                           partition=attribution(views,ix,benefits['present']))
    return out


def accounting():
    return dict(candidates=16,raw_bytes=16*128*2,extra_half_bytes=16*2*128*2,
                folded_bytes=16*128*2,learned_parameters=705,
                Shared=dict(hidden=637,projected=352),Pointer=dict(hidden=127,projected=32),
                trials=6144,computed_per_reader=4*6144,original_per_reader=2*6144)
