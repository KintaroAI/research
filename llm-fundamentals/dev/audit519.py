"""F519. Recount the actual intervention, missed opportunities, intervals and decisions."""
import sys
from pathlib import Path
import numpy as np
from audit257 import load,digest
from audit519_search import RULES,audit_routes
from audit512 import slots

HERE = Path(__file__).resolve().parent
eq = np.testing.assert_array_equal
S = np.random.default_rng(5191).choice(128,(5000,128))


def win(z):
    assert z.shape==(128,2,2) and np.isfinite(z).all()
    return np.all(z.diagonal(axis1=1,axis2=2)>z[:,:,::-1].diagonal(axis1=1,axis2=2),axis=1)


def compare(v,y):
    delta = v.astype(int)-y
    return dict(held=int((v&y).sum()),lost=int((y&~v).sum()),new=int((v&~y).sum()),
                change=[int(delta.sum()),*np.quantile(delta[S].sum(1),[.025,.975]).tolist()])


def reader(a,c,name):
    tag = c+name
    q = a[c+'_q']
    s,t,j = a[tag+'_address'].T
    eq(s,a[tag+'_proposal']//8*8)
    eq(t,q-128)
    assert np.all(a[tag+'_proposal']<=q-512)
    weights = a[tag+'_weights']
    assert np.isfinite(weights).all() and weights.min()>=0 and weights.sum(-1).max()<=1.00001
    for i,position in enumerate(q):
        records,local = slots(int(position))
        if s[i]<local:
            assert 0<=j[i]<len(records)
            lo,hi = records[j[i]]
            assert lo<=s[i] and s[i]+8<=hi
        else:
            assert j[i]==-1 and not weights[i].any()
            for field in ('scores','first'):
                eq(a[tag+'_'+field][i],a[c+'Age4_'+field][i])
    if name in RULES:
        for i,selected in enumerate(a[tag+'_selection']):
            other = c+RULES[name][selected]
            for suffix in ('_first','_scores','_weights','_proposal','_address'):
                eq(a[tag+suffix][i],a[other+suffix][i])


def coverage(a,c,name,arms,votes,row):
    oracle = a['oracle']
    choices = {key:a[c+key+'_proposal']//8 for key in (*arms,name,'Scan')}
    actual = choices[name]
    scan = choices['Scan']
    cue = a[c+'_cue']//8
    hit = actual==cue
    offered = np.logical_or.reduce([choices[k]==cue for k in arms])
    possible = np.logical_or.reduce([votes[k] for k in arms])
    z = votes[name]
    assert not np.any(z&~possible)
    assert row['any_win']==possible.sum() and row['dropped_win']==(possible&~z).sum()
    assert row['offered']==offered.sum() and row['rejects']==(offered&~hit).sum()
    assert row['missed_scan_hits']==((scan==cue)&~hit).sum()
    assert row['novel_hits']==((scan!=cue)&hit).sum()
    assert row['matches_scan']==(actual==scan).sum()
    assert row['hit_unsolved']==(hit&~z).sum() and row['solved_other']==(z&~hit).sum()
    raw_cost,leaves,distinct,blocks = 0,0,0,0
    counts = np.zeros(len(arms),int)
    available,exposed,scan_seen,raw,raw_hit = [],[],[],[],[]
    for i,(left,right) in enumerate(zip(a[c+'_borders'][:-1],a[c+'_borders'][1:],strict=True)):
        ids = a[c+'_positions'][left:right]//8
        available.append(cue[i] in ids)
        counts[a[c+name+'_selection'][i]] += 1
        uniq,initial = set(),[]
        for k in arms:
            p = c+k
            cap = a[p+'_initial'][i]
            raw_cost += int(cap)
            for j,(_,_,leaf) in enumerate(a[p+'_nodes'][i]):
                if leaf<0:
                    continue
                leaves += 1
                uniq.add(leaf)
                if j<cap:
                    initial.append((-a[p+'_prices'][i,j],int(leaf)))
        ids_seen = set(ids[list(uniq)])
        exposed.append(cue[i] in ids_seen)
        scan_seen.append(scan[i] in ids_seen)
        distinct += len(uniq)
        blocks += len(ids_seen)
        raw.append(ids[min(initial)[1]]==cue[i])
        raw_hit.append(any(ids[k]==cue[i] for _,k in initial))
    eq(row['selected'],counts)
    available,exposed = np.array(available),np.array(exposed)
    eq([row[k] for k in ('beam_work','beam_hits','beam_visits','leaves','unique','distinct_blocks')],
       [raw_cost,sum(raw),sum(raw_hit),leaves,distinct,blocks])
    assert row['visit']==exposed.sum() and row['absent']==sum(~available)
    assert row['ever_but_dropped']==sum(exposed&~hit) and row['scan_seen']==sum(scan_seen)
    stages = available*1+exposed*1+offered*1+hit*1
    eq(row['lost_by_stage'],np.bincount(stages[~z],minlength=5))
    if c=='Gap':
        eq([row['oracle_'+k] for k in ('eligible','visited','proposed','used')],
           [sum(oracle & m) for m in (available,exposed,offered,hit)])
    costs = sum(a[c+m+'_storage'].sum(0) for m in arms)
    eq(row['storage'],costs/128)


def test_rows(a,c,table,ref):
    controls = ('Age4','Group','Shuffle','Scan')
    methods = (*RULES,*[m for seq in RULES.values() for m in seq])
    votes = {m:win(a[c+m+'_scores']) for m in (*controls,*methods)}
    assert votes['Age4'].sum()==(83 if c=='Lead' else 0)
    base = a[c+'Age4_first']==a['tgt']
    for name,w in votes.items():
        r = table[name]
        p = c+name
        first = a[p+'_first']==a['tgt']
        eq([r['wins'],r['first'],r['both'],r['first_new'],r['first_lost']],
           [sum(w),first.sum(),first.all(1).sum(),(first&~base).sum(),(base&~first).sum()])
        for other in ('Age4','Group','Scan','One'):
            assert r[other]==compare(w,votes[other])
        if name=='Age4':
            continue
        hit = a[p+'_proposal']//8==a[c+'_cue']//8
        assert r['hits']==sum(hit) and r['solved']==sum(hit&w)
        assert r['active']==sum(a[p+'_address'][:,2]>=0)
        assert r['evaluations']==sum(a[p+'_cost'])
        if name in methods:
            reader(a,c,name)
            if c=='Gap':
                for field in ('scores','first'):
                    eq(a[p+'_'+field][hit],ref['original_True128_'+field][hit])
        if name in RULES:
            coverage(a,c,name,RULES[name],votes,r)
    scan = table['Scan']
    groups = a[c+'_positions']//8
    target = a[c+'_cue']//8
    n = sum(target[i] in groups[l:r] for i,(l,r) in enumerate(zip(a[c+'_borders'][:-1],a[c+'_borders'][1:])))
    assert scan['eligible']==n and scan['missed_eligible']==n-scan['hits']
    assert scan['missed_all']==128-scan['hits']
    if c=='Gap':
        assert table['oracle']==90 and scan['missed_available']==sum(a['oracle']&(a[c+'Scan_proposal']//8!=target))


def audit(out,*args):
    record = load(out/'verified.json')
    setup = load(out/'setup.json')
    assert record==load(out/'scores.json') and record['setup']==digest(out/'setup.json')
    spec = HERE.parent/'tasks/00507-recsa-diversity.json'
    assert digest(spec)==setup['spec_sha256'] and digest(spec.with_suffix('.md'))==load(spec)['plan_sha256']
    for k,v in setup['code'].items():
        assert digest(HERE/(k+'.py'))==v
    for n,i in ((257,0),(258,4),(431,5),(435,6),(441,7),(444,8),(506,9),(511,10),(512,11),(515,12)):
        assert setup['f'+str(n)]==digest(args[i]/'verified.json')==digest(args[i]/'scores.json')
    assert record['raw']==digest(out/'outputs.npz')
    a,prior,ref,tree,orig = [dict(np.load(d/'outputs.npz')) for d in (out,args[12],args[10],args[8],args[7])]
    for key,value in prior.items():
        # GroupOld is only present in the previous intervention. Time is not a control here.
        if 'GroupOld' in key or 'Time' in key:
            continue
        eq(value,a[key],strict=True)
    eq(win(ref['original_True128_scores']),a['oracle'])
    for c in ('Lead','Gap'):
        audit_routes(a,c,tree,orig)
        test_rows(a,c,record[c],ref)
    g,l = record['Gap'],record['Lead']
    for m in RULES:
        verdict = record['decision'][m]
        safe = l[m]['Age4']['held']>=75
        for key,other in [('original','Group'),('wide','One')]:
            if m=='One' and key=='wide':
                continue
            change,base = g[m][other]['change'],g[m]['Age4']['change']
            pass_point = safe and change[0]>0 and base[0]>=10
            expected = 'success' if pass_point and min(base[1],change[1])>0 else 'inconclusive' if pass_point else 'negative'
            assert verdict[key]==expected
        good = safe and g[m]['Scan']['held']>=22 and all(2*280*128<table['Scan']['evaluations'] for table in (g,l))
        assert verdict['efficiency']==('success' if good else 'negative')
    assert record['primary']==record['decision']['Two']['wide']
    print('Independent tree memberships, expansions, node scores, costs, selection and paired decisions passed.')


if __name__=='__main__':
    assert __debug__
    audit(*map(Path,sys.argv[1:]))
