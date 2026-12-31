"""F519. Partition missed addresses, rank alternatives and measure the chosen one."""
import numpy as np
from recsa_diversity_search import POLICIES, COMPONENTS, BUDGET
from relocate_results import wins

CASES = ('Gap','Lead')
REFS = ('Age4','Group','Shuffle','Scan')
POLICY = tuple(POLICIES)
N = 128
DRAWS = np.random.default_rng(5191).integers(N,size=(5000,N))


def paired(x):
    return [int(x.sum()),*np.percentile(x[DRAWS].sum(1),[2.5,97.5]).tolist()]


def compare(x,ref):
    return dict(held=int(sum(x*ref)),lost=int(sum((1-x)*ref)),new=int(sum(x*(1-ref))),
                change=paired(x-ref))


def decision(row,lead,other):
    gain,base = row[other]['change'],row['Age4']['change']
    if gain[0]<=0 or base[0]<10 or lead['Age4']['held']<75:
        return 'negative'
    return 'success' if min(gain[1],base[1])>0 else 'inconclusive'


def flags(solved,hit,eligible,visited,proposed,scan):
    """Partition misses by the earliest failed stage. Retain any off-target wins separately."""
    assert np.all(hit<=proposed) and np.all(proposed<=visited) and np.all(visited<=eligible)
    bad = solved==0
    partition = [~eligible,eligible&~visited,visited&~proposed,proposed&~hit,hit]
    assert np.all(np.stack(partition).sum(0)==1)
    return dict(absent=int((~eligible).sum()),visit=int(visited.sum()),offered=int(proposed.sum()),
                rejects=int((proposed&~hit).sum()),ever_but_dropped=int((visited&~hit).sum()),
                lost_by_stage=[int((z&bad).sum()) for z in partition],
                hit_unsolved=int((hit&bad).sum()),solved_other=int((~hit&~bad).sum()),
                missed_scan_hits=int((scan&~hit).sum()),novel_hits=int((~scan&hit).sum()))


def summarize_case(a,c):
    y = {m:wins(a[c+m+'_scores']) for m in (*REFS,*POLICY,*COMPONENTS)}
    correct = {m:a[c+m+'_first']==a['tgt'] for m in y}
    cue = a[c+'_cue']//8
    scan = a[c+'Scan_proposal']//8
    positions,borders = a[c+'_positions'],a[c+'_borders']
    choices = [positions[l:r]//8 for l,r in zip(borders[:-1],borders[1:],strict=True)]
    eligible = np.array([v in row for row,v in zip(choices,cue,strict=True)])
    scan_ok = scan==cue
    out = {}
    for m,z in y.items():
        ok = correct[m]
        r = dict(wins=int(z.sum()),first=int(ok.sum()),both=int(ok.all(1).sum()),
                 first_new=int((ok&~correct['Age4']).sum()),first_lost=int((~ok&correct['Age4']).sum()))
        r.update({k:compare(z,y[k]) for k in ('Age4','Group','One','Scan')})
        if m!='Age4':
            tag = c+m
            hit = a[tag+'_proposal']//8==cue
            r.update(hits=int(hit.sum()),solved=int(z[hit].sum()),active=int(sum(a[tag+'_address'][:,2]>=0)),
                     evaluations=int(sum(a[tag+'_cost'])))
        out[m] = r
    out['Scan'].update(eligible=int(eligible.sum()),missed_eligible=int((eligible&~scan_ok).sum()),
                       missed_all=int((~scan_ok).sum()))
    if c=='Gap':
        out['oracle'] = int(a['oracle'].sum())
        out['Scan']['missed_available'] = int((a['oracle']&~scan_ok).sum())
    for name,rules in POLICIES.items():
        tag = c+name
        r = out[name]
        hit = a[tag+'_proposal']//8==cue
        proposed = np.stack([a[c+m+'_proposal']//8==cue for m in rules]).any(0)
        solved = np.stack([y[m] for m in rules]).any(0)
        assert np.all(y[name]<=solved)
        visited,scan_seen,beam,beam_seen,leaf,distinct,groups = [[] for j in range(7)]
        for i,ids in enumerate(choices):
            seen,native = [],[]
            for m in rules:
                nodes = a[c+m+'_nodes'][i]
                valid = nodes[:,2]>=0
                rows = nodes[valid,2]
                seen.extend(rows.tolist())
                keep = valid & (np.arange(len(nodes))<a[c+m+'_initial'][i])
                native.extend(zip(-a[c+m+'_prices'][i,keep],nodes[keep,2]))
            block = set(ids[seen])
            visited.append(cue[i] in block)
            scan_seen.append(scan[i] in block)
            beam.append(cue[i]==ids[min(native)[1]])
            beam_seen.append(cue[i] in ids[[key for _,key in native]])
            leaf.append(len(seen))
            distinct.append(len(set(seen)))
            groups.append(len(block))
        visited = np.array(visited)
        r.update(flags(y[name],hit,eligible,visited,proposed,scan_ok))
        selected = a[tag+'_selection']
        r.update(selected=np.bincount(selected,minlength=len(rules)).tolist(),
                 any_win=int(solved.sum()),dropped_win=int(sum(solved)-sum(y[name])),
                 matches_scan=int(sum(a[tag+'_proposal']//8==scan)),scan_seen=int(sum(scan_seen)),
                 beam_work=int(sum(sum(a[c+m+'_initial']) for m in rules)),
                 beam_hits=int(sum(beam)),beam_visits=int(sum(beam_seen)),
                 leaves=sum(leaf),unique=sum(distinct),distinct_blocks=sum(groups),
                 storage=np.stack([a[c+m+'_storage'] for m in rules]).sum(0).mean(0).tolist())
        assert r['evaluations']==N*BUDGET
        if c=='Gap':
            for key,mask in [('eligible',eligible),('visited',visited),('proposed',proposed),('used',hit)]:
                r['oracle_'+key] = int((a['oracle']&mask).sum())
    return out


def summary(a):
    record = {c:summarize_case(a,c) for c in CASES}
    results = {}
    for m in POLICY:
        g,l = record['Gap'][m],record['Lead'][m]
        ok = (5*g['Scan']['held']>=4*record['Gap']['Scan']['wins'] and l['Age4']['held']>=75
              and all(2*record[c][m]['evaluations']<record[c]['Scan']['evaluations'] for c in CASES))
        r = results[m] = dict(original=decision(g,l,'Group'),efficiency='success' if ok else 'negative')
        if m!='One':
            r['wide'] = decision(g,l,'One')
    return dict(**record,decision=results,primary=results['Two']['wide'])
