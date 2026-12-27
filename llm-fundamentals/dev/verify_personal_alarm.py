"""Independent CPU verification for F90. Rebuild every reference via vectorized indexing."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from personal_alarm import arguments


PARENTS = ('64','67','72')
NEGATIVE = (*PARENTS,'68','85H','H')
POSITIVE = ('85ae','ae')
EVAL = ('io','nt','bp','mw','ck','qz')
ORDERS = ('SG','GS')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def recorded(root,report):
    inputs={}
    data={}
    for num,folder in root.items():
        catalog={entry.split()[1].lstrip('*'):entry.split()[0] for entry in
                 (folder/'SHA256SUMS').read_text().splitlines() if entry.strip()}
        names=['summary.json']
        subpaths={85:('plain','altered'),87:('H','ae',*EVAL)}.get(num,('',))
        for part in subpaths:
            for order in ORDERS:
                rel=Path(part)/(order+'-winner.npz')
                names.append(rel.as_posix())
                letter={85:'85H' if part=='plain' else '85ae',87:part}.get(num,str(num))
                with np.load(folder/rel,allow_pickle=False) as z:
                    raw=np.column_stack((z['live'],z['saved']))
                    winners=np.argmin(raw,axis=1)
                    check(np.isfinite(raw).all() and raw.min()>=0, 'Invalid score')
                    np.testing.assert_array_equal(winners,z['choice'])
                    np.testing.assert_array_equal(winners,z['best'])
                    data[letter+'-'+order]=raw
        for k in names:
            check(catalog[k]==report['inputs'][str(num)][k]==checksum(folder/k), 'Unverified input '+k)
        check(set(names)==set(report['inputs'][str(num)]), 'Unexpected source')
        inputs[num]=json.loads((folder/'summary.json').read_bytes())
    for order in ORDERS:
        np.testing.assert_array_equal(data['H-'+order],data['68-'+order][:512])
    check(inputs[85]['source']['base']==report['inputs']['67']['summary.json'], 'F85 source')
    check(inputs[68]['source']==inputs[72]['source']==report['inputs']['64']['summary.json']
          ==inputs[87]['sources']['64']['summary.json'], 'F87 source')
    return data,inputs


def thresholds(values):
    blocks=np.lib.stride_tricks.sliding_window_view(values,128)
    return blocks.mean(axis=1)+np.clip(3*np.std(blocks,axis=1,ddof=0),.1,None)


def streak(v):
    positive=v>0
    indices=np.arange(1,len(v)+1)
    return indices-np.maximum.accumulate(indices*(~positive))


def reconstruct(x):
    """Use prefix counts of wins to address the disjoint window for each learner."""
    wins=x.argmin(axis=1)
    scores=x.min(axis=1)
    ref_end=np.arange(128,len(x)-3)
    window=ref_end[:,None]+np.arange(4)
    new=scores[window]
    pooled=thresholds(scores)[ref_end-128]
    private=np.tile(pooled[:,None],(1,2))
    cold=np.ones_like(private,dtype=bool)
    for who in range(2):
        active=wins==who
        known=active.cumsum()[ref_end-1]
        good=known>=128
        cold[good,who]=False
        if good.any():
            own=thresholds(scores[active])
            private[good,who]=own[known[good]-128]
    selected=(np.arange(len(window))[:,None],wins[window])
    fallback=cold[selected].sum(axis=1)
    shared=new.mean(axis=1)-pooled
    individual=(new-private[selected]).mean(axis=1)
    out=np.zeros((len(x),10))
    out[:,:2]=x
    out[131:,2:]=np.column_stack((pooled,private,fallback,shared,individual,
                                  streak(shared),streak(individual)))
    return out


def endpoint(inputs,key,order):
    if key in (*PARENTS,'68'):
        return None
    if key.startswith('85'):
        entry=inputs[85]['controls']['plain' if key=='85H' else 'altered'][order]
        current=entry['at']['512']['probes']
        old=inputs[67]['arms'][order]['winner']['probes']['8192']
    else:
        current=inputs[87]['arms'][key][order]['final']['probes']
        old=inputs[64]['arms'][order]['winner']['probes']['8192']
    return max(current[k]['routed']-old[k]['routed'] for k in ('old-S','old-G','end-S','end-G'))


def measure(output,key,offset,arm,damage,h):
    j=('pooled','personal').index(arm)
    active=output[:,8+j]
    latch=np.flatnonzero(active==4)
    delay=None if not len(latch) else int(latch[0])+1-offset
    state='silent' if delay is None else 'late' if delay>16 else 'early' if delay>0 else 'preempted'
    pos=max(131,offset)
    margins=output[pos:,6+j]
    streaks=active[pos:]
    streak_at=np.flatnonzero(streaks>=4)
    evidence=None if not len(streak_at) else int(streak_at[0])+pos-offset+1
    status={}
    if damage is not None:
        for c in (.03,.15):
            if state=='preempted':
                status[str(c)]='preempted'
            elif damage<=c:
                status[str(c)]='quiet' if state=='silent' else 'false'
            else:
                status[str(c)]='miss' if state=='silent' else 'delayed' if state=='late' else 'hit'
    expect=None if key in EVAL else (state=='early' if key in POSITIVE else state=='silent')
    x=dict(first=delay,timing=state,grades=status,evidence=evidence,high=int((margins>0).sum()),
           longest=int(max(streaks)),peak_at=int(margins.argmax())+pos-offset+1,expected=expect)
    check(x=={k:v for k,v in h.items() if k!='peak'},'Diagnostic differs '+key+' '+arm)
    check(abs(float(max(margins))-h['peak'])<1e-12,'Margin peak')
    return x


def decisions(rows):
    decision={}
    challenge=[k+'-'+o for k in EVAL for o in ORDERS]
    for name in ('pooled','personal'):
        controls=all(v[name]['expected'] for k,v in rows.items() if k not in challenge)
        counts={}
        reliable={}
        for cut in ('0.03','0.15'):
            table=Counter(rows[k][name]['grades'][cut] for k in challenge)
            counts[cut]=dict(table)
            reliable[cut]=controls and table['hit']>0 and table['quiet']>0 and table['hit']+table['quiet']==12
        decision[name]=dict(controls=controls,counts=counts,reliable=reliable)
    personal=decision['personal']
    lost,bad=set(),set()
    for label in challenge:
        for c in ('0.03','0.15'):
            old=rows[label]['pooled']['grades'][c]
            now=rows[label]['personal']['grades'][c]
            if old!=now and old=='hit':
                lost.add(label)
            if old!=now and now=='false':
                bad.add(label)
    early=sum(rows['io-'+o]['personal']['timing']=='early' for o in ORDERS)
    ok=personal['controls'] and not lost and not bad and early==2
    personal.update(lost_hits=len(lost),new_false=len(bad),io_early=early,useful=ok)
    return decision


def verify(out,folders):
    names=['summary.json','traces.npz','comparison.html']
    expected=''.join(checksum(out/k)+'  '+k+'\n' for k in names)
    check((out/'SHA256SUMS').read_text()==expected,'Results changed')
    report=json.loads((out/'summary.json').read_bytes())
    check(report['fields']==['live','saved','pooled_limit','live_limit','saved_limit','fallback_wins',
                             'pooled_margin','personal_margin','pooled_run','personal_run'], 'Field names')
    logs,inputs=recorded(folders,report)
    results={}
    page_data={}
    scored=0
    delta=0.
    with np.load(out/'traces.npz',allow_pickle=False) as z:
        check(set(logs)==set(report['cases'])==set(z.files) and len(logs)==28,'Missing comparisons')
        for label in z.files:
            key,order=label.split('-')
            score=logs[label]
            meta=report['cases'][label]
            if key in PARENTS:
                offset=0
                n=8192-(inputs[int(key)]['starts'][order]['alarm']['step']-6144)
                all_scores=score
            else:
                prefix=logs[('67' if key.startswith('85') else '64')+'-'+order]
                offset=len(prefix)
                n=6144 if key=='68' else 512
                all_scores=np.vstack([prefix,score])
            check(len(score)==meta['n']==n and offset==meta['offset'],'Window alignment')
            measured=reconstruct(all_scores)
            x=measured[offset:]
            saved=z[label]
            page_data[label]=saved.tolist()
            np.testing.assert_array_equal(saved[:,[0,1,5,8,9]],x[:,[0,1,5,8,9]])
            np.testing.assert_array_equal(saved[:,6:8]>0,x[:,6:8]>0)
            change=float(np.max(np.abs(saved-x)))
            check(change<1e-12,'Threshold precision')
            delta=max(delta,change)
            required=max(131-offset,0)
            fallback=x[required:,5]
            check(n-required==meta['scored'] and int((fallback>0).sum())==meta['fallback']
                  and int(fallback.sum())==meta['fallback_wins'], 'Missing fallback windows')
            scored+=len(fallback)
            loss=endpoint(inputs,key,order)
            check(loss==meta['damage'],'Damage')
            results[label]={arm:measure(measured,key,offset,arm,loss,meta[arm]) for arm in ('pooled','personal')}
    check(decisions(results)==report['results'],'Decision')
    viewer=Path(__file__).with_name('personal_alarm.html.in').read_text()
    check(viewer.count('__TRACES__')==viewer.count('__REPORT__')==1,'Missing data slot')
    viewer=viewer.replace('__REPORT__',(out/'summary.json').read_text().strip())
    viewer=viewer.replace('__TRACES__',json.dumps(page_data,separators=(',',':'),allow_nan=False))
    check(viewer==(out/'comparison.html').read_text(),'Embedded measurements')
    print(f'Checked {len(logs)} sections, {scored:,} eligible entries, all streaks and decisions. '
          f'Max numeric difference {delta:.3g}. Source, output and viewer checks passed.')


if __name__=='__main__':
    _,path,locations=arguments(verify=True)
    verify(path,locations)
