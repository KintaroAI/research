"""F305. Retention and recurrence of serialized 64-token records, independent of model code."""
from functools import lru_cache
import numpy as np

import handoff_panel as handoff
from integrity_panel import NAMES as PRIOR_NAMES
import repair_wire

PASSES = (1,2,4,8,16)
TOTAL = PASSES[-1]
NAMES = tuple(dict.fromkeys([*PRIOR_NAMES,*handoff.ACTORS]))
CHANGES = ('kept','lost','repaired','wrong_same','wrong_switched')
EVENTS = ('arguments','invalid','reversed','roles')


def pack14(x):
    """F282 fixed-width direct records, without its shared file header."""
    assert x.ndim==2 and x.shape[1]==64 and x.dtype.kind in 'iu' and x.min()>=0 and x.max()<10000
    return np.frombuffer(b''.join(repair_wire.pack14(row) for row in x),dtype='u1').reshape(len(x),112)


def unpack14(data):
    assert data.dtype==np.uint8 and data.shape==(len(data),112)
    ids = np.array([repair_wire.take14(bytes(row),64) for row in data],dtype='<u2')
    assert ids.max()<10000
    return ids


def events(panel,parser):
    """Keep the actual F285 passages. In each pair only the two actor slots differ."""
    parser.check(panel)
    h,n,g,b,r = np.indices((12,8,2,2,2)).reshape(5,-1)
    k = (h+n+2*g+b)%4
    row = (((h*8+n)*2)*2+g)*4+k
    col = panel['op'].argsort(1)[row,b+2*r]
    index = panel['pi'][row,col]
    ids = panel['p'][index]
    assert len(np.unique(index))==len(ids)==768 and len(set(map(bytes,ids)))==768
    np.testing.assert_array_equal(k,panel['positions'][index])
    np.testing.assert_array_equal(np.bincount(k),[192]*4)
    changed = ids[::2].copy()
    pos = k[::2,None]*16+np.array([4,10])
    z = np.arange(len(changed))[:,None]
    changed[z,pos] = changed[z,pos[:,::-1]]
    np.testing.assert_array_equal(changed,ids[1::2])
    assert ((ids[::2]!=ids[1::2]).sum(1)==2).all()
    return dict(event_ids=ids,event_rows=index,event_slots=k)


def masks(ids,frequencies,names):
    """Label positions once from x0. Exclude each focal group from its own neighbors."""
    f = frequencies[ids]
    out = dict(unseen=f==0,few=(f>=1)&(f<100),hundreds=(f>=100)&(f<1000),
               thousands=(f>=1000)&(f<10000),common=f>=10000)
    assert np.all(sum(out.values())==1)
    out.update(rare=f<1000,names=np.isin(ids,names))
    for label in ('names','rare','common'):
        focus = out[label]
        adjacent = np.zeros_like(focus)
        adjacent[:,1:] |= focus[:,:-1]
        adjacent[:,:-1] |= focus[:,1:]
        out['near_'+label] = adjacent&~focus
    return out


def coverage(ids,groups):
    return {name:dict(count=int(mask.sum()),rows=int(mask.any(1).sum()),types=len(np.unique(ids[mask])))
            for name,mask in groups.items()}


def rate(n,d):
    return float(n/d) if d else None


def group_rates(ids,hit,late,mask):
    counts = np.bincount(ids[mask])
    totals = counts[counts>0]
    good,damage = hit[mask],late[mask]
    def macro(bits):
        if not len(totals):
            return None
        by_id = np.bincount(ids[mask],weights=bits,minlength=len(counts))
        return float((by_id[counts>0]/totals).mean())
    return dict(correct=int(good.sum()),accuracy=rate(good.sum(),len(good)),macro=macro(good),
                lost=int(damage.sum()),damage=rate(damage.sum(),len(damage)),macro_damage=macro(damage))


def deterministic(traces):
    """Assert the two functions separately, across all rows, steps and both panels."""
    writer,reader = {},{}
    for texts,wire in traces:
        assert texts.shape[0]==wire.shape[0]+1 and texts.shape[1]==wire.shape[1]
        for t,batch in enumerate(wire):
            for x,w,y in zip(texts[t],batch,texts[t+1],strict=True):
                before,packet,after = bytes(x),bytes(w),bytes(y)
                assert writer.setdefault(before,packet)==packet,'A repeated input changed packets'
                assert reader.setdefault(packet,after)==after,'Identical packet gave two texts'
    return dict(inputs=len(writer),packets=len(reader))


def recurrence(x):
    """First repeat for each text trajectory. Unresolved records use (-1,0)."""
    assert 1<x.shape[0]<32767
    output = np.tile(np.array([-1,0],dtype='<i2'),(x.shape[1],1))
    for row,series in enumerate(x.transpose(1,0,2)):
        seen = {}
        for j,state in enumerate(series):
            i = seen.setdefault(bytes(state),j)
            if i<j:
                assert np.array_equal(series[i:i+len(series)-j],series[j:]),'Trajectory split after a repeat'
                output[row] = i,j-i
                break
    return output


def cycle_counts(records,t,initial_misses):
    i,period = records.T
    found = (period>0)&(i+period<=t)
    fixed = found&(period==1)
    exact,wrong = fixed&(i==0),fixed&(i>0)
    longer = found&(period>1)
    assert exact.sum()+initial_misses==len(i)
    return dict(correct_fixed=int(exact.sum()),wrong_fixed=int(wrong.sum()),
                wrong_among_misses=rate(wrong.sum(),initial_misses),
                cycle=int(longer.sum()),unresolved=int((~found).sum()),
                # Index is period or transient length. Period zero is unused.
                periods=np.bincount(period[found],minlength=t+1).tolist(),
                transients=np.bincount(i[found],minlength=t).tolist())


def change(previous,current,truth):
    old = previous==truth
    good = current==truth
    same = previous==current
    counts = [int(flag.sum()) for flag in (old&good,old&~good,~old&good,~old&~good&same,~old&~good&~same)]
    assert sum(counts)==truth.size
    return dict(zip(CHANGES,counts,strict=True))


def first_error(x):
    """Zero means never wrong. Other values index the first failed pass."""
    bad = x[1:]!=x[:1]
    return np.where(bad.any(0),bad.argmax(0)+1,0).astype('u1')


def positions(truth,current,first,t):
    """Count source occurrences which disappear completely from their own 64-token record."""
    hit = truth==current
    changed = (first>0)&(first<=t)
    anywhere = (truth[:,:,None]==current[:,None,:]).any(-1)
    assert np.all(~hit<=changed) and np.all(hit<=anywhere)
    return dict(intact=int((~changed).sum()),restored=int((changed&hit).sum()),
                wrong=int((~hit).sum()),erased=int((~anywhere).sum()),
                elsewhere=int((~hit&anywhere).sum()))


def occupancy(rows):
    x = np.ascontiguousarray(rows)
    keys = x.view('V'+str(x.shape[1]*x.itemsize)).ravel()
    counts = np.unique(keys,return_counts=True)[1]
    return dict(distinct=len(counts),max_share=float(counts.max()/len(rows)))


def distribution(truth,output,wire):
    source = np.bincount(truth.ravel(),minlength=10000)
    current = np.bincount(output.ravel(),minlength=10000)
    prob = current[current>0]/output.size
    failures = np.bincount(output[truth!=output],minlength=10000)
    high = np.argsort(-failures,kind='stable')[:5]
    # A duplicated source counts once, even when many identical copies are in the panel.
    first = np.unique(truth,axis=0,return_index=True)[1]
    out_counts = np.unique(output[first],axis=0,return_counts=True)[1]
    return dict(roots=occupancy(wire),texts=occupancy(output),leaves=occupancy(output.reshape(-1,8)),
                merged_sources=int(out_counts[out_counts>1].sum()),types=int((current>0).sum()),
                vanished=int(((source>0)&(current==0)).sum()),novel=int(((source==0)&(current>0)).sum()),
                entropy=float(-(prob*np.log2(prob)).sum()),
                replacements=[[int(k),int(failures[k])] for k in high if failures[k]])


def event_fields(history,slots,parser):
    """An otherwise intact handoff with a broken noun still has two testable roles."""
    n = history.shape[1]
    idx = (np.arange(n),slots)
    events = history.reshape(len(history),n,4,16)[:,idx[0],idx[1]]
    truth,valid = parser.fields('p',events[0])
    assert valid.all() and np.array_equal(truth[::2],truth[1::2][:,[1,0,2]])
    rows = []
    for actual in events:
        fields,ok = parser.fields('p',actual)
        triple = ok&(fields==truth).all(1)
        reverse = ok&(fields==truth[:,[1,0,2]]).all(1)
        fix = actual.copy()
        fix[:,8] = truth[:,2]
        subject,v = parser.fields('p',fix)
        roles = v&(subject[:,:2]==truth[:,:2]).all(1)
        assert np.array_equal(triple,roles&(actual[:,8]==truth[:,2]))
        rows.append(np.stack([triple,~ok,reverse,roles],axis=-1))
    return np.stack(rows)


def retained(initial,remaining):
    n = int(initial.sum())
    assert (remaining<=initial).all()
    return dict(initial=n,count=int(remaining.sum()),rate=rate(remaining.sum(),n),descriptive_only=n<20)


def event_summary(history,flags,t):
    ok,invalid,reversed_roles,roles = flags[t].T
    first = flags[1,:,0]
    held = flags[1:t+1,:,0].all(0)
    pairs = lambda good: good.reshape(-1,2).all(1)
    merged = (history[t,::2]==history[t,1::2]).all(1)
    assert not (pairs(ok)&merged).any()
    return dict(arguments=int(ok.sum()),invalid=int(invalid.sum()),wrong=int((~invalid&~ok).sum()),
                reversed=int(reversed_roles.sum()),roles_only=int(roles.sum()),
                pairs=int(pairs(ok).sum()),merged=int(merged.sum()),
                survival=retained(first,held),pair_survival=retained(pairs(first),pairs(held)))


def examples(history,event,flags,records,pieces):
    start,period = records.T
    def sample(x,mask):
        if not mask.any():
            return None
        i = int(np.flatnonzero(mask)[0])
        def string(row):
            return b''.join(pieces[token] for token in row).decode('utf8','backslashreplace')
        return dict(row=i,text=[string(row) for row in x[:,i]])
    good = flags[:,:,0]
    return dict(wrong_fixed=sample(history,(start>0)&(period==1)),cycle=sample(history,period>1),
                lost_event=sample(event,good[1]&~good[2:].all(0)),
                first_pass_miss=sample(event,~good[1]))


@lru_cache(maxsize=1)
def draws():
    return np.random.default_rng(2701).integers(0,2048,size=(5000,2048),dtype='i4')


def interval(values):
    assert values.shape==(2048,) and np.isfinite(values).all()
    x = draws()
    samples = np.concatenate([values[group].mean(1) for group in np.split(x,20)])
    return dict(delta=float(values.mean()),ci95=np.quantile(samples,[.025,.975]).tolist())


def decision(damage,accuracy,donor,dominant):
    accuracy = float(accuracy)
    checks = dict(damage=damage['delta']<=.01,upper=damage['ci95'][1]<=.01,
                  fidelity=accuracy>=.95,donor=accuracy-donor>=.30-1e-12,diversity=dominant<=.05)
    points = all(v for k,v in checks.items() if k!='upper')
    drift = 'negative' if not checks['damage'] else 'success' if checks['upper'] else 'inconclusive'
    return dict(checks=checks,drift=drift,decision=drift if points else 'negative')


def natural(history,wire,groups):
    assert history.shape==(17,2048,64) and wire.shape[:2]==(16,2048)
    original = history[0]
    hit = history[1:]==original
    unchanged = history[1:]==history[:-1]
    initial = hit[0]
    first = first_error(history)
    repeated = recurrence(history)
    past = int((~initial.all(1)).sum())
    moves = [change(history[t-1],history[t],original) for t in range(1,TOTAL+1)]
    passes = {}
    for t in PASSES:
        out,good,same = history[t],hit[t-1],unchanged[t-1]
        late = (first>1)&(first<=t)
        miss = initial&~good
        recovered = ~initial&good
        detail = positions(original,out,first,t)
        assert detail['intact']+detail['wrong']+detail['restored']==original.size
        assert detail['wrong']==detail['erased']+detail['elsewhere']
        assert (miss<=late).all()
        passes[str(t)] = dict(
            token=float(good.mean()),leaf=float(good.reshape(-1,8).all(1).mean()),
            exact=float(good.all(1).mean()),position=good.mean(0).tolist(),
            stable=float(same.mean()),stable_rows=float(same.all(1).mean()),
            damage=float(late.mean()),net=float(good.mean()-initial.mean()),
            endpoint_loss=rate(miss.sum(),initial.sum()),recovery=rate(recovered.sum(),(~initial).sum()),
            lost=int(miss.sum()),recovered=int(recovered.sum()),positions=detail,
            cycles=cycle_counts(repeated,t,past),diversity=distribution(original,out,wire[t-1]),
            groups={k:group_rates(original,good,late,v) for k,v in groups.items()})
    damage = (first>1).mean(1)
    accuracy = hit[-1].mean(1)
    intervals = dict(damage=interval(damage),net=interval(accuracy-initial.mean(1)))
    records = dict(first=first,recurrence=repeated,
                   row_correct=hit.sum(-1,dtype='u1'),
                   row_leaves=hit.reshape(TOTAL,len(original),8,8).all(-1).sum(-1,dtype='u1'),
                   row_unchanged=unchanged.sum(-1,dtype='u1'))
    info = dict(passes=passes,moves=moves,first_error=np.bincount(first.ravel(),minlength=17).tolist(),
                initial_wrong_rows=past,intervals=intervals)
    return info,records,dict(damage=damage,accuracy=accuracy)


def evaluate(raw,panel,groups,pieces):
    x,w = raw['x'],raw['wire']
    y,v = raw['event'],raw['event_wire']
    assert x.shape==(17,2048,64) and y.shape==(17,768,64)
    for ids,wire in ((x,w),(y,v)):
        assert ids.dtype==np.uint16 and ids.max()<10000
        assert wire.dtype==np.uint8 and wire.shape==(TOTAL,ids.shape[1],w.shape[2])
        assert w.shape[2] in (96,1024)
    np.testing.assert_array_equal(panel['ids'],x[0])
    np.testing.assert_array_equal(panel['event_ids'],y[0])
    np.testing.assert_array_equal(raw['donor'],np.roll(x[-1],1024,axis=0))
    signatures = deterministic([(x,w),(y,v)])
    info,records,values = natural(x,w,groups)
    flags = records['fields'] = event_fields(y,panel['event_slots'],handoff.Parser(pieces))
    for t in PASSES:
        info['passes'][str(t)]['event'] = event_summary(y,flags,t)
    donor = float((raw['donor']==x[0]).mean())
    top = max(r['diversity'][k]['max_share'] for r in info['passes'].values() for k in ('roots','texts'))
    info.update(width=w.shape[2],donor=donor,dominant=top,functions=signatures,
                examples=examples(x,y,flags,records['recurrence'],pieces),
                **decision(info['intervals']['damage'],values['accuracy'].mean(),donor,top))
    return info,records,values


def comparisons(scores):
    result = {}
    def add(a,b):
        result[a+'-'+b] = {k:interval(scores[a][k]-scores[b][k]) for k in ('damage','accuracy')}
    for key in scores:
        if key!='Mean':
            add(key,'Mean')
    if 'Edges' in scores:
        add('Edges','Hybrid')
    return result
