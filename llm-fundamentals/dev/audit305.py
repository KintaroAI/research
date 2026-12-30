"""F305 independent CPU recount from the held IDs and all 16 packet traces."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import math
import sys

import numpy as np

from audit257 import digest,load
from audit270 import interval
import audit285 as handoff

HERE = Path(__file__).resolve().parent
SPEC = HERE.parent/'tasks/00293-subword-roundtrip.json'
TIMES = (1,2,4,8,16)
PEOPLE = 'Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim Jack Dan Rob Jim Fred Leo Adam Ted'.split()
eq = np.testing.assert_array_equal
close = handoff.close


def load_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


def source_checks(out,f257,f263,f280,f285,f289,f296,f298):
    result = load(out/'verified.json')
    meta = load(out/'setup.json')
    assert result==load(out/'scores.json') and result['setup']==digest(out/'setup.json')
    assert digest(SPEC)==meta['spec_sha256'] and '4090' in meta['device']
    spec = load(SPEC)
    assert digest(SPEC.with_suffix('.md'))==spec['plan_sha256']
    for name,h in meta['code'].items():
        assert digest(HERE/(name+'.py'))==h
    for g,r in zip(spec['input']+spec['control']+spec['measurement'],meta['observations'],strict=True):
        assert (g['group'],g['metric'])==(r['group'],r['metric'])
        assert g['op']=='==' and g['limit']==r['value']==0 and g['min_count']<=r['count']
    assert result['include_edges']==meta['include_edges']==('f298' in meta)
    paths = dict(Mean=(263,f263,'Mean','Mean',30000),Preserve=(289,f289,'Both','Both-report',8192),
                 Uniform=(296,f296,'Uniform','Uniform',30000),Hybrid=(280,f280,'Hybrid','Hybrid',40000))
    if meta['include_edges']:
        paths['Edges'] = (298,f298,'Both','Both',40000)
    assert set(result['arms'])==set(result['writers'])==set(paths)
    assert set(result['raw'])==set(paths)|{'panel'}
    assert result['writers']==meta['writers'] and result['groups']==meta['groups']
    for k,h in result['raw'].items():
        assert digest(out/(k+'.npz'))==h
    for timer in (result['seconds'],load(out/'replay-time.json')):
        assert set(timer)==set(paths)|{'total'} and all(math.isfinite(v) and v>0 for v in timer.values())
        assert timer['total']>=sum(timer[k] for k in paths)
    previous = {}
    for n,d in [(257,f257),(285,f285),*((row[0],row[1]) for row in paths.values())]:
        assert meta[f'f{n}']==digest(d/'verified.json')
        prior = previous[n] = load(d/'verified.json')
        assert prior==load(d/'scores.json') and digest(d/'setup.json')==prior['setup']
        cfg = load(d/'setup.json')
        if n==257:
            for file,h in cfg['artifacts'].items():
                assert digest(d/file)==h
            for s,v in prior['splits'].items():
                assert digest(d/(s+'.bin'))==v['sha']
        else:
            assert cfg['device']==meta['device'] and cfg['f257']==meta['f257']
            assert {'subword_common','subword_model','subword_codec','subword_tree'}<=cfg['code'].keys()
            for key in set(meta['code']).intersection(cfg['code']):
                assert cfg['code'][key]==meta['code'][key]
            if n!=263:
                assert cfg['f263']==meta['f263']
        if n==298:
            assert cfg['f280']==meta['f280']
    for k in ('panel','keys-F263','read-F263'):
        assert digest(f285/(k+'.npz'))==previous[285]['raw'][k]
    anchors = {}
    for name,(number,folder,tag,report,complete) in paths.items():
        prior = previous[number]
        trial = prior['training'][tag] if number==289 else prior['updates'][tag]
        assert trial['steps']==complete or (number==296 and trial['steps']==10000)
        assert trial['weights']==digest(folder/(tag+'.pt'))
        archive = anchors[name] = folder/(report+'.npz')
        raw = trial.get('raw') if number!=289 else prior['raw'][report]
        assert digest(archive)==raw
        if number in (280,298):
            assert prior['raw'][report]==raw
        desc = dict(study=number,weights=trial['weights'],archive=raw,steps=trial['steps'],
                    width=96 if number in (280,298) else 1024,stopped=trial['steps']<complete)
        assert result['writers'][name]==desc
    return meta,result,anchors


def masks(ids,frequencies,names):
    count = frequencies[ids]
    labels = np.digitize(count,[1,100,1000,10000])
    result = {s:labels==j for j,s in enumerate(('unseen','few','hundreds','thousands','common'))}
    result.update(rare=labels<3,names=np.isin(ids,names))
    for k in ('rare','names','common'):
        v = result[k]
        pad = np.pad(v,((0,0),(1,1)))
        result['near_'+k] = (pad[:,:-2]|pad[:,2:])&~v
    return result


def panel_checks(out,f257,f285,meta):
    data = load_npz(out/'panel.npz')
    assert set(data)==set(meta['panel'])=={'ids','packed14','names','event_rows','event_ids','event_slots'}
    for k,v in data.items():
        assert sha256(np.ascontiguousarray(v)).hexdigest()==meta['panel'][k]
    stream = np.fromfile(f257/'report.bin',dtype='<u2')
    original = stream[:2048*768].reshape(2048,768)[:,:64]
    eq(original,data['ids'])
    packet = data['packed14']
    assert packet.dtype==np.uint8 and packet.shape==(2048,112)
    raw = np.unpackbits(packet,axis=1).reshape(2048,64,14)
    eq(raw@(2**np.arange(13,-1,-1)),original)
    pieces = [bytes.fromhex(x) for x in load(f257/'pieces.json')]
    names = [pieces.index((' '+text).encode()) for text in PEOPLE]
    assert len(set(names))==24
    eq(data['names'],names)
    counts = np.array(load(f257/'verified.json')['splits']['train']['frequencies'])
    assert len(counts)==10000 and counts.sum()==396669301
    groups = masks(original,counts,names)
    assert set(groups)==set(meta['groups'])
    for name,mask in groups.items():
        coverage = dict(rows=int(mask.any(1).sum()),count=int(mask.sum()),types=len(set(original[mask].tolist())))
        assert coverage==meta['groups'][name]
        if name in ('names','rare','common'):
            assert coverage['count']>=20 and coverage['rows']>=10
    old = load_npz(f285/'panel.npz')
    handoff.questions(old,pieces)
    lookup = {tuple(cell):j for j,cell in enumerate(old['cells'])}
    selected = []
    for h,n,g,b in np.ndindex(12,8,2,2):
        loc = (h+n+2*g+b)%4
        row = lookup[(h,n,0,g,loc)]
        order = old['op'][row].tolist()
        chosen = [old['pi'][row,order.index(j)] for j in (b,b+2)]
        texts = old['p'][chosen]
        flipped = texts[0].copy()
        i = 16*loc+4
        flipped[i],flipped[i+6] = flipped[i+6],flipped[i]
        eq(flipped,texts[1])
        selected.extend(chosen)
    assert len(set(selected))==len(selected)==768
    eq(data['event_rows'],selected)
    eq(data['event_slots'],old['positions'][selected])
    eq(np.bincount(data['event_slots']),[192]*4)
    eq(data['event_ids'],old['p'][selected])
    return data,groups,pieces


def anchors(policy,path,raw,f285,panel):
    with np.load(path,allow_pickle=False) as orig:
        if policy in ('Mean','Uniform'):
            root,first = orig['wire3'],orig['pred'][3,0]
        elif policy=='Preserve':
            root,first = orig['new'],orig['nn']
        elif policy=='Hybrid':
            root,first = orig['wire'],orig['pred']
        else:
            assert policy=='Edges'
            root,first = orig['write3'],orig['choice3']
        if 'ids' in orig:
            eq(orig['ids'],panel['ids'])
        eq(raw['x'][1],first)
        eq(raw['wire'][0],root)
    if policy=='Mean':
        rows = panel['event_rows']
        with np.load(f285/'keys-F263.npz') as keys,np.load(f285/'read-F263.npz') as reads:
            eq(raw['event_wire'][0],keys['p'][rows])
            eq(raw['event'][1],reads['p'][rows])


def functions(raw,width):
    """A repeated input or packet must have exactly one successor, even across panels."""
    sources,packets,outputs = [],[],[]
    for n,x,w in [(2048,raw['x'],raw['wire']),(768,raw['event'],raw['event_wire'])]:
        assert x.dtype==np.uint16 and x.shape==(17,n,64) and x.max()<10000
        assert w.dtype==np.uint8 and w.shape==(16,n,width)
        if width==1024:
            msg = w.view('<f2').reshape(-1,256)
            for block in np.array_split(msg,16):
                assert np.max(np.abs(np.linalg.norm(block.astype(float),axis=1)-1))<.001
        sources.append(x[:-1].reshape(-1,64))
        packets.append(w.reshape(-1,width))
        outputs.append(x[1:].reshape(-1,64))
    def labels(rows):
        data = np.concatenate(rows)
        distinct,indices = np.unique(data.view('V'+str(data.strides[0])).ravel(),return_inverse=True)
        return len(distinct),indices
    n,source = labels(sources)
    m,wire = labels(packets)
    _,chosen = labels(outputs)
    for left,right in ((source,wire),(wire,chosen)):
        order = left.argsort()
        assert np.all((np.diff(left[order])!=0)|(np.diff(right[order])==0))
    return dict(inputs=n,packets=m)


def periods(x):
    first = np.full(x.shape[1],-1,dtype='i2')
    cycle = np.zeros_like(first)
    for j in range(1,len(x)):
        equal = np.all(x[:j]==x[j],axis=-1)
        index = equal.argmax(0)
        new = equal.any(0)&(cycle==0)
        first[new],cycle[new] = index[new],j-index[new]
    return np.stack([first,cycle],axis=1)


def recurrences(saved,t,misses):
    seen = saved[(saved[:,1]>0)&(saved.sum(1)<=t)]
    correct = np.count_nonzero((seen[:,0]==0)&(seen[:,1]==1))
    assert correct==len(saved)-misses
    wrong = np.count_nonzero((seen[:,0]>0)&(seen[:,1]==1))
    return dict(correct_fixed=correct,wrong_fixed=wrong,wrong_among_misses=wrong/misses if misses else None,
                cycle=np.count_nonzero(seen[:,1]>1),unresolved=len(saved)-len(seen),
                periods=[int((seen[:,1]==i).sum()) for i in range(t+1)],
                transients=[int((seen[:,0]==i).sum()) for i in range(t)])


def labels(rows):
    counts = Counter(map(bytes,rows))
    return dict(distinct=len(counts),max_share=max(counts.values())/len(rows))


def diversity(source,current,wire,record):
    assert record['roots']==labels(wire) and record['texts']==labels(current)
    assert record['leaves']==labels(current.reshape(-1,8))
    grouped = {}
    for original,after in zip(source,current,strict=True):
        grouped.setdefault(bytes(after),set()).add(bytes(original))
    assert sum(len(g) for g in grouped.values() if len(g)>1)==record['merged_sources']
    counts = Counter(current.ravel().tolist())
    old = set(source.ravel().tolist())
    assert len(counts)==record['types'] and len(old-counts.keys())==record['vanished']
    assert len(counts.keys()-old)==record['novel']
    p = [n/current.size for n in counts.values()]
    close(-math.fsum(v*math.log2(v) for v in p),record['entropy'])
    replacements = Counter(current[source!=current].tolist())
    top = sorted(replacements.items(),key=lambda item:(-item[1],item[0]))[:5]
    assert record['replacements']==[list(z) for z in top]


def fraction(n,d):
    return n/d if d else None


def groups_at(ids,hit,late,mask,record):
    source = ids[mask]
    cases,refs,den = np.unique(source,return_inverse=True,return_counts=True)
    for count,acc,types,outcome in [('correct','accuracy','macro',hit),('lost','damage','macro_damage',late)]:
        y = outcome[mask]
        assert int(y.sum())==record[count] and fraction(int(y.sum()),len(y))==record[acc]
        if not len(cases):
            assert record[types] is None
        else:
            hits = np.bincount(refs[y],minlength=len(cases))
            close(np.mean(hits/den),record[types])


def transitions(source,old,new):
    same = old==new
    kept = ((new==source)&same).sum()
    lost = (old==source).sum()-kept
    repaired = (new==source).sum()-kept
    stable_miss = same.sum()-kept
    return dict(kept=int(kept),lost=int(lost),repaired=int(repaired),wrong_same=int(stable_miss),
                wrong_switched=int(source.size-same.sum()-lost-repaired))


def event_flags(y,slots,pieces):
    """Read literal word slots without using the study's parser or its field IDs."""
    flags = np.empty((*y.shape[:2],4),dtype=bool)
    for i,loc in enumerate(slots):
        segment = y[:,i,16*loc:16*(loc+1)]
        target = handoff.parsed(segment[0],'p',pieces)
        assert target is not None
        reverse = target[1],target[0],target[2]
        for t,row in enumerate(segment):
            trio = handoff.parsed(row,'p',pieces)
            roles = row.copy()
            roles[8] = segment[0,8]
            flags[t,i] = (trio==target,trio is None,trio==reverse,handoff.parsed(roles,'p',pieces)==target)
    return flags


def event_recount(y,flags,t,record):
    ok,bad,rev,roles = flags[t].T
    assert record['arguments']==ok.sum() and record['invalid']==bad.sum()
    assert record['wrong']==len(ok)-ok.sum()-bad.sum()
    assert record['reversed']==rev.sum() and record['roles_only']==roles.sum()
    merged = np.all(y[t,0::2]==y[t,1::2],axis=1)
    assert record['merged']==merged.sum()
    assert record['pairs']==np.count_nonzero(ok[::2]&ok[1::2])
    either = flags[1:t+1,:,0]
    both = either[:,::2]&either[:,1::2]
    assert not (merged&both[-1]).any()
    for name,series in [('survival',either),('pair_survival',both)]:
        total = int(series[0].sum())
        kept = int(np.min(series,axis=0).sum())
        assert record[name]==dict(initial=total,count=kept,rate=fraction(kept,total),
                                  descriptive_only=total<20)


def positions(old,new,never_lost):
    missing = 0
    for source,record in zip(old,new,strict=True):
        present = set(record.tolist())
        missing += sum(w not in present for w in source.tolist())
    good = np.count_nonzero(old==new)
    wrong = old.size-good
    return dict(intact=never_lost,restored=good-never_lost,wrong=wrong,
                erased=missing,elsewhere=wrong-missing)


def examples(x,y,flags,repeated,pieces):
    def show(trace,row):
        if row is None:
            return None
        strings = []
        for words in trace[:,row]:
            b = b''.join(map(pieces.__getitem__,words.tolist()))
            strings.append(b.decode('utf8',errors='backslashreplace'))
        return dict(row=row,text=strings)
    incorrect = next((j for j,(i,p) in enumerate(repeated) if p==1 and i!=0),None)
    cycling = next((j for j,(_,p) in enumerate(repeated) if p>=2),None)
    gone = next((j for j,a in enumerate(flags[1:,:,0].T) if a[0] and not all(a)),None)
    miss = next((j for j,a in enumerate(flags[1,:,0]) if not a),None)
    return dict(wrong_fixed=show(x,incorrect),cycle=show(x,cycling),
                lost_event=show(y,gone),first_pass_miss=show(y,miss))


def check_decision(record,d,acc,donor,high):
    valid = dict(damage=d['delta']<=.01,upper=d['ci95'][-1]<=.01,fidelity=acc>=.95,
                 donor=acc-donor>=.30,diversity=high<=.05)
    assert record['checks']==valid
    drift = 'inconclusive' if not valid['upper'] else 'success'
    if not valid['damage']:
        drift = 'negative'
    assert record['drift']==drift
    if not (valid['fidelity'] and valid['donor'] and valid['diversity']):
        assert record['decision']=='negative'
    else:
        assert record['decision']==drift


def verify_arm(raw,panel,groups,pieces,record):
    assert set(raw)=={'x','wire','event','event_wire','donor','first','recurrence','fields',
                      'row_correct','row_leaves','row_unchanged'}
    x,y = raw['x'],raw['event']
    eq(x[0],panel['ids'])
    eq(y[0],panel['event_ids'])
    assert raw['donor'].dtype==np.uint16
    eq(raw['donor'],np.concatenate([x[16,1024:],x[16,:1024]]))
    assert record['functions']==functions(raw,record['width'])
    for k in ['first','row_correct','row_leaves','row_unchanged']:
        assert raw[k].dtype==np.uint8
    assert raw['recurrence'].dtype==np.int16 and raw['fields'].dtype==np.bool_
    repeated = periods(x)
    eq(repeated,raw['recurrence'])
    flags = event_flags(y,panel['event_slots'],pieces)
    eq(flags,raw['fields'])
    assert record['examples']==examples(x,y,flags,repeated,pieces)
    source = x[0]
    first = np.zeros_like(source)
    for t in range(16,0,-1):
        first[source!=x[t]] = t
    eq(first,raw['first'])
    eq(np.bincount(first.ravel(),minlength=17),record['first_error'])
    initial = source==x[1]
    past = int((first==1).any(1).sum())
    assert past==record['initial_wrong_rows'] and len(record['moves'])==16
    assert set(record['passes'])==set(map(str,TIMES))
    unchanged = np.count_nonzero(x[1:]==x[:-1],axis=2)
    eq(raw['row_unchanged'],unchanged)
    never = np.ones_like(source,dtype=bool)
    dominant = 0
    for t in range(1,17):
        hit = source==x[t]
        never &= hit
        late = initial&~never
        leaves = hit.reshape(len(hit),8,8).all(2).sum(1)
        eq(raw['row_leaves'][t-1],leaves)
        eq(raw['row_correct'][t-1],hit.sum(1))
        assert record['moves'][t-1]==transitions(source,x[t-1],x[t])
        if t not in TIMES:
            continue
        part = record['passes'][str(t)]
        assert part['token']==hit.mean() and part['leaf']==leaves.mean()/8
        assert part['exact']==np.mean(leaves==8)
        eq(part['position'],hit.mean(0))
        assert part['stable']==unchanged[t-1].mean()/64
        assert part['stable_rows']==np.mean(unchanged[t-1]==64)
        assert part['net']==hit.mean()-initial.mean() and part['damage']==late.mean()
        count = int(initial.sum())
        lost = count-np.count_nonzero(initial&hit)
        restored = int(hit.sum())-count+lost
        assert part['lost']==lost and part['recovered']==restored
        assert part['endpoint_loss']==fraction(lost,count)
        assert part['recovery']==fraction(restored,source.size-count)
        assert part['positions']==positions(source,x[t],int(never.sum()))
        assert set(groups)==set(part['groups'])
        for name,mask in groups.items():
            groups_at(source,hit,late,mask,part['groups'][name])
        assert recurrences(repeated,t,past)==part['cycles']
        spread = part['diversity']
        diversity(source,x[t],raw['wire'][t-1],spread)
        dominant = max(dominant,spread['roots']['max_share'],spread['texts']['max_share'])
        event_recount(y,flags,t,part['event'])
    accuracy = hit.mean(1)
    damage = late.mean(1)
    uncertainty = interval(damage)
    assert record['intervals']==dict(damage=uncertainty,net=interval(accuracy-initial.mean(1)))
    donor = (raw['donor']==source).mean()
    assert record['donor']==donor and record['dominant']==dominant
    check_decision(record,uncertainty,accuracy.mean(),donor,dominant)
    return dict(accuracy=accuracy,damage=damage)


def check(out,f257,f263,f280,f285,f289,f296,f298):
    meta,result,refs = source_checks(out,f257,f263,f280,f285,f289,f296,f298)
    panel,groups,pieces = panel_checks(out,f257,f285,meta)
    values = {}
    for k,archive in refs.items():
        raw = load_npz(out/(k+'.npz'))
        anchors(k,archive,raw,f285,panel)
        record = result['arms'][k]
        assert record['width']==meta['writers'][k]['width']
        values[k] = verify_arm(raw,panel,groups,pieces,record)
        print('F305 independent CPU checks passed',k,record['decision'],flush=True)
        del raw
    effects = {}
    comparisons = [(k,'Mean') for k in values if k!='Mean']
    if meta['include_edges']:
        comparisons.append(('Edges','Hybrid'))
    for a,b in comparisons:
        effects[a+'-'+b] = {k:interval(values[a][k]-values[b][k]) for k in values[a]}
    assert effects==result['paired']
    assert result['decision']==result['arms']['Mean']['decision']
    print('F305 verified',result['decision'])


if __name__=='__main__':
    assert __debug__ and len(sys.argv)==9
    check(*map(Path,sys.argv[1:]))
