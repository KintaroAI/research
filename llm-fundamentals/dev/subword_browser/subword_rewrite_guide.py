"""Build the offline F305 chapter from open, verified subword records.

    python -B subword_rewrite_guide.py --data ~/data/research --pin SHA256 -o rewrite.html
    python -B subword_rewrite_guide.py --batch /tmp/subtree-1230 --pin SHA256 -o rewrite.html

SHA256 is the trusted F305 verified.json digest. Only Python and NumPy are needed.
Place beside index.html. Direct links include #stories, #handoffs, #readers and #evidence.
"""
from argparse import ArgumentParser
from base64 import b64encode
from collections import Counter
from hashlib import sha256
from html import escape
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import quote
from zipfile import BadZipFile

import numpy as np

STORY_COUNT = 2048
PAIRS = 384
TIMES = (1,2,4,8,16)
RECORDS = {257:'corpus',305:'roundtrip'}
BODY_BYTES = 6_000_000
DATA_CAP = 5_600_000
WRITERS = {
    'Mean': (263,1024,'The original tree averages groups of hidden vectors. One root holds two vectors of 256 half-precision numbers.'),
    'Preserve': (289,1024,'F289 Both. Uses its adapted tree, with no search projection or previous packet.'),
    'Uniform': (296,1024,'Training examples included a randomly chosen text ID at one position.'),
    'Hybrid': (280,96,'One- and two-bit fields alternate at the root. Inner messages use half precision.'),
    'Edges': (298,96,'F298 Both. The compact fields also cross each boundary inside the tree.'),
}
ACTORS = 'Tim Tom Ben Sam Max Bob Joe Alex Jack Dan Rob Jim Fred Leo Adam Ted'.split()
OBJECTS = ('rabbit bunny rock stone bicycle bike picture photo hat cap cup mug bag sack dish plate '
           'dog puppy cat kitten flower rose bird parrot toy doll fruit banana coin penny insect beetle '
           'instrument flute tool hammer animal mouse snack cookie gem diamond plant cactus vegetable carrot '
           'container box').split()
VERBS = 'handed to received from'.split()
NAMES = list(dict.fromkeys('Tim Tom Ben Sam Lily Sue Lucy Mia Max Bob Joe Alex Kate Jane Emma Kim'.split()+ACTORS))
STORY_CASES = {
    'all':'All stories','late':'New error after copy 1','locked':'Settled with errors',
    'cycle':'Repeating cycle','open':'No repeat yet','names':'Name marker changed',
    'rare':'Rare token changed','return':'A token came back','same':'Always exact',
}
EVENT_CASES = {
    'all':'All pairs','lost':'Event lost after copy 1','first':'Miss on copy 1',
    'reversal':'Reversed roles','merged':'Identical outputs','invalid':'Unrecognized event',
    'survive':'Both survive every copy',
}
REGIONS = {
    'names':'Name markers','near_names':'Beside a name','rare':'Rare IDs','near_rare':'Beside a rare ID',
    'common':'Common IDs','near_common':'Beside a common ID',
}


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def check(path,pin):
    require(re.fullmatch('[0-9a-f]{64}',pin) and digest(path)==pin,
            f'Failed SHA-256 check for {path}')
    return path


def load(path):
    return json.loads(path.read_bytes())


def record(folder,pin):
    result = load(check(folder/'verified.json',pin))
    require(load(folder/'scores.json')==result,f'Unverified scores at {folder}')
    setup = load(check(folder/'setup.json',result['setup']))
    return result,setup


def raw(folder,report,key):
    return np.load(check(folder/(key+'.npz'),report['raw'][key]),allow_pickle=False)


def root_path(root,batch,n):
    if batch is not None:
        top = Path(batch).expanduser()/str(n)
    else:
        top = Path(root).expanduser()
        if top.name!='llm-fundamentals' and not (top/'exp_00257').is_dir():
            top /= 'llm-fundamentals'
        top /= f'exp_{n:05d}'
    return top/('001_'+RECORDS[n])


def verify(actual,expected,what):
    """Compare the displayed subset of each record with the pinned report."""
    if isinstance(actual,dict):
        for k,v in actual.items():
            verify(v,expected[k],what+'.'+str(k))
    elif isinstance(actual,(float,np.floating)):
        require(abs(actual-expected)<1e-12,f'Incorrect {what}')
    else:
        require(actual==expected,f'Incorrect {what}')


def same(x,y,label):
    require(np.array_equal(x,y),f'Unexpected {label}')


def ids(data,shape):
    require(data.shape==shape and data.dtype==np.uint16 and data.max()<10000,
            f'Expected 16-bit text IDs with shape {shape}')
    return data


def vocabulary(pieces):
    lookup = {v:i for i,v in enumerate(pieces)}
    require(len(pieces)==len(lookup)==10000 and all(pieces),'Expected 10,000 distinct byte strings')
    def find(words):
        return [lookup[(' '+s).encode()] for s in words]
    return dict(names=find(NAMES),people=find(ACTORS),objects=find(OBJECTS),syntax=find(VERBS))


def handoffs(series,slots,words):
    """Read the physical handoff slots in every copy, ignoring unrelated words."""
    n = series.shape[1]
    pos = np.arange(n)
    event = series.reshape(len(series),n,4,16)[:,pos,slots]
    a,v,noun,prep,b = [event[:,:,i] for i in (4,5,8,9,10)]
    send,to,receive,from_ = words['syntax']
    reverse = (v==receive)&(prep==from_)
    valid = ((v==send)&(prep==to))|reverse
    valid &= (a!=b)&np.isin(a,words['people'])&np.isin(b,words['people'])
    giver = np.where(reverse,b,a)
    receiver = np.where(reverse,a,b)
    same(giver[0,::2],receiver[0,1::2],'paired givers')
    same(receiver[0,::2],giver[0,1::2],'paired recipients')
    same(noun[0,::2],noun[0,1::2],'paired objects')
    role = valid&(giver==giver[0])&(receiver==receiver[0])
    flip = valid&(giver==receiver[0])&(receiver==giver[0])
    valid &= np.isin(noun,words['objects'])
    exact = valid&(noun==noun[0])
    require((exact[0]&role[0]).all(),'Unreadable original event')
    return np.stack((exact&role,~valid,exact&flip,role),axis=-1)


def source(folder,f257,result,meta):
    ref,cfg = record(f257,meta['f257'])
    require(ref['decision']=='success','F257 corpus failed')
    pieces = load(check(f257/'pieces.json',cfg['artifacts']['pieces.json']))
    words = vocabulary([bytes.fromhex(s) for s in pieces])
    freq = ref['splits']['train']['frequencies']
    require(len(freq)==10000 and min(freq)>=0 and sum(freq)==ref['splits']['train']['tokens'],
            'Training counts do not match the source')
    stream = np.fromfile(check(f257/'report.bin',ref['splits']['report']['sha']),dtype='<u2')
    with raw(folder,result,'panel') as panel:
        require(set(panel.files)==set(meta['panel']),'Unexpected source panel')
        for k,v in panel.items():
            require(sha256(np.ascontiguousarray(v)).hexdigest()==meta['panel'][k],f'Changed panel field {k}')
        x = ids(panel['ids'],(STORY_COUNT,64))
        same(x,stream[np.arange(STORY_COUNT)[:,None]*768+np.arange(64)],'report offsets')
        bits = np.unpackbits(panel['packed14'],axis=1).reshape(len(x),64,14)
        same(x,bits@(2**np.arange(13,-1,-1)),'112-byte reference')
        same(panel['names'],words['names'],'name list')
        y = ids(panel['event_ids'],(PAIRS*2,64))
        rows,slots = panel['event_rows'],panel['event_slots']
        require(len(set(rows.tolist()))==len(rows)==2*PAIRS and rows.min()>=0 and rows.max()<3072,
                'Missing F285 passage references')
        h,n,g,b = np.indices((12,8,2,2)).reshape(4,-1)
        same(slots,((h+n+2*g+b)%4).repeat(2),'event positions')
        swapped = y[::2].copy()
        i = np.arange(PAIRS)[:,None]
        j = slots[::2,None]*16+[4,10]
        swapped[i,j] = swapped[i,j[:,::-1]]
        same(swapped,y[1::2],'actor swaps')
    return dict(x=x,y=y,rows=rows,slots=slots,pieces=pieces,words=words,freq=freq)


def strata(x,freq,names):
    f = np.asarray(freq)[x]
    masks = dict(names=np.isin(x,names),rare=f<1000,common=f>=10000)
    for key,focus in list(masks.items()):
        padded = np.pad(focus,((0,0),(1,1)))
        masks['near_'+key] = ~focus&(padded[:,:-2]|padded[:,2:])
    return masks


def cycles(x):
    """Exact rows only. The first recurrence determines a transient and a period."""
    found = np.full((x.shape[1],2),[-1,0],dtype=np.int16)
    for i,series in enumerate(x.transpose(1,0,2)):
        seen = {}
        for t,row in enumerate(series):
            first = seen.setdefault(bytes(row),t)
            if first!=t:
                same(series[first:first+len(series)-t],series[t:],'deterministic repetition')
                found[i] = first,t-first
                break
    return found


def case_bits(labels,masks):
    require(masks.keys()==labels.keys(),'Case definitions differ')
    return sum(masks[k].astype('u2')<<i for i,k in enumerate(labels))


def case_masks(first,recurrence,x,groups,y,flags):
    start,d = recurrence.T
    changed = first>0
    repaired = ((x[1:-1]!=x[0])&(x[2:]==x[0])).any((0,2))
    all_stories = np.ones(len(d),bool)
    stories = case_bits(STORY_CASES,dict(
        all=all_stories,late=(first>1).any(1),locked=(d==1)&(start>0),cycle=d>1,
        open=d==0,names=(changed&groups['names']).any(1),rare=(changed&groups['rare']).any(1),
        same=(d==1)&(start==0),**{'return':repaired}))
    good,bad,flip,_ = flags[1:].transpose(2,0,1)
    pair = lambda m: m.reshape(-1,2).any(1)
    events = case_bits(EVENT_CASES,dict(
        all=np.ones(y.shape[1]//2,bool),lost=pair(good[0]&~good.all(0)),first=pair(~good[0]),
        reversal=pair(flip.any(0)),merged=(y[-1,::2]==y[-1,1::2]).all(1),
        invalid=pair(bad.any(0)),survive=~pair(~good.all(0))))
    return stories,events


def event_stats(flags,y,t):
    good,bad,reverse,role = flags[t].T
    pair = lambda v:v[::2]&v[1::2]
    first = flags[1,:,0]
    held = flags[1:t+1,:,0].all(0)
    def survival(m,n):
        a,b = int(m.sum()),int(n.sum())
        return dict(initial=a,count=b,rate=b/a if a else None,descriptive_only=a<20)
    merged = (y[t,::2]==y[t,1::2]).all(1)
    require(not (merged&pair(good)).any(),'A merged pair cannot retain both events')
    return dict(arguments=int(good.sum()),invalid=int(bad.sum()),wrong=int((~bad&~good).sum()),
                reversed=int(reverse.sum()),roles_only=int(role.sum()),
                pairs=int(pair(good).sum()),merged=int(merged.sum()),
                survival=survival(first,held),pair_survival=survival(pair(first),pair(held)))


def distribution(rows):
    counts = Counter(map(bytes,rows))
    return dict(distinct=len(counts),max_share=max(counts.values())/len(rows))


def summarize(x,y,wire,first,rec,flags,groups):
    """Recount every displayed point estimate from saved bytes, with separate denominators."""
    passes = {}
    source = x[0]
    initial = source==x[1]
    start,d = rec.T
    leaders = np.unique(source,axis=0,return_index=True)[1]
    for t in TIMES:
        current = x[t]
        good = current==source
        late = (first>1)&(first<=t)
        untouched = (first==0)|(first>t)
        seen = (d>0)&(start+d<=t)
        occupancy = Counter(map(bytes,current[leaders]))
        dist = dict(roots=distribution(wire[t-1]),texts=distribution(current),
                    merged_sources=sum(n for n in occupancy.values() if n>1))
        outcome = dict(correct_fixed=int((seen&(d==1)&(start==0)).sum()),
                       wrong_fixed=int((seen&(d==1)&(start>0)).sum()),
                       cycle=int((seen&(d>1)).sum()),unresolved=int((~seen).sum()))
        missing = int((~(source[:,:,None]==current[:,None,:]).any(2)).sum())
        changed = dict(intact=int(untouched.sum()),restored=int((good&~untouched).sum()),
                       wrong=int((~good).sum()),erased=missing,elsewhere=int((~good).sum())-missing)
        detail = {}
        for label,z in groups.items():
            detail[label] = dict(accuracy=float(good[z].mean()) if z.any() else None,
                                 damage=float(late[z].mean()) if z.any() else None)
        passes[str(t)] = dict(token=float(good.mean()),exact=float(good.all(1).mean()),
                              leaf=float(good.reshape(-1,8).all(1).mean()),
                              stable_rows=float((x[t-1]==current).all(1).mean()),
                              lost=int((initial&~good).sum()),recovered=int((~initial&good).sum()),
                              damage=float(late.mean()),net=float(good.mean()-initial.mean()),
                              positions=changed,cycles=outcome,diversity=dist,groups=detail,
                              event=event_stats(flags,y,t))
    high = max(v['diversity'][k]['max_share'] for v in passes.values() for k in ['roots','texts'])
    donor = float((source==np.roll(x[16],len(source)//2,axis=0)).mean())
    return dict(passes=passes,dominant=high,donor=donor,initial_wrong_rows=int((~initial.all(1)).sum()))


def qualify(record):
    last = record['passes']['16']
    bounds = record['intervals']
    for name in ('damage','net'):
        verify(last[name],bounds[name]['delta'],'interval.'+name)
        low,high = bounds[name]['ci95']
        require(-1<=low<=high<=1,'Bad saved interval')
    checks = dict(damage=last['damage']<=.01,upper=bounds['damage']['ci95'][1]<=.01,
                  fidelity=last['token']>=.95,donor=last['token']-record['donor']>=.30-1e-12,
                  diversity=record['dominant']<=.05)
    if all(checks.values()):
        decision = 'success'
    elif all(val for key,val in checks.items() if key!='upper'):
        decision = 'inconclusive'
    else:
        decision = 'negative'
    return dict(checks=checks,decision=decision)


def traces(folder,result,name,panel,groups):
    expected = result['arms'][name]
    ref,width,_ = WRITERS[name]
    verify(dict(study=ref,width=width),result['writers'][name],name)
    with raw(folder,result,name) as f:
        x = ids(f['x'],(17,STORY_COUNT,64))
        y = ids(f['event'],(17,PAIRS*2,64))
        same(panel['x'],x[0],'original stories')
        same(panel['y'],y[0],'original transfers')
        same(f['donor'],np.roll(x[16],STORY_COUNT//2,axis=0),'rotated roots')
        wire = f['wire']
        require(wire.shape==(16,len(x[0]),width) and wire.dtype==np.uint8,'Wrong stored root width')
        first = np.zeros_like(x[0],dtype='u1')
        for t in range(16,0,-1):
            first[x[t]!=x[0]] = t
        same(f['first'],first,'first error times')
        same(f['row_correct'],(x[1:]==x[0]).sum(2),'row fidelity')
        rec = cycles(x)
        same(f['recurrence'],rec,'repeat times')
        flags = handoffs(y,panel['slots'],panel['words'])
        same(f['fields'],flags,'giver, receiver and object')
    stats = summarize(x,y,wire,first,rec,flags,groups)
    stats.update(width=width,intervals=expected['intervals'])
    stats.update(qualify(stats))
    verify(stats,expected,name)
    masks = case_masks(first,rec,x,groups,y,flags)
    return stats,(x,y),masks


def pack(values,dtype='<u2'):
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode('ascii')


def edits(x):
    """Store each edit in three bytes. Four bits for time, six for position, 14 for ID."""
    require(x.shape[0]==17 and x.shape[2]==64 and x.min()>=0 and x.max()<10000,'Invalid trace')
    row,t,pos = np.nonzero((x[:-1]!=x[1:]).transpose(1,0,2))
    counts = np.bincount(row,minlength=x.shape[1])
    values = (t<<20)|(pos<<14)|x[t+1,row,pos]
    raw = values.astype('<u4').view('u1').reshape(-1,4)[:,:3]
    return dict(counts=pack(counts),edits=pack(raw,'u1'))


def rows_for(total,masks,labels,stride):
    # Keep each method's first example of every displayed case, even a very rare cycle.
    chosen = set(range(0,total,stride))
    for groups in masks:
        for bit in range(len(labels)):
            eligible = np.flatnonzero(groups&(1<<bit))
            if len(eligible):
                chosen.add(int(eligible[0]))
    return np.array(sorted(chosen),dtype=int)


def encode(data):
    return json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')


def payload(panel,histories,flags,cap=DATA_CAP):
    """Use all trajectories when possible. Otherwise take the same subset for every reader."""
    meta = dict(pieces=panel['pieces'],words=panel['words'],freq=panel['freq'],
                storyLabels=STORY_CASES,pairLabels=EVENT_CASES)
    # Avoid constructing the full payload in an unusually unstable archive.
    costs = {k:tuple((z[:-1]!=z[1:]).sum((0,2)) for z in v) for k,v in histories.items()}
    for stride in [1<<k for k in range(13)]:
        s = rows_for(len(panel['x']),[v[0] for v in flags.values()],STORY_CASES,stride)
        pairs = rows_for(len(panel['y'])//2,[v[1] for v in flags.values()],EVENT_CASES,stride)
        e = np.column_stack([2*pairs,2*pairs+1]).ravel()
        if sum(4*(a[s].sum()+b[e].sum()) for a,b in costs.values())>cap:
            continue
        bank = {}
        for k,(x,y) in histories.items():
            bank[k] = dict(width=WRITERS[k][1],ref=WRITERS[k][0],
                           stories=edits(x[:,s]),pairs=edits(y[:,e]),
                           storyMask=pack(flags[k][0][s]),pairMask=pack(flags[k][1][pairs]))
        data = dict(**meta,readers=bank,rows=s.tolist(),pairs=pairs.tolist(),
                    stories=pack(panel['x'][s]),events=pack(panel['y'][e]),
                    slots=panel['slots'][e].tolist(),sourceRows=panel['rows'][e].tolist())
        blob = encode(data)
        if len(blob)<=cap:
            return blob,dict(stride=stride,stories=len(s),pairs=len(pairs))
    raise ValueError('Insufficient space for the required examples')


def collect(root,pin,batch=None):
    require(re.fullmatch('[0-9a-fA-F]{64}',pin),'Provide the F305 verified.json SHA-256')
    paths = {n:root_path(root,batch,n) for n in RECORDS}
    folder = paths[305]
    report,meta = record(folder,pin.lower())
    require(report['writers']==meta['writers'] and report['groups']==meta['groups']
            and report['include_edges']==meta['include_edges'],'Inconsistent F305 setup')
    names = [k for k in WRITERS if k!='Edges' or meta['include_edges']]
    require(set(report['writers'])==set(report['arms'])==set(names)
            and set(report['raw'])==set(names)|{'panel'},'Unexpected F305 policy list')
    panel = source(folder,paths[257],report,meta)
    groups = strata(panel['x'],panel['freq'],panel['words']['names'])
    coverage = {k:dict(count=int(v.sum()),rows=int(v.any(1).sum())) for k,v in groups.items()}
    verify(coverage,report['groups'],'positions')
    stats,history,masks = {},{},{}
    for name in names:
        stats[name],history[name],masks[name] = traces(folder,report,name,panel,groups)
    require(stats['Mean']['decision']==report['decision'],'Wrong primary outcome')
    effects = {}
    pairs = [(k,'Mean') for k in names if k!='Mean']
    if 'Edges' in names:
        pairs.append(('Edges','Hybrid'))
    for a,b in pairs:
        pair = effects[a+'-'+b] = report['paired'][a+'-'+b]
        for key in ('accuracy','damage'):
            field = 'token' if key=='accuracy' else key
            diff = stats[a]['passes']['16'][field]-stats[b]['passes']['16'][field]
            verify(diff,pair[key]['delta'],a+'-'+b+'.'+key)
            lo,hi = pair[key]['ci95']
            require(-1<=lo<=hi<=1,'Invalid paired interval')
    data,sample = payload(panel,history,masks)
    return dict(stats=stats,paths=paths,writers=report['writers'],payload=data,examples=sample,
                groups=coverage,paired=effects,pins={305:pin.lower(),257:meta['f257']})


def esc(text):
    return escape(str(text),quote=True)


def pct(p):
    return '—' if p is None else f'{100*p:.2f}%'


def delta(p):
    return f'{100*p:+.2f}' if p else '0.00'


def bounds(interval,sign=False):
    low,high = interval['ci95']
    fmt = delta if sign else pct
    return f'{fmt(low)} to {fmt(high)}'


def table(label,columns,rows,ident=''):
    def header(row):
        return ''.join(f'<th scope="col">{esc(c)}</th>' for c in row)
    def cells(row):
        title,*values = row
        rest = ''.join(f'<td data-label="{esc(col)}">{v}</td>'
                       for col,v in zip(columns[1:],values,strict=True))
        return f'<tr><th scope="row">{title}</th>{rest}</tr>'
    body = ''.join(cells(row) for row in rows)
    attr = f' id="{esc(ident)}"' if ident else ''
    return (f'<div class="table"><table{attr}><caption>{esc(label)}</caption>'
            f'<thead><tr>{header(columns)}</tr></thead><tbody>{body}</tbody></table></div>')


def metric(heading,number,description):
    return f'<div><b>{esc(heading)}</b><strong>{esc(number)}</strong><small>{esc(description)}</small></div>'


def intro(id_,caption,heading,body):
    return (f'<p class="overline">F305 · {esc(caption)}</p><h1 id="{id_}">{esc(heading)}</h1>'
            f'<p class="lede">{body}</p>')


def chooser(key,label,choices):
    options = ''.join(f'<option value="{esc(k)}">{esc(text)}</option>' for k,text in choices.items())
    return f'<label>{esc(label)}<select id="{key}">{options}</select></label>'


def controls(page,id_,heading):
    options = {k:f'{k} · {v["width"]:,} B' for k,v in page['stats'].items()}
    story = id_=='s'
    what = 'Story' if story else 'Pair'
    compare = ''
    if story:
        compare = chooser('s-compare','Compare with',
                          dict(original='Original',previous='Previous copy',first='Copy 1',**options))
    return f'''
    <div class="titlebar"><h2>{esc(heading)}</h2>
      <a class="bookmark" id="{id_}-link" href="#{id_}">Link to selection ↗</a></div>
    <div class="controls">
      {chooser(id_+'-reader','Reader',options)}
      {chooser(id_+'-filter','Find an example',{})}
      <div class="field"><label for="{id_}-row">{what}</label><span class="pager">
        <button type="button" id="{id_}-prev" aria-label="Previous {what.lower()}">‹</button>
        <select id="{id_}-row" aria-label="{what} number"></select>
        <button type="button" id="{id_}-next" aria-label="Next {what.lower()}">›</button>
      </span></div>
      {compare}
    </div>
    <div class="time" id="{id_}-time">
      <button id="{id_}-play" type="button" aria-label="Play the copies in order" aria-pressed="false">▶ Play</button>
      <label for="{id_}-copy">Copy <output id="{id_}-count" for="{id_}-copy">16</output> / 16</label>
      <input type="range" min="1" max="16" value="16" step="1" id="{id_}-copy" aria-label="Copy number">
      <div class="jumps" aria-label="Jump to a copy">
      {''.join(f'<button type="button" data-copy="{t}" aria-label="Copy {t}">{t}</button>' for t in TIMES)}
      </div>
    </div>'''


def sample_note(page):
    sample = page['examples']
    if sample['stride']==1:
        return ('Every reader includes all 2,048 story excerpts and 384 handoff pairs. '
                'The menus use one-based source numbers. The files start at zero.')
    return (f'The menus include {sample["stories"]:,} stories and {sample["pairs"]:,} pairs, '
            f'starting from 1 with a step of {sample["stride"]}, plus the first case of each type for each reader. '
            'Scores use every source. The menus start at 1 and the files at 0.')


def badges(page,stories):
    cards = []
    for k,stats in page['stats'].items():
        first,last = stats['passes']['1'],stats['passes']['16']
        hidden = '' if k=='Mean' else ' hidden'
        cards.append(f'<div class="metrics" data-reader="{k}"{hidden}>')
        if stories:
            cards.extend([
                metric(k+' · first copy',pct(first['token']),'of original subwords match'),
                metric(k+' · copy 16',pct(last['token']),f'{round(last["exact"]*2048):,} of 2,048 rows exactly right'),
                metric('Settled with errors',f'{last["cycles"]["wrong_fixed"]:,}',
                       f'of {stats["initial_wrong_rows"]:,} rows wrong on copy 1'),
            ])
        else:
            a,b = first['event'],last['event']
            cards.extend([
                metric(k+' · intact on copy 1',f'{a["arguments"]:,} / 768','all three fields match'),
                metric(k+' · intact on copy 16',f'{b["arguments"]:,} / 768','includes any recoveries'),
                metric('Both directions survive',f'{b["pair_survival"]["count"]:,} / 384','every copy in both passages'),
            ])
        cards.append('</div>')
    return ''.join(cards)


def story_page(page):
    summaries = []
    for k,arm in page['stats'].items():
        end = arm['passes']['16']
        hidden = '' if k=='Mean' else ' hidden'
        summaries.append(f'<p class="summary" data-reader="{k}"{hidden}>{k} lost <strong>{pct(end["damage"])}</strong> '
                         'of all positions at least once after getting them right on copy 1. '
                         f'At copy 16, {end["lost"]:,} of the initial hits were wrong and '
                         f'{end["recovered"]:,} initial misses were correct.</p>')
    parts = [
        intro('story-title','Repeated copying','What survives 16 copies?',
              'A frozen Transformer packs 64 subwords into one summary and reads it back. '
              'Each new copy starts from the last reading. The original stays with the scorer.'),
        badges(page,True),
        '<section class="live box" id="story" aria-label="Explore saved story copies">',
        controls(page,'s','Follow one story'),
        '''<div class="reading-panels">
             <article class="source" id="s-source"><div class="card-head" id="s-left"></div>
               <div class="text" id="s-start"></div></article>
             <article class="sheet"><div class="card-head" id="s-right"></div>
               <div class="text" id="s-end"></div></article>
           </div>
           <div class="line key"><span><i class="bad"></i>Wrong on 1 and now</span>
             <span><i class="late"></i>Right on 1, wrong now</span><span><i class="restored"></i>Restored</span>
             <span>Colors compare each copy with the original.</span></div>
           <div id="s-status" class="notice" aria-live="polite"></div>
           <p class="quiet" id="s-step"></p>
           <section class="mapbox" aria-labelledby="map-title">
             <div class="titlebar"><h3 id="map-title">Every copy, one square per subword</h3>
               <span class="note">Choose a position in the map or use the arrows below.</span></div>
             <div class="grid-map">
               <div class="axis"><span>Copy</span><span>1</span><span>16</span></div>
               <div class="matrix"><canvas id="s-map" width="1280" height="320"
                 aria-label="Sixteen copies by 64 positions. Use the copy slider and position buttons to explore."></canvas>
                 <i id="s-line"></i><b id="s-column"></b>
               </div>
             </div>
             <div class="col-axis"><span>1</span><span>16</span><span>32</span><span>48</span><span>64</span></div>
             <div class="inspection">
               <div class="pager">
                 <button type="button" id="word-prev" aria-label="Previous position">‹</button>
                 <label for="s-word">Position</label>
                 <select id="s-word" aria-label="Subword position"></select>
                 <button type="button" id="word-next" aria-label="Next position">›</button>
               </div>
               <div class="annotation"><div id="s-token"></div><p id="s-detail"></p></div>
             </div>
           </section>
           <details id="changes"><summary id="change-title">Changed positions</summary><div id="change-list"></div></details>
           <details id="cross"><summary>Same story through every reader</summary>
             <p class="note">Select any other reader to compare its whole text above. The first two scores
               count correct positions out of 64. The last column follows the position selected in the map.</p>
             <div class="table"><table id="parallel">
               <caption id="compare-title">Compare copies</caption>
               <thead><tr><th scope="col">Reader</th><th scope="col">Bytes</th><th scope="col">Copy 1</th>
               <th scope="col" id="compare-step">Selected copy</th><th scope="col">Outcome by 16</th>
               <th scope="col" id="compare-focus">Position</th></tr></thead>
               <tbody id="cross-rows"></tbody>
             </table></div>
           </details>''',
        f'<p class="note">{sample_note(page)} The filters use the entire 16-copy history. '
        'A subword can be part of a larger word. A dotted underline marks a blank piece. '
        'The position display uses ␠ for a leading space and <code>\\xNN</code> for unreadable bytes.</p>',
        '</section>',
        '<h2>When the text stops changing</h2>',
        '<p>Two identical adjacent copies reveal a <strong>fixed point</strong>. The frozen, deterministic '
        'reader will keep repeating that text, errors included. A loop through several different texts '
        'is a longer cycle.</p>',
        *summaries,
        '<p class="note">Each example is an excerpt from an open TinyStories stream. Some begin or end mid-sentence. '
        'Selecting another reader keeps the same excerpt. <a href="#readers">See all readers and storage costs →</a></p>',
    ]
    return ''.join(parts)


def handoff_page(page):
    parts = [
        intro('handoff-title','Controlled meaning check','Who gave what to whom?',
              'The two passages swap only the names in one sentence. Every reader receives all 64 subwords. '
              'The scorer checks the giver, receiver and object at the known sentence location.'),
        badges(page,False),
        '<section class="live box" id="handoff" aria-label="Compare two swapped handoffs">',
        controls(page,'h','Follow the swapped names'),
        '<div class="reading-panels" id="h-cards">',
    ]
    for i,label in enumerate(('A','B')):
        parts.append(f'''
        <article class="sheet transfer">
          <div class="card-head" id="h-title{i}">Passage {label}</div>
          <div id="h-original{i}" class="text"></div><div id="h-roles{i}" class="roles"></div>
          <div class="rule"></div><div class="card-head" id="h-copy{i}"></div>
          <div id="h-actual{i}" class="text"></div><div class="roles" id="h-out{i}"></div>
          <div id="h-track{i}" class="track" aria-label="Event outcomes for passage {label}"></div>
          <details><summary>Compare full passages</summary>
            <p class="note">Original</p><div class="text" id="h-full{i}"></div>
            <p class="note" id="h-full-label{i}"></p><div class="text" id="h-full-copy{i}"></div>
          </details>
        </article>''')
    parts.append('''</div><div class="line key"><span><i class="good"></i>Intact</span>
        <span><i class="late"></i>Roles reversed</span><span><i class="bad"></i>Other wrong event</span>
        <span><i class="invalid"></i>Unrecognized</span><span>Select a square to jump to that copy.</span></div>
        <div id="h-status" class="notice" aria-live="polite"></div>
        <p class="note" id="h-info"></p>
        <p class="note">Gold marks the two names in the original. Underlines mark changed pieces in each copy.
        A correct event can survive other word changes. Once both entire passages read identically, a
        deterministic reader cannot recover the original distinction from the text alone.</p>
      </section>
      <h2>Can both transfers survive?</h2>
      <p>Each pair starts with opposite transfers. A single guessed direction can keep at most one of the two
      correct. The stricter measure checks both directions on every copy.</p>''')
    rows = []
    for k,arm in page['stats'].items():
        z = arm['passes']['16']['event']
        hold = z['pair_survival']
        rows.append([k,hold['initial'],hold['count'],z['pairs'],z['merged']])
    parts.append(table('Reversal pairs out of 384',['Reader','Intact on 1','Intact throughout',
                      'Intact on 16','Merged on 16'],rows,'pair-counts'))
    rows = []
    for k,arm in page['stats'].items():
        z = arm['passes']['16']['event']
        rows.append([k,z['arguments'],z['wrong'],z['invalid'],z['reversed'],z['roles_only']])
    parts.append(table('Individual passages on copy 16 out of 768',
                       ['Reader','Intact','Wrong','Unrecognized','Reversed','Roles intact'],rows,'event-counts'))
    parts.append('''<p class="note">The first three counts partition all 768 passages. Reversals have the right
       object and the opposite transfer. Roles intact ignores a wrong or missing object. The grammar recognizes
       “handed … to” and “received … from” with two different known names and one of 48 object words.
       The check tests five word slots. It cannot recognize every paraphrase or evaluate an entire story.</p>''')
    return ''.join(parts)


def reader_table(page):
    rows = []
    for name,arm in page['stats'].items():
        p,q = (arm['passes'][k] for k in ('1','16'))
        rows.append([f'<a href="#story?reader={name}">{name} ↗</a>',f'{arm["width"]:,} B',
                     pct(p['token']),pct(q['token']),pct(q['damage']),f'{round(q["exact"]*2048):,}'])
    return table('Same 2,048 stories · 131,072 positions',
                 ['Reader','Root','Copy 1','Copy 16','New losses','Exact on 16'],rows,'formats')


def time_chart(page):
    menu = chooser('trend-reader','Reader',{k:k for k in page['stats']})
    parts = ['<section class="live" id="repeats"><h2>Does the repeated text still match?</h2>',
             '<p>These two bars use the same 2,048 passages. A row can repeat its previous copy '
             'perfectly while still differing from the original.</p>',
             f'<div class="plot"><div class="trend-head">{menu}<div class="line key">'
             '<span><i class="phase0"></i>Matches the original</span>'
             '<span><i class="phase1"></i>Matches the previous copy</span></div></div>']
    for name,arm in page['stats'].items():
        hidden = '' if name=='Mean' else ' hidden'
        parts.append(f'<div data-series="{name}"{hidden}>')
        for t in TIMES:
            parts.append(f'<div class="trend"><b>Copy {t}</b>')
            for i,(key,label) in enumerate([('exact','original'),('stable_rows','previous')]):
                x = arm['passes'][str(t)][key]
                parts.append(f'<span class="meter" aria-hidden="true"><i class="phase{i}" '
                             f'style="width:{x*100:.5f}%"></i></span>'
                             f'<span aria-label="Matches {label} · {pct(x)}">{pct(x)}</span>')
            parts.append('</div>')
        parts.append('</div>')
    parts.append('</div><p class="note">The original is the starting text for copy 1, so the first bars match. '
                 'All bars run from 0% to 100%. Each comparison requires all 64 positions.</p></section>')
    return ''.join(parts)


def outcomes(page):
    labels = ['Correct and fixed','Wrong and fixed','Longer cycle','No repeat']
    legend = ''.join(f'<span><i class="phase{i}"></i>{v}</span>' for i,v in enumerate(labels))
    parts = [f'<div class="plot"><div class="line key">{legend}</div>']
    for name,arm in page['stats'].items():
        result = arm['passes']['16']['cycles']
        values = [result[k] for k in ('correct_fixed','wrong_fixed','cycle','unresolved')]
        row = ''.join(f'<i class="phase{i}" style="width:{n/2048*100:.5f}%" '
                      f'title="{labels[i]} · {n:,}"></i>' for i,n in enumerate(values))
        data = ''.join(f'<span><i class="phase{i}"></i>{n:,}</span>' for i,n in enumerate(values))
        alt = ', '.join(f'{n:,} {key}' for key,n in zip(labels,values))
        parts.append(f'<div class="plotrow" aria-label="{name} · {alt}"><b>{name}</b>'
                     f'<div class="stacked">{row}</div><div class="counts">{data}</div></div>')
    return ''.join(parts)+'</div>'


def reader_details(page):
    html = []
    for name,arm in page['stats'].items():
        writer = page['writers'][name]
        at = arm['passes']['16']
        loss = at['positions']
        steps = f'{writer["steps"]:,} training steps'
        if writer['stopped']:
            steps += ' · stopped early'
        html.append(f'<details id="detail-{name}"><summary>{name} · F{writer["study"]} · {arm["width"]:,} B</summary>'
                    f'<p>{WRITERS[name][2]} {steps} in this training stage.</p>')
        rows = []
        for t in TIMES:
            q = arm['passes'][str(t)]
            rows.append([t,pct(q['token']),pct(q['leaf']),pct(q['exact']),pct(q['stable_rows']),pct(q['damage'])])
        html.append(table('Fidelity and stability on the full report',
                          ['Copy','Subwords','8 intact','64 intact','Same as prior','New losses'],rows))
        html.append(f'''<p class="note">The 8 and 64 columns count complete groups of that size.
            “Same as prior” compares each whole row with the previous text. For copy 1 the prior is the original.</p>
            <p>Of 131,072 positions, <strong>{loss["intact"]:,}</strong> stayed intact,
            <strong>{loss["restored"]:,}</strong> changed and came back, and
            <strong>{loss["wrong"]:,}</strong> were wrong on copy 16. For {loss["erased"]:,} of the wrong
            positions, the original ID no longer appeared anywhere in the row.</p>''')
        rows = []
        for k,title in REGIONS.items():
            g = at['groups'][k]
            rows.append([title,f'{page["groups"][k]["count"]:,}',pct(g['accuracy']),pct(g['damage'])])
        html.append(table('Source positions on copy 16',['Group','Positions','Correct','New losses'],rows))
        html.append('<p class="note">The 24 name markers require one space-prefixed ID. Rare IDs occurred fewer '
                    'than 1,000 times in training, common IDs at least 10,000. “Beside” covers immediate '
                    'neighbors outside each group within the same row. Groups can overlap.</p></details>')
    return ''.join(html)


def readers_page(page):
    rows = []
    for k,arm in page['stats'].items():
        last = arm['passes']['16']
        d = last['diversity']
        rows.append([k,f'{d["roots"]["distinct"]:,}',f'{d["texts"]["distinct"]:,}',
                     f'{d["merged_sources"]:,}',pct(d['texts']['max_share'])])
    missing = '' if 'Edges' in page['stats'] else (
        '<p class="note">F298 Edges had no verified archive at preflight. This comparison keeps the other four readers.</p>')
    return ''.join([
        intro('readers-title','All readers','Stability and fidelity',
              'Getting the same answer twice is easy if a reader always produces the same text. '
              'The comparison checks both the original words and the spread of outputs.'),
        reader_table(page),
        '<p class="note">Copy 1 and 16 show correct subwords. New losses count positions correct on copy 1 '
        'and wrong at least once later, divided by all positions. Exact counts complete rows on copy 16.</p>',
        '<p class="summary">Direct storage needs <strong>112 bytes</strong> for 64 IDs at 14 bits each. '
        'A 96-byte root saves 16 bytes before shared weights. A 1,024-byte root costs over nine times '
        'as much as the direct record. The direct record preserves every ID.</p>',missing,time_chart(page),
        '<h2>Where the copies settle</h2>',outcomes(page),
        '<p class="note">Each bar divides all 2,048 original rows into four outcomes by copy 16. '
        'No repeat leaves open the possibility of a longer cycle or a later fixed point.</p>',
        table('Diversity on copy 16',['Reader','Distinct roots','Distinct texts','Merged sources','Top text'],rows,'diversity'),
        '<p class="note">Merged sources counts distinct originals now sharing a full output with at least '
        'one other distinct original. Top text is the largest share producing one output.</p>',
        '<h2>What changes first?</h2>',
        '<p>Open a reader to compare earlier copies, marker words and their neighbors. '
        'Training objectives and budgets differ, so format alone cannot explain differences.</p>',reader_details(page),
        '<p class="note"><a href="#handoffs">Compare events with the names swapped →</a>'
        ' · <a href="#evidence">Check the thresholds for Mean →</a></p>',
    ])


def evidence_page(page,base):
    reference = page['stats']['Mean']
    final = reference['passes']['16']
    verdict = {'success':'Passed','inconclusive':'Inconclusive','negative':'Missed at least one threshold'}
    status = verdict[reference['decision']]
    def precise(value,cutoff,unit='%'):
        if 0<abs(cutoff-value)<.00005:
            return f'{value*100:.5f}'+unit
        return f'{value*100:.2f}'+unit
    screen = [
        ('New losses',precise(final['damage'],.01),'At most 1%','damage'),
        ('95% upper bound',precise(reference['intervals']['damage']['ci95'][1],.01),'At most 1%','upper'),
        ('Correct on copy 16',precise(final['token'],.95),'At least 95%','fidelity'),
        ('Lead over rotated roots',precise(final['token']-reference['donor'],.30,' points'),
         'At least 30 points','donor'),
        ('Most frequent root or text',precise(reference['dominant'],.05),'At most 5%','diversity'),
    ]
    checks = [[name,val,rule,'Pass' if reference['checks'][key] else 'Miss'] for name,val,rule,key in screen]
    rows = [[k,pct(a['passes']['16']['damage']),bounds(a['intervals']['damage']),
             delta(a['passes']['16']['net']),bounds(a['intervals']['net'],True)]
            for k,a in page['stats'].items()]
    pairs = [[esc(k.replace('-',' − ')),bounds(v['accuracy'],True),bounds(v['damage'],True)]
             for k,v in page['paired'].items()]
    files = []
    for n in (305,257):
        links = []
        for file,label in [('verified','Verified JSON'),('setup','Setup JSON')]:
            dest = page['paths'][n]/(file+'.json')
            url = quote(os.path.relpath(dest.resolve(),Path(base).resolve()),safe='/._-')
            links.append(f'<a href="{url}">{label} ↗</a>')
        files.append(f'<article class="record"><div class="titlebar"><b>F{n}</b>'
                     f'<span>{" · ".join(links)}</span></div><code>{page["pins"][n]}</code></article>')
    return ''.join([
        intro('evidence-title','Method and evidence','How the test was scored',
              'F263 Mean is the prespecified primary reader. Other readers provide diagnostics. '
              'Each copy uses fixed weights and the highest-scoring text ID in each position.'),
        f'<h2>Mean · {status}</h2>',
        table('Required checks through copy 16',['Check','Measured','Goal','Result'],checks,'gates'),
        '<p>The donor control opens a real copy-16 packet from 1,024 rows away. The concentration check '
        'uses the largest share of any single packet or entire output on copies 1, 2, 4, 8 and 16.</p>',
        table('95% intervals on the open report',['Reader','New losses','95% interval','Net points','95% interval'],rows),
        '<p class="note">Net points are copy 16 minus copy 1 in percentage points of correct positions. '
        'New losses count a position only once, even if it later recovers.</p>',
        table('Paired differences at copy 16 · 95% intervals in percentage points',
              ['Comparison','Correct','New losses'],pairs),
        '<p class="note">Each comparison subtracts the second reader from the first. Positive fidelity '
        'and negative new losses favor the first. The archived intervals use 5,000 paired resamples of '
        'complete rows. They describe one open panel and one checkpoint per policy.</p>',
        '<h2>What the copies show</h2>',
        '<p>Each pass writes a new root packet, discards the internal states and opens only the serialized '
        'root. The next pass uses the preceding 64 greedy subword IDs directly. No text correction, '
        'sampling, resets or parameter updates occur. This tests repeated encoding with fixed weights. '
        'It cannot measure forgetting from continued training.</p>',
        f'<p>{sample_note(page)} The handoff panel uses a fixed grammar from F285 and stays separate '
        'from the natural story scores. No closed-exam examples are included.</p>',
        '<h2>Verified artifacts</h2><p class="note">The builder checks the supplied F305 digest, the linked '
        'F257 digest, setup and display-file hashes. It recounts the displayed point estimates from '
        'the archives. These local links require the evidence folders. The examples work offline in this file.</p>',
        *files,
    ])


STYLE = r"""
:root{--navy:#142940;--ink:#162b40;--muted:#4a6272;--teal:#00685e;--mint:#dff3eb;--wash:#f7f8f3;
 --paper:#fffefa;--line:#c9d7d8;--gold:#f6c65c;--red:#a33520;--blue:#4165a2;
 --sans:"Avenir Next",system-ui,-apple-system,"Segoe UI",sans-serif;--serif:Charter,Georgia,serif;
 --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;color-scheme:light}
*{box-sizing:border-box}
html{scroll-padding-top:4.85rem}
body{margin:0;color:var(--ink);background:var(--wash);font:1rem/1.55 var(--sans);font-variant-numeric:tabular-nums}
.frame{margin-inline:auto;width:min(66rem,100% - clamp(1.7rem,8vw,7rem))}
a{color:var(--teal);text-underline-offset:.2rem;text-decoration-thickness:1px}
a:hover{color:var(--red)}
:focus-visible{outline:3px solid #467ddd;outline-offset:.19rem}
[hidden]{display:none!important}
.skip{position:fixed;left:-100rem;top:.6rem;background:white;z-index:8}
.skip:focus{left:1rem}
.top{background:var(--navy);color:white}
.top .frame,.brand,nav .frame,footer,.titlebar,.line,.card-head,.inspection,.pager,.jumps,.roles,.counts{
 display:flex;align-items:center}
.top .frame{justify-content:space-between;gap:1rem;padding:1rem 0}
.brand{font-size:1.06rem;font-weight:700}
.brand i{width:10px;height:22px;border-radius:2px;background:#93e5c7;transform:skewX(-12deg);margin-right:4px}
.brand i+i{background:#f8e77d;margin-right:.76rem}
.top a{color:#e0f8f1;font-size:.91rem;font-weight:660;padding:.4rem 0}
nav{position:sticky;top:0;z-index:5;background:var(--wash)}
nav .frame{gap:.6rem;padding:.53rem 0;border-bottom:1px solid var(--line)}
nav a{flex:1;text-decoration:none;color:var(--teal);text-align:center;font-weight:680;
 font-size:.96rem;padding:.62rem .15rem;border-radius:.46rem}
nav a[aria-current]{background:var(--teal);color:white}
nav a:hover:not([aria-current]){background:var(--mint);color:var(--teal)}
.chapter{padding:clamp(1.55rem,3.8vw,2.7rem) 0 2.5rem}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(2.2rem,5.18vw,4.1rem)/1.06 var(--serif);
 letter-spacing:-.045em;text-wrap:balance}
h2{font-size:clamp(1.7rem,3.18vw,2.3rem);letter-spacing:-.035em;margin:1.9rem 0 .7rem}
h3{font-size:1.04rem}
p{max-width:78ch;margin:.8rem 0}
.overline,.card-head{font-size:.76rem;letter-spacing:.09em;text-transform:uppercase;font-weight:760}
.overline{color:var(--teal);margin:0 0 .53rem}
.lede{font-size:clamp(1.04rem,1.95vw,1.18rem);line-height:1.47;max-width:75ch}
.note,.quiet,.annotation p{font-size:.895rem;color:var(--muted);max-width:96ch}
.metrics{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem;margin:1.2rem 0}
.metrics>div{display:grid;gap:.21rem;background:var(--paper);border:1px solid var(--line);border-radius:.67rem;
 padding:.84rem 1rem;align-content:start}
.metrics b{font-size:.89rem}
.metrics strong{font:normal clamp(1.94rem,3.4vw,2.52rem)/1.1 var(--serif);font-variant-numeric:lining-nums tabular-nums}
.metrics small{color:var(--muted);font-size:.83rem}
.box{margin-top:1.48rem;padding-top:1.28rem;border-top:1px solid var(--line)}
.titlebar{justify-content:space-between;flex-wrap:wrap;gap:.43rem 1rem;margin-bottom:1rem}
.titlebar h2{margin:0}
.bookmark{font-size:.89rem;font-weight:650}
.controls{display:grid;grid-template-columns:1fr 1.2fr 1fr 1fr;gap:.72rem;align-items:end;margin-bottom:.68rem}
#handoff .controls{grid-template-columns:1fr 1.27fr 1fr}
.controls>label,.controls .field{display:grid;gap:.24rem;min-width:0;color:var(--muted);
 font-size:.815rem;font-weight:680}
button,select{font:610 .92rem/1.3 var(--sans);color:var(--ink);background:var(--paper);padding:.48rem .56rem;
 height:2.78rem;border-radius:.46rem;cursor:pointer;border:1px solid #91a7ab;max-width:100%;min-width:0}
select{width:100%}
button:hover:not(:disabled),select:hover{background:var(--mint);border-color:var(--teal)}
button:disabled{cursor:default;opacity:.5}
button:active:not(:disabled){transform:translateY(1px)}
button[aria-pressed=true],button[aria-pressed=true]:hover:not(:disabled){color:white;background:var(--teal);border-color:var(--teal)}
.pager{gap:.27rem}
.pager button{flex:0 0 2.5rem;padding:.28rem;font-size:1.26rem}
.pager select{flex:1;padding:.43rem}
.time{display:grid;grid-template-columns:6rem auto minmax(3rem,1fr) auto;gap:1rem;align-items:center;
 background:#e8efed;padding:.57rem .65rem;border-radius:.62rem;margin-bottom:.78rem}
.time button{height:2.5rem;font-size:.89rem}
.time label{font-size:.94rem;font-weight:650;white-space:nowrap}
.time output{display:inline-block;text-align:center;min-width:1.25rem}
.time input{accent-color:var(--teal);width:100%;height:2rem;margin:0;min-width:0;cursor:pointer}
.jumps{gap:.32rem}
.jumps button{width:2.52rem;padding:.4rem;font-weight:700}
.reading-panels{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.78rem}
.source,.sheet{min-width:0;border-radius:.67rem;padding:1rem 1.11rem 1.16rem}
.source{background:var(--navy);color:white}
.sheet,.mapbox,.plot{border:1px solid var(--line);background:var(--paper)}
.card-head{justify-content:space-between;gap:.28rem .64rem;color:var(--teal);flex-wrap:wrap}
.source .card-head{color:#abedd9}
.card-head b{font-weight:770}
.card-head span{font-weight:620;text-transform:none;letter-spacing:0;font-size:.85rem}
.text{font:1.27rem/1.47 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere;margin:.55rem 0 0}
.text mark{color:var(--ink);background:#ffebad;border-radius:.15em}
.text .bad,.text .late,.text .restored,.text .miss{border-radius:.1rem;box-decoration-break:clone;
 -webkit-box-decoration-break:clone}
.text .bad{background:#ffe4ac;color:#653c00}
.text .late,.text .miss{background:#ffdbd1;color:#962709}
.text .restored{background:#c6efe1;color:#004c42}
.text .miss{text-decoration:underline solid 1px;text-underline-offset:.15em}
.text .blank{text-decoration:underline dotted 2px;text-underline-offset:.15em}
.text .focus{box-shadow:0 2px 0 0 #4c7acc}
.source .text .focus{box-shadow:0 2px 0 0 #89c5fa}
.key{flex-wrap:wrap;gap:.36rem 1.25rem;margin:.84rem 0;font-size:.84rem;color:var(--muted)}
.key i,.counts i{display:inline-block;width:.73rem;height:.73rem;border-radius:.12rem;margin-right:.36rem;border:1px solid #1530441c}
i.good,i.phase0{background:var(--teal)}
i.bad,i.phase1{background:#efb447}
i.late,i.phase2{background:#c45639}
i.invalid,i.phase3{background:#7d8ca5}
i.restored{background:#39ab97}
.notice,.summary{background:var(--mint);max-width:none;border-radius:.6rem;padding:.78rem 1.02rem;
 margin:.77rem 0;color:#103e3c;font-size:.96rem}
.summary{background:#e6edf5;color:#233f5a}
.notice.error{background:#fae8da;color:#692c1a}
.notice.pending{background:#e4ecf8;color:#203e65}
.quiet{margin:.5rem 0 .9rem}
.mapbox,.plot{padding:1rem 1.1rem;border-radius:.66rem;margin:1.1rem 0}
.mapbox .titlebar,.record .titlebar{margin-bottom:.65rem}
.mapbox .note{font-size:.84rem}
.grid-map{display:grid;grid-template-columns:2.65rem minmax(0,1fr)}
.axis,.col-axis{font:650 .75rem var(--sans);color:var(--muted)}
.axis{display:flex;align-items:end;justify-content:space-between;flex-direction:column;padding-right:.65rem;position:relative}
.axis span:first-child{position:absolute;top:50%;left:0;transform:translateY(-50%);font-weight:550}
.col-axis{margin:.24rem 0 .86rem 2.65rem;display:flex;justify-content:space-between}
.matrix{position:relative;isolation:isolate}
canvas{display:block;width:100%;height:clamp(8.2rem,15vw,12.5rem);cursor:crosshair;touch-action:pan-y}
.matrix i,.matrix b{pointer-events:none;position:absolute;outline:2px solid var(--navy);outline-offset:0;border-radius:1px}
.matrix i{height:6.25%;left:0;right:0}
.matrix b{width:1.5625%;top:0;bottom:0;outline-color:var(--blue)}
.inspection{border-top:1px solid var(--line);padding-top:.9rem;gap:.6rem 1.2rem;flex-wrap:wrap}
.inspection .pager{font-size:.84rem;font-weight:640}
.inspection select{width:4.3rem}
.inspection label{margin-left:.28rem}
.annotation{flex:1 1 22rem;overflow-wrap:anywhere}
.annotation p{margin:.2rem 0 0;font-size:.84rem}
.annotation code,.changes code{color:#193b70;background:#e9eff8;padding:.15rem .32rem;
 border-radius:.22rem;font:.88rem var(--mono);white-space:pre-wrap;overflow-wrap:anywhere}
details{margin-top:.8rem;border-top:1px solid var(--line);padding:.78rem 0 .25rem}
summary{font-weight:660;color:var(--teal);cursor:pointer}
summary:hover{color:var(--red)}
#change-list{display:flex;flex-wrap:wrap;gap:.45rem;padding-top:.65rem}
.changes{display:flex;gap:.5rem;align-items:center;text-align:left;height:auto;min-height:2.7rem;overflow-wrap:anywhere}
.changes b{font-size:.84rem}
.transfer .text{font-size:1.24rem}
.rule{margin:1rem 0;border-top:1px solid var(--line)}
.roles{flex-wrap:wrap;gap:.3rem .65rem;margin-top:.63rem;font-size:.86rem;font-weight:660;
 color:var(--teal);overflow-wrap:anywhere}
.roles b{background:var(--mint);border-radius:.3rem;padding:.23rem .45rem}
.roles.wrong{color:var(--red)}
.roles.wrong b{background:#fbe2d9}
.track{display:grid;grid-template-columns:repeat(16,minmax(0,1fr));gap:3px;margin-top:.84rem}
.track button{border:none;background:none;padding:.33rem 0;border-radius:.22rem;min-width:0;height:2.35rem}
.track button i{display:block;width:100%;height:100%;border-radius:.13rem}
.track button[aria-pressed=true]{outline:2px solid var(--navy);outline-offset:0;background:none;padding:.18rem 2px}
.track button[aria-pressed=true]:hover:not(:disabled){background:none}
.transfer details{padding-bottom:0}
.transfer summary{font-size:.88rem}
.transfer details .text{font-size:1.1rem;margin-top:.16rem}
.transfer details .note{margin-bottom:0}
.table{border:1px solid var(--line);border-radius:.65rem;background:var(--paper);margin:1.05rem 0;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:.92rem}
caption{text-align:left;font-size:.87rem;font-weight:680;padding:.8rem .9rem .3rem}
th,td{text-align:right;padding:.78rem .85rem;border-bottom:1px solid #dfe5e5}
th:first-child{text-align:left}
thead th{color:var(--muted);font-size:.83rem;line-height:1.36}
tbody tr:last-child th,tbody tr:last-child td{border:none}
tbody tr:hover{background:#eff7f1}
.plot .key{margin-top:.1rem}
.plotrow{display:grid;align-items:center;gap:.65rem 1rem;grid-template-columns:5rem 1fr 17rem;margin-top:.85rem;font-size:.9rem}
.counts span{flex:1;text-align:right;font-size:.84rem}
.stacked{display:flex;overflow:hidden;border-radius:.24rem;background:var(--line);height:1.35rem}
.trend-head,.trend-head label{display:flex;align-items:center;gap:.5rem 1rem;flex-wrap:wrap}
.trend-head label{font-size:.86rem;font-weight:650}
.trend-head .key{margin:.2rem 0}
.trend-head select{width:auto;height:2.54rem}
.trend{display:grid;grid-template-columns:4.2rem minmax(0,1fr) 4.3rem;align-items:center;
 column-gap:.78rem;row-gap:.08rem;font-size:.86rem;margin-top:.85rem;text-align:right}
.trend b{grid-row:1/3;text-align:left}
.meter{background:#e9eeed;height:.83rem;border-radius:.14rem;overflow:hidden}
.meter>i{display:block;height:100%}
.record{margin:.85rem 0 .3rem;border-top:1px solid var(--line);padding-top:1rem;font-size:.91rem}
.record code{display:block;color:var(--muted);font:.81rem var(--mono);overflow-wrap:anywhere}
footer{justify-content:space-between;gap:1rem;border-top:1px solid var(--line);padding:1.35rem 0 2.45rem;font-size:.91rem}
@media(max-width:960px){
 .controls,#handoff .controls{grid-template-columns:repeat(2,minmax(0,1fr))}
 #handoff .controls{grid-template-columns:1fr 1.25fr 1fr}
 .time{gap:.65rem}
 .metrics{gap:.68rem}
 .metrics>div{padding:.82rem}
 .metrics b{font-size:.86rem}
 th,td{padding:.65rem .55rem}
 .text,.transfer .text{font-size:1.16rem}
 .source,.sheet{padding:.92rem}
}
@media(max-width:740px){
 html{scroll-padding-top:4.1rem}
 .top .frame{padding:.73rem 0}.brand{font-size:.97rem}.top a{font-size:.81rem}
 nav a{font-size:.83rem;padding:.63rem .05rem}
 nav .frame{gap:.2rem;padding:.38rem 0}
 .chapter{padding-top:1.35rem}
 .metrics{display:block;border-top:1px solid var(--line);margin:.95rem 0}
 .metrics>div{grid-template-columns:minmax(0,1fr) auto;column-gap:.75rem;row-gap:.08rem;
   padding:.59rem 0;border-width:0 0 1px 0;border-radius:0;background:transparent}
 .metrics strong{grid-row:1/3;grid-column:2;align-self:center;font-size:1.78rem}
 .metrics small{font-size:.77rem}
 .titlebar{margin-bottom:.85rem}
 .bookmark{font-size:.83rem}
 .box{margin-top:1.14rem;padding-top:1.05rem}
 .controls,#handoff .controls{grid-template-columns:repeat(2,minmax(0,1fr));gap:.54rem .65rem}
 #handoff .controls>label:nth-child(2){grid-row:2;grid-column:1/-1}
 button,select{font-size:max(.86rem,14px);padding:.42rem}
 .pager button{flex-basis:2.35rem}
 .source,.sheet,.mapbox,.plot{padding:.81rem .92rem}
 .reading-panels{grid-template-columns:minmax(0,1fr);gap:.58rem}
 .card-head{font-size:.72rem}
 .card-head span{font-size:.8rem}
 .text{line-height:1.39}
 .key{font-size:.8rem;gap:.28rem .86rem}
 .notice,.summary{padding:.71rem .84rem;font-size:.9rem}
 .annotation p,.quiet,.note{font-size:.84rem}
 .plotrow{grid-template-columns:4.65rem 1fr;gap:.28rem .52rem;font-size:.84rem}
 .counts{grid-column:2}
 .counts span:first-child{text-align:left}
 .counts span{font-size:.78rem}
 .stacked{height:1.22rem}
 .counts i{margin-right:.18rem}
 .trend{font-size:.8rem;grid-template-columns:3.62rem minmax(0,1fr) 3.75rem;column-gap:.46rem}
 .trend-head .key{gap:.25rem .66rem}
 table,tbody,caption{display:block}
 thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.45rem .68rem;
    padding:.75rem .95rem;border-bottom:1px solid var(--line);font-size:.89rem}
 tbody tr:last-child{border:none}
 tbody th,tbody td{padding:0;border:none;text-align:left;overflow-wrap:anywhere}
 tbody th{grid-column:1/-1}
 td::before{content:attr(data-label);display:block;font-size:.77rem;font-weight:620;color:var(--muted)}
}
@media(max-width:635px){
 .time{grid-template-columns:5rem auto minmax(0,1fr);gap:.36rem .68rem}
 .time label{font-size:.87rem}
 .jumps{grid-column:1/-1}
 .jumps button{flex:1;height:2rem}
 .time button{font-size:.84rem}
 #s-filter,#s-compare,#h-filter{font-size:.84rem}
 .controls>label{grid-column:auto}
 #story .controls>label:nth-child(2){grid-row:2;grid-column:1/-1}
 #story .controls>label:nth-child(4){grid-row:3;grid-column:1/-1}
 .grid-map{grid-template-columns:2.12rem minmax(0,1fr)}
 .col-axis{margin-left:2.12rem}
 .axis,.col-axis{font-size:.69rem}
 .axis{padding-right:.42rem}
 .source,.sheet,.mapbox,.plot{padding:.81rem}
}
@media(max-width:430px){
 .metrics strong{font-size:1.52rem}
 .metrics b{font-size:.8rem}
 .metrics small{font-size:.72rem}
 .brand{font-size:.94rem}
 .controls>label:first-child select{font-size:.81rem;padding:.29rem}
 .pager button{flex-basis:2.13rem}
 .pager select{padding:.32rem}
 .card-head{gap:.14rem .45rem}
 .titlebar h2{width:100%}
 .time{gap:.34rem .48rem}
 nav a{font-size:.76rem}
 tbody tr{grid-template-columns:repeat(2,minmax(0,1fr))}
 .plotrow{grid-template-columns:1fr}
 .counts{grid-column:1}
 .record code{font-size:.76rem}
 .text,.transfer .text{font-size:1.11rem}
}
@media(max-width:360px){
 .frame{width:calc(100% - 1.36rem)}
 .brand i{height:19px;width:8px}
 .brand i+i{margin-right:.54rem}
 .top .frame{gap:.6rem}
 .time{grid-template-columns:4.35rem auto minmax(0,1fr)}
 .metrics strong{font-size:1.32rem}
 .metrics b{font-size:.78rem}
 .metrics small{font-size:.68rem}
 nav a{font-size:.735rem}
 .pager select{font-size:.8rem;padding:.15rem}
 .pager button{flex-basis:2.04rem}
 .controls>label:first-child select{font-size:.78rem}
}
"""


SCRIPT = r"""
'use strict';
(()=>{
const by=id=>document.getElementById(id);
const D=JSON.parse(by('payload').textContent);
const fmt=n=>n.toLocaleString('en-US');
const label=t=>t?'Copy '+t:'Original';
const count=a=>a.reduce((acc,v)=>acc+Number(v),0);
const times=Array.from({length:16},(_,i)=>i+1);
const range=n=>Array.from({length:n},(_,i)=>i);
const same=(a,b)=>a.every((v,j)=>v===b[j]);
const node=(tag,text='',cls='')=>{
  const el=document.createElement(tag); el.textContent=text; if(cls)el.className=cls; return el;
};
const set=(id,text)=>{by(id).textContent=text};
const bytes=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
function words(s){
  const a=bytes(s), v=new DataView(a.buffer);
  const values=new Uint16Array(a.length/2);
  for(let i=0;i<values.length;i++)values[i]=v.getUint16(i*2,true);
  return values;
}
const wordBytes=D.pieces.map(h=>Uint8Array.from(h.match(/../g),v=>parseInt(v,16)));
const strict=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
function decode(data){
  try{return strict.decode(data)}
  catch{return Array.from(data,x=>x>=32&&x<=126?String.fromCharCode(x):'\\x'+x.toString(16).padStart(2,'0')).join('')}
}
const pieces=wordBytes.map(decode);
const printable=i=>pieces[i].replace(/^ /,'␠').replace(/\n/g,'↵').replace(/\r/g,'␍').replace(/\t/g,'⇥');
function fill(el,row,decorate){
  // Decode runs of equally marked pieces together so split UTF-8 characters can join.
  el.dataset.ids=row.join(',');
  const body=document.createDocumentFragment();
  for(let i=0;i<row.length;){
    const style=decorate(i), values=[], tokens=[];
    let j=i;
    do{
      values.push(...wordBytes[row[j]]); tokens.push(row[j]); j++;
    }while(j<row.length&&style===decorate(j));
    const line=decode(new Uint8Array(values));
    let item;
    if(style){
      const leading=line.trim()?line.match(/^\s*/)[0]:'';
      if(leading)body.append(document.createTextNode(leading));
      item=node(style.includes('gold')?'mark':'span',line.slice(leading.length),style+(!line.trim()?' blank':''));
      item.title=(j===i+1?'Position '+(i+1)+' · ID ':'Positions '+(i+1)+'–'+j+' · IDs ')+tokens.join(', ');
    }else item=document.createTextNode(line);
    body.append(item);i=j;
  }
  el.replaceChildren(body);
}
const original={stories:words(D.stories),pairs:words(D.events)};
for(const model of Object.values(D.readers)){
  for(const type of ['stories','pairs']){
    const edits=model[type],lengths=words(edits.counts);
    edits.log=bytes(edits.edits);
    edits.start=new Uint32Array(lengths.length+1);
    for(let i=0;i<lengths.length;i++)edits.start[i+1]=edits.start[i]+3*lengths[i];
    if(edits.start[lengths.length]!==edits.log.length)throw new Error('Malformed copy history');
  }
  model.storyMask=words(model.storyMask);
  model.pairMask=words(model.pairMask);
}
function history(reader,type,i){
  const edits=D.readers[reader][type], trace=[original[type].slice(64*i,64*i+64)];
  let p=edits.start[i];
  const end=edits.start[i+1],log=edits.log;
  for(const t of times){
    const row=trace[t-1].slice();
    while(p<end&&1+(log[p+2]>>4)===t){
      const value=log[p]|(log[p+1]<<8)|(log[p+2]<<16);
      row[(value>>14)&63]=value&16383;
      p+=3;
    }
    trace.push(row);
  }
  if(p!==end)throw new Error('Edit out of order');
  return trace;
}
function analyze(trace){
  const first=new Uint8Array(64),seen=new Map();
  let repeat=null;
  const cells=trace.map((r,t)=>{
    const key=r.join(',');
    if(seen.has(key)&&!repeat)repeat={i:seen.get(key),j:t,period:t-seen.get(key)};
    if(!seen.has(key))seen.set(key,t);
    return r.map((w,j)=>{
      if(w===trace[0][j])return first[j]===0?0:3;
      if(!first[j])first[j]=t;
      return first[j]===1?1:2;
    });
  });
  return {trace,first,repeat,cells};
}
const classes=['','bad','late','restored'];
const palette=['#dce6e7','#efb447','#c45639','#39ab97'];
const own=(obj,key)=>Object.prototype.hasOwnProperty.call(obj,key);
function option(value,name){return new Option(name,String(value))}
function setup(id,kind,list,options,mask){
  const c={id,kind,list,options,mask,reader:'Mean',copy:16,row:0,filter:'all',alt:'original',focus:-1,
    here:part=>by(id+'-'+part),cache:{},timer:null};
  c.defaultRow=()=>{
    const m=D.readers[c.reader][c.mask];
    const preference=id==='s'?['late','locked','cycle','all']:['lost','first','reversal','all'];
    c.filter=preference.find(k=>m.some(v=>v&(1<<Object.keys(c.options).indexOf(k))));
    c.row=-1;c.focus=-1;
  };
  c.show=()=>{
    c.here('count').value=c.copy;
    c.here('copy').value=c.copy;
    c.here('time').querySelectorAll('[data-copy]').forEach(el=>{
      el.setAttribute('aria-pressed',String(+el.dataset.copy===c.copy));
    });
    const search=new URLSearchParams({reader:c.reader,copy:String(c.copy),filter:c.filter});
    if(id==='s'){
      story(c);
      search.set('row',c.list[c.row]+1);
      search.set('compare',c.alt);search.set('position',c.focus+1);
    }else{
      handoff(c);search.set('pair',c.list[c.row]+1);
    }
    c.here('link').href=(id==='s'?'#story?':'#handoff?')+search;
  };
  c.selectRow=(row,reset=true)=>{
    c.row=row;
    c.here('row').value=String(row);
    c.cache={};
    if(reset)c.focus=-1;
    c.show();
  };
  c.listRows=(keep=false)=>{
    const m=D.readers[c.reader][c.mask], keys=Object.keys(c.options);
    for(const band of c.here('reader').closest('.chapter').querySelectorAll('[data-reader]')){
      band.hidden=band.dataset.reader!==c.reader;
    }
    const choices=Object.entries(c.options).map(([key,label],bit)=>{
      const total=count(m.map(v=>v>>bit&1));
      const opt=option(key,label+' · '+fmt(total));opt.disabled=!total;return opt;
    });
    c.here('filter').replaceChildren(...choices);
    if(!own(c.options,c.filter))c.filter='all';
    const matches=()=>!!(m[c.row]&(1<<keys.indexOf(c.filter)));
    if(keep&&(!matches()||c.row<0))c.filter='all';
    if(choices[keys.indexOf(c.filter)].disabled)c.filter='all';
    c.here('filter').value=c.filter;
    const bit=keys.indexOf(c.filter);
    c.available=range(c.list.length).filter(i=>m[i]&(1<<bit));
    if(!c.available.length)throw new Error('No rows available');
    const opts=document.createDocumentFragment();
    c.available.forEach(i=>opts.append(option(i,fmt(c.list[i]+1))));
    c.here('row').replaceChildren(opts);
    c.here('reader').value=c.reader;
    c.here('prev').disabled=c.here('next').disabled=c.available.length===1;
    if(id==='s'){
      [...by('s-compare').options].forEach(o=>o.disabled=o.value===c.reader);
      if(c.alt===c.reader)c.alt='original';
      by('s-compare').value=c.alt;
    }
    const preserve=matches();
    c.selectRow(preserve?c.row:c.available[0],!preserve);
  };
  c.stop=()=>{
    if(c.timer!==null)clearInterval(c.timer);
    c.timer=null;
    const button=c.here('play');
    button.textContent='▶ Play';button.setAttribute('aria-pressed','false');
    button.setAttribute('aria-label','Play the copies in order');
  };
  c.jump=t=>{c.stop();c.copy=t;c.show()};
  c.here('play').onclick=()=>{
    if(c.timer!==null){c.stop();return}
    c.here('play').setAttribute('aria-pressed','true');
    c.here('play').setAttribute('aria-label','Pause playback');
    c.here('play').textContent='Ⅱ Pause';
    if(c.copy===16)c.copy=1;
    c.show();
    c.timer=setInterval(()=>{c.copy++;c.show();if(c.copy===16)c.stop()},900);
  };
  c.here('copy').oninput=e=>c.jump(+e.target.value);
  c.here('time').querySelectorAll('[data-copy]').forEach(el=>el.onclick=()=>c.jump(+el.dataset.copy));
  c.here('reader').onchange=e=>{c.stop();c.reader=e.target.value;c.listRows(true)};
  c.here('filter').onchange=e=>{c.stop();c.filter=e.target.value;c.row=-1;c.listRows()};
  c.here('row').onchange=e=>{c.stop();c.selectRow(+e.target.value)};
  for(const [key,diff] of [['next',1],['prev',-1]]){
    c.here(key).onclick=()=>{
      c.stop();
      const a=c.available;
      c.selectRow(a[(a.indexOf(c.row)+diff+a.length)%a.length]);
    };
  }
  c.restore=query=>{
    const r=query.get('reader'),t=+query.get('copy'),position=+query.get('position');
    c.reader=own(D.readers,r)?r:'Mean';
    c.copy=Number.isInteger(t)&&t>0&&t<=16?t:16;
    c.focus=Number.isInteger(position)&&position>0&&position<=64?position-1:-1;
    const alt=query.get('compare');
    c.alt=own(D.readers,alt)||['original','previous','first'].includes(alt)?alt:'original';
    c.filter=query.get('filter')||'all';
    c.row=c.list.indexOf(+query.get(id==='s'?'row':'pair')-1);
    if(c.row<0&&!query.has('filter'))c.defaultRow();
    c.listRows(c.row>=0);
  };
  return c;
}
function mapColors(c,info){
  const canvas=by('s-map'),ctx=canvas.getContext('2d');
  ctx.clearRect(0,0,1280,320);
  for(const t of times){
    for(let j=0;j<64;j++){
      ctx.fillStyle=palette[info.cells[t][j]];
      ctx.fillRect(j*20,(t-1)*20,j%8===7?16:19,18);
    }
  }
}
function wordInfo(c,info){
  const i=c.focus,t=c.copy;
  const a=info.trace[0][i],b=info.trace[t][i];
  const freq=D.freq[a];
  const cls=D.words.names.includes(a)?'Name marker · ':'';
  const band=freq<1000?'Rare':freq>=10000?'Common':'Mid-frequency';
  const badge=i=>node('code',printable(i)+' · '+i);
  const token=by('s-token');
  token.replaceChildren(badge(a));
  if(a!==b)token.append(' → ',badge(b));
  else token.append(info.first[i]&&info.first[i]<t?' · Restored':' · Intact');
  const missing=a!==b?(info.trace[t].includes(a)?' The original ID occurs elsewhere.':' The original ID has vanished from this row.'):'';
  const first=info.first[i]?'First change on copy '+info.first[i]+'.':'Unchanged across all copies.';
  set('s-detail',cls+band+' · '+fmt(freq)+' training occurrences. '+first+missing);
  by('s-word').value=i;
  by('s-column').style.left=(i*100/64)+'%';
  by('s-line').style.top=((t-1)*100/16)+'%';
  const changed=range(64).filter(j=>info.first[j]&&info.first[j]<=t);
  by('changes').hidden=!changed.length;
  set('change-title','Positions changed through copy '+t+' · '+changed.length);
  const entries=by('change-list');
  if(entries.dataset.key!==[c.row,c.reader,t].join('-')){
    entries.replaceChildren();
    for(const j of changed){
      const btn=node('button','','changes');
      btn.type='button';btn.dataset.pos=j;
      btn.append(node('b','#'+(j+1)),node('code',printable(info.trace[0][j])),
        '→',node('code',printable(info.trace[t][j])),node('span',info.trace[t][j]===info.trace[0][j]?'Back':''));
      btn.onclick=()=>{c.stop();c.focus=j;c.show()};
      entries.append(btn);
    }
    entries.dataset.key=[c.row,c.reader,t].join('-');
  }
  for(const item of entries.children)item.setAttribute('aria-pressed',String(+item.dataset.pos===i));
}
function repeats(info){
  const r=info.repeat;
  if(!r)return ['No repeat yet. All 17 texts differ. Longer cycles remain possible.','pending'];
  if(r.period>1){
    const first=r.i?'copy '+r.i:'the original';
    return ['Cycle of '+r.period+' texts. Copy '+r.j+' returns to '+first+'.','pending'];
  }
  if(r.i===0)return ['Exact from the start. Every copy reproduces the original.',''];
  const n=count(info.trace[r.i].map((x,i)=>x!==info.trace[0][i]));
  return ['Settled with errors. Copies '+r.i+' and '+r.j+' match. '+n+
    (n===1?' position stays wrong.':' positions stay wrong.'),'error'];
}
function compareRows(c){
  const t=c.copy,j=c.focus;
  const title=label(t),position='Position '+(j+1);
  set('compare-step',title);
  set('compare-focus',position);
  const source=c.cache[c.reader].trace[0][j];
  set('compare-title','Story '+fmt(D.rows[c.row]+1)+' · Original at position '+(j+1)+' · '+printable(source)+' · ID '+source);
  const body=by('cross-rows');
  for(const [k,reader] of Object.entries(D.readers)){
    if(!c.cache[k])c.cache[k]=analyze(history(k,'stories',c.row));
    const {trace,repeat}=c.cache[k];
    const score=n=>count(trace[n].map((v,i)=>v===trace[0][i]));
    const end=!repeat?'No repeat':repeat.period>1?'Cycle of '+repeat.period:
      repeat.i===0?'Exact throughout':'Fixed from '+repeat.i;
    const element=by('cross-'+k)||node('tr');
    if(!element.id){
      element.id='cross-'+k;
      const cell=node('th'),button=node('button',k);
      cell.scope='row';button.type='button';
      button.onclick=()=>{
        c.stop();c.alt=k;by('s-compare').value=k;c.show();
        by('s-time').scrollIntoView({block:'start'});
      };
      cell.append(button);
      element.append(cell,...range(5).map(()=>node('td')));
      body.append(element);
    }
    const button=element.querySelector('button');
    button.disabled=k===c.reader;
    button.setAttribute('aria-pressed',String(k===c.alt));
    button.setAttribute('aria-label',k===c.reader?k+' is the current reader':'Compare with '+k);
    const data=[['Bytes',fmt(reader.width)],['Copy 1',score(1)],[title,score(t)],['Outcome by 16',end],
                [position,printable(trace[t][j])+' · '+trace[t][j]]];
    data.forEach(([caption,val],n)=>{
      const cell=element.children[n+1];
      cell.dataset.label=caption;cell.textContent=val;
    });
  }
}
function story(c){
  const t=c.copy,k=c.reader;
  if(!c.cache[k]){
    c.cache[k]=analyze(history(k,'stories',c.row));
    mapColors(c,c.cache[k]);
  }
  const info=c.cache[k];
  if(c.focus<0){
    const late=info.first.findIndex(v=>v>1);
    c.focus=late!==-1?late:Math.max(0,info.first.findIndex(v=>v>0));
  }
  const before=c.alt==='original'?0:c.alt==='previous'?t-1:c.alt==='first'?1:t;
  const other=own(D.readers,c.alt)?c.alt:k;
  if(!c.cache[other])c.cache[other]=analyze(history(other,'stories',c.row));
  function print(dest,header,reader,step){
    const sample=c.cache[reader],row=sample.trace[step];
    const good=count(row.map((v,j)=>v===sample.trace[0][j]));
    by(header).replaceChildren(node('b',step?reader+' · '+label(step):'Original'),
      node('span',step?good+' / 64 correct':'Story '+fmt(D.rows[c.row]+1)+' · 64 tokens'));
    fill(by(dest),row,i=>{
      const tone=step?classes[sample.cells[step][i]]:info.trace[t][i]===row[i]?'':'gold';
      return (tone+(i===c.focus?' focus':'')).trim();
    });
  }
  print('s-start','s-left',other,before);
  print('s-end','s-right',k,t);
  const [status,kind]=repeats(info);
  by('s-status').className='notice '+kind;
  set('s-status','Story '+fmt(D.rows[c.row]+1)+' · '+k+' · '+status);
  let lost=0,fixed=0,switches=0;
  const x=info.trace;
  for(let j=0;j<64;j++){
    if(x[t][j]===x[t-1][j])continue;
    if(x[t-1][j]===x[0][j])lost++;
    else if(x[t][j]===x[0][j])fixed++;
    else switches++;
  }
  const late=count(info.first.map(v=>v>1&&v<=t));
  set('s-step',label(t-1)+' → copy '+t+' · '+lost+' new errors · '+fixed+' repairs · '+
      switches+' changes between wrong IDs. Lost at least once after a correct first copy · '+late+' of 64 positions.');
  wordInfo(c,info);
  if(by('cross').open)compareRows(c);
}
function eventAt(row,slot){
  const seq=row.slice(slot*16,slot*16+16);
  const [send,to,receive,from]=D.words.syntax;
  const a=seq[4],b=seq[10],w=seq[8];
  const forward=seq[5]===send&&seq[9]===to;
  const reverse=seq[5]===receive&&seq[9]===from;
  const pair=(forward||reverse)&&a!==b&&D.words.people.includes(a)&&D.words.people.includes(b);
  const valid=pair&&D.words.objects.includes(w);
  return {seq,pair,valid,g:reverse?b:a,r:reverse?a:b,w};
}
function eventState(value,target){
  const roles=value.pair&&value.g===target.g&&value.r===target.r;
  const object=value.w===target.w;
  if(!value.valid)return ['invalid',roles?'Unrecognized object · roles intact':'Unrecognized event'];
  if(object&&roles)return ['good','Event intact'];
  if(object&&value.g===target.r&&value.r===target.g)return ['late','Roles reversed'];
  return ['bad',roles?'Object changed · roles intact':object?'Names changed':'Event changed'];
}
function relation(el,value,tag){
  const text=value.pair?pieces[value.g].trim()+' → '+pieces[value.r].trim()+
              ' · '+(value.valid?pieces[value.w].trim():'?'):'';
  el.className='roles'+(tag[0]==='good'?'':' wrong');
  el.replaceChildren();
  if(text)el.append(node('span',text));
  if(tag[1])el.append(node('b',tag[1]));
}
function handoff(c){
  const t=c.copy,readers=c.reader,children=[];
  let n=0,held=0;
  for(const i of [0,1]){
    const row=2*c.row+i;
    const slot=D.slots[row];
    if(!c.cache[i]){
      const trace=history(readers,'pairs',row);
      const reads=trace.map(x=>eventAt(x,slot));
      const outcomes=reads.map(x=>eventState(x,reads[0]));
      c.cache[i]={trace,reads,outcomes};
    }
    const {trace,reads,outcomes}=c.cache[i];
    children.push(trace);
    const base=reads[0],current=reads[t];
    const ref=i?'B':'A';
    set('h-title'+i,'Original '+ref+' · F285 passage '+(D.sourceRows[row]+1));
    fill(by('h-original'+i),base.seq,j=>j===4||j===10?'gold':'');
    relation(by('h-roles'+i),base,['good','']);
    set('h-copy'+i,readers+' · '+label(t)+' · '+ref);
    fill(by('h-actual'+i),current.seq,j=>current.seq[j]===base.seq[j]?'':'miss');
    relation(by('h-out'+i),current,outcomes[t]);
    fill(by('h-full'+i),trace[0],j=>Math.floor(j/16)===slot?'gold':'');
    set('h-full-label'+i,readers+' · '+label(t));
    fill(by('h-full-copy'+i),trace[t],j=>trace[0][j]===trace[t][j]?'':'miss');
    n+=Number(outcomes[t][0]==='good');
    held+=Number(outcomes.slice(1,t+1).every(v=>v[0]==='good'));
    const track=by('h-track'+i);
    for(const step of times){
      let btn=track.children[step-1];
      if(!btn){
        btn=node('button');btn.type='button';btn.append(node('i'));btn.onclick=()=>c.jump(step);
        track.append(btn);
      }
      const [tone,name]=outcomes[step];
      btn.firstChild.className=tone;
      btn.title=ref+' · '+label(step)+' · '+name;
      btn.setAttribute('aria-label',btn.title);
      btn.setAttribute('aria-pressed',String(step===t));
    }
  }
  const merged=times.find(j=>same(children[0][j],children[1][j]));
  by('h-status').className='notice'+(n===2?'':' error');
  set('h-status','Pair '+fmt(D.pairs[c.row]+1)+' · '+n+' of 2 events intact on copy '+t+
      '. '+held+' of 2 intact at every step through this copy.');
  set('h-info','Sentence '+(D.slots[c.row*2]+1)+' of 4. '+(merged?
      'The entire 64-token passages become identical on copy '+merged+'.':
      'The two full passages stay distinct across all copies.'));
}
const storyState=setup('s','stories',D.rows,D.storyLabels,'storyMask');
const eventStateView=setup('h','pairs',D.pairs,D.pairLabels,'pairMask');
const explore=[storyState,eventStateView];
by('trend-reader').onchange=ev=>{
  for(const series of document.querySelectorAll('[data-series]')){
    series.hidden=series.dataset.series!==ev.target.value;
  }
};
by('cross').ontoggle=()=>{if(by('cross').open)compareRows(storyState)};
by('s-word').replaceChildren(...range(64).map(i=>option(i,i+1)));
by('s-word').onchange=e=>{storyState.stop();storyState.focus=+e.target.value;storyState.show()};
by('s-compare').onchange=e=>{storyState.stop();storyState.alt=e.target.value;storyState.show()};
for(const [name,d] of [['prev',-1],['next',1]]){
  by('word-'+name).onclick=()=>{
    storyState.stop();storyState.focus=(storyState.focus+d+64)%64;storyState.show();
  };
}
by('s-map').onclick=e=>{
  const rect=e.target.getBoundingClientRect();
  const coord=(value,n)=>Math.min(n-1,Math.max(0,Math.floor(value*n)));
  storyState.focus=coord((e.clientX-rect.left)/rect.width,64);
  storyState.jump(1+coord((e.clientY-rect.top)/rect.height,16));
};
for(const ctl of explore){ctl.defaultRow();ctl.listRows()}
document.addEventListener('visibilitychange',()=>{if(document.hidden)explore.forEach(x=>x.stop())});
let liveTab='stories';
function route(){
  explore.forEach(c=>c.stop());
  const [fragment,search]=location.hash.slice(1).split('?');
  const target=by(fragment);
  if(!fragment)liveTab='stories';
  else if(target&&target.closest('.chapter'))liveTab=target.closest('.chapter').id;
  if(search&&['story','handoff','stories','handoffs'].includes(fragment)){
    const control=liveTab==='stories'?storyState:eventStateView;
    control.restore(new URLSearchParams(search));
  }
  for(const tab of document.querySelectorAll('.chapter'))tab.hidden=tab.id!==liveTab;
  for(const nav of document.querySelectorAll('nav a')){
    if(nav.hash==='#'+liveTab)nav.setAttribute('aria-current','page');
    else nav.removeAttribute('aria-current');
  }
  const dest=target||by('top');
  if(dest.tagName==='DETAILS')dest.open=true;
  if(fragment&&dest.offsetParent!==null)dest.scrollIntoView({block:'start'});
}
window.addEventListener('hashchange',route);
document.addEventListener('click',ev=>{
  const a=ev.target.closest('a[href^="#"]');
  if(a&&a.hash===location.hash){ev.preventDefault();route()}
});
route();
document.body.dataset.ready='yes';
})();
"""


def html(page,base):
    tabs = [('stories','Stories',story_page(page)),('handoffs','Handoffs',handoff_page(page)),
            ('readers','Readers',readers_page(page)),('evidence','Evidence',evidence_page(page,base))]
    nav = ''.join(f'<a href="#{key}">{title}</a>' for key,title,_ in tabs)
    body = ''.join(f'<section id="{key}" class="chapter">{text}</section>' for key,_,text in tabs)
    output = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · What survives 16 copies?</title><style>{STYLE}</style>
<noscript><style>.live{{display:none!important}}</style></noscript></head>
<body><a class="skip" href="#main">Skip to results</a>
<header class="top" id="top"><div class="frame">
  <div class="brand"><i></i><i></i>TinyStories</div><a href="index.html">← Study guide</a>
</div></header>
<nav aria-label="Explore"><div class="frame">{nav}</div></nav>
<main class="frame" id="main">
<noscript><p>The full score tables are below. Enable JavaScript for the interactive examples.</p></noscript>
{body}</main>
<footer class="frame"><a href="index.html">← Back to the study guide</a><a href="#top">Top ↑</a></footer>
<script type="application/json" id="payload">{page["payload"]}</script><script>{SCRIPT}</script>
</body></html>
"""
    require(len(output.encode('utf8'))<BODY_BYTES,'Offline page exceeds the 6 MB cap')
    return output


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group()
    src.add_argument('--batch',type=Path,help='Parent of numbered work folders')
    src.add_argument('--data',type=Path,default=Path.home()/'data/research',
                     help='Published data root or llm-fundamentals folder')
    cli.add_argument('--pin',required=True,metavar='SHA256',help='Reviewed F305 verified.json digest')
    cli.add_argument('-o','--out',type=Path,help='HTML file next to index.html, default stdout')
    args = cli.parse_args(argv)
    try:
        out = args.out.expanduser() if args.out else None
        if out:
            require(out.suffix.lower() in ('.html','.htm') and out.name.lower() not in ('index.html','index.htm'),
                    'Choose an HTML filename beside index.html such as rewrite.html')
        page = collect(args.data,args.pin,args.batch)
        text = html(page,out.parent if out else Path.cwd())
        if out:
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(text,encoding='utf8')
        else:
            sys.stdout.write(text)
    except (OSError,ValueError,TypeError,KeyError,AssertionError,BadZipFile) as exc:
        cli.error(str(exc))


if __name__=='__main__':
    main()
