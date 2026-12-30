"""Build an offline guide to F285 handoffs and F290 animal neighbors.

    python -B subword_meaning_guide.py --batch /tmp/subtree-1230 -o meaning.html
    python -B subword_meaning_guide.py --data ~/data/research -o path/to/meaning.html

Only Python, NumPy and verified open-report artifacts are needed. No model loading.
Place the output beside index.html. The example links work entirely offline.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
from html import escape
import json
from pathlib import Path
import os
import re

import numpy as np


ROOT = Path.home()/'data/research'
RUNS = {257:'corpus',285:'handoff',290:'neighbors'}
TITLES = {257:'10,000-piece tokenizer',285:'Direction and object of a handoff',
          290:'Animal families in different stories'}
PINS = {
    257:'3b37f8b44f39fb6dbdca7bf8cd12cef60cc5f3bc0d63ba89aa79bff6596d971b',
    285:'78414809e32d9f26e3f84344b952677a58e5aa074bb0cb348d950c03cad013a2',
    290:'b97d635f732ce2caf03262485d2f4a57807f4f6dd9c00ad5c7ae7ccc515e93c0',
}
EPS = 1e-9
PRIMARY = 'F284Synopsis'
VIEWS = {'main':'qp','repeat':'rp','event':'qe','repeat_event':'re'}
TASKS = {'roles':(0,2),'object':(0,1),'both':(0,1,2,3)}
ACTORS = tuple(s.split() for s in ('Tim Tom','Ben Sam','Max Bob','Joe Alex','Jack Dan','Rob Jim','Fred Leo','Adam Ted'))
NOUNS = tuple(s.split() for s in (
    'rabbit bunny rock stone','bicycle bike picture photo','hat cap cup mug','bag sack dish plate',
    'dog puppy cat kitten','flower rose bird parrot','toy doll fruit banana','coin penny insect beetle',
    'instrument flute tool hammer','animal mouse snack cookie','gem diamond plant cactus','vegetable carrot container box'))
ANIMALS = ('cat','dog','rabbit','horse','kitten','puppy','bunny','pony')
EDITS = ('intact','neutral','scramble','same','fixed','name_match','name_rotate','name_constant')
EVENT_NAMES = {
    PRIMARY:'Synopsis','F284Next':'Next','F284Shift':'Shift','RootSynopsis':'Synopsis root',
    'F283Synopsis':'Frozen + Synopsis','F263':'Frozen root','F258':'Language model',
    'Trigram':'Character trigrams','Word':'Word counts','First':'First name only',
    'Verb':'Verb rule','Oracle':'Verb + dictionary','Flipped':'Inverted rule',
}
EXTRA_EVENTS = {'ID':'Token counts','RootNext':'Next root','RootShift':'Shift root',
                'F283Next':'Frozen + Next','F283Shift':'Frozen + Shift'}
ANIMAL_NAMES = {
    'Synopsis':'Synopsis','Next':'Next','Shift':'Shift','SynopsisRoot':'Synopsis root',
    'Mean':'Frozen root','FixedSynopsis':'Frozen + Synopsis','FixedNext':'Frozen + Next',
    'Trigram':'Character trigrams','Words':'Words','Aligned':'Aligned token IDs',
    'SynopsisWord':'Synopsis · word only','MeanWord':'Frozen · word only',
    'SynopsisInput':'Synopsis · input mean','Uncentered':'Uncentered Synopsis',
    **{f'{key}{width}':f'{key} · {width} B' for key in ('Synopsis','Next') for width in (3,12,48)},
}
CONTROL_LABELS = dict(intact='Original text',neutral='Replace animal with pet',scramble='Shuffle the other words',
                      same='Use the same animal word',fixed='Fixed context, vary animal',
                      name_match='Matching names',name_rotate='Rotated names',name_constant='Same name everywhere')


def require(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    h = sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1<<20),b''):
            h.update(chunk)
    return h.hexdigest()


def pack(x,dtype):
    return b64encode(np.ascontiguousarray(x,dtype=dtype).tobytes()).decode('ascii')


def close(x,y,name):
    require(np.allclose(x,y,atol=1e-11,rtol=0),f'{name} does not agree with the verified data')


def folder(root,batch,n,runs):
    if n in runs:
        return Path(runs[n]).expanduser()
    if batch is not None:
        return Path(batch).expanduser()/str(n)/('001_'+RUNS[n])
    path = Path(root).expanduser()
    if path.name!='llm-fundamentals' and not any(path.glob('exp_00*')):
        path /= 'llm-fundamentals'
    return path/f'exp_{n:05}'/('001_'+RUNS[n])


def reports(root,batch,runs,pins,required):
    page = dict(studies={},records={},notices=[])
    trusted = {**PINS,**pins}
    for n in RUNS:
        path = folder(root,batch,n,runs)
        rec = page['records'][n] = dict(path=path)
        final,scores,setup = [path/(k+'.json') for k in ('verified','scores','setup')]
        if not all(f.is_file() for f in (final,scores,setup)):
            rec['pending'] = 'Awaiting verification' if scores.exists() or setup.exists() else 'Unavailable'
            continue
        sha = digest(final)
        require(n not in trusted or trusted[n]==sha,f'F{n} verified digest differs from pin')
        require(sha==digest(scores),f'F{n} scores differ from verified record')
        record = json.loads(final.read_bytes())
        require(digest(setup)==record['setup'],f'F{n} setup mismatch')
        rec.update(sha=sha,setup=json.loads(setup.read_bytes()),pinned=n in trusted)
        page['studies'][n] = record
    missing = set(required)-page['studies'].keys()
    require(not missing,f'Missing verified runs {sorted(missing)}')
    for n in (285,290):
        if n in page['studies']:
            cfg = page['records'][n]['setup']
            require(cfg['f257']==trusted.get(257,cfg['f257']),f'F{n} tokenizer changed')
            if n==290 and 285 in page['studies']:
                previous = page['records'][285]['setup']
                for k in ('f257','f263','f283','f284'):
                    require(cfg[k]==previous[k],f'F285 and F290 use different {k} records')
    return page


def bound(page,n,name,sha):
    path = page['records'][n]['path']/name
    if not path.is_file():
        page['notices'].append(f'F{n} · {name} unavailable. Some examples are hidden.')
        return None
    require(digest(path)==sha,f'F{n} {name} digest mismatch')
    return path


def archive(page,n,key):
    return bound(page,n,key+'.npz',page['studies'][n]['raw'][key])


def vocabulary(page):
    if 257 not in page['studies']:
        return None
    pieces = 'pieces.json'
    path = bound(page,257,pieces,page['records'][257]['setup']['artifacts'][pieces])
    if path is None:
        return None
    bank = [bytes.fromhex(v) for v in json.loads(path.read_bytes())]
    require(len(bank)==10_000 and all(bank),'Invalid byte vocabulary')
    return bank


def check_ids(ids,shape):
    require(ids.shape==shape and ids.dtype.kind in 'iu' and ids.min()>=0 and ids.max()<10_000,
            f'Unexpected subword IDs, expected shape {shape}')


def canonical(panel,side):
    """Visit the four events in semantic order without changing physical tie credit.

    Bit zero selects the second noun. Bit one exchanges giver and recipient.
    """
    order = panel['oq' if side in 'qr' else 'op']
    return np.take_along_axis(panel[side+'i'],np.argsort(order,axis=1),axis=1)


def event_slice(panel,side,ids):
    if side!='p':
        return ids
    return ids.reshape(-1,4,16)[np.arange(len(ids)),panel['positions']]


def parse(ids,side,bank):
    """Argument parser used only for display validation. It never changes rankings."""
    begin = 1 if side in 'qr' else 4
    actor,verb,_,_,noun,prep,other = [bank[x] for x in ids[begin:begin+7]]
    if (verb,prep)==((b' got' if begin==1 else b' received'),b' from'):
        actor,other = other,actor
    elif (verb,prep)!=((b' gave' if begin==1 else b' handed'),b' to'):
        return None
    if not all(x.startswith(b' ') for x in (actor,other,noun)):
        return None
    a,b,w = (x[1:].decode('ascii',errors='replace') for x in (actor,other,noun))
    if a==b or not any(a in row for row in ACTORS) or not any(b in row for row in ACTORS):
        return None
    if not any(w in row for row in NOUNS):
        return None
    return a,b,w


def verify_events(panel,bank):
    """Check the rendered event against the actual roles, noun, grammar and 16-token boundary."""
    cells = np.array(list(np.ndindex(12,8,2,2,4)))
    require(np.array_equal(panel['cells'],cells),'F285 grid order changed')
    for name in ('oq','op'):
        order = panel[name]
        require(order.shape==(len(cells),4) and (np.sort(order,axis=1)==np.arange(4)).all(),
                'F285 candidate permutation changed')
    require(panel['positions'].shape==(3072,) and set(panel['positions'])==set(range(4)),
            'F285 event locations changed')
    require((panel['positions'][panel['pi']]==cells[:,4:5]).all(),'Event lies outside assigned position')
    fields = {}
    for side,length in [('q',768),('r',768),('p',3072),('e',1536)]:
        ids = panel[side]
        check_ids(ids,(length,64 if side=='p' else 16))
        ix = canonical(panel,side)
        require(ix.shape==(len(cells),4) and set(ix.ravel())==set(range(length)),'F285 missing text address')
        prompt = side in 'qr'
        events = event_slice(panel,side,ids)
        fields[side] = [parse(row,side,bank) for row in events]
        for i,(row,actors,left,right,pos) in enumerate(cells):
            for m,idx in enumerate(ix[i]):
                person = m//2
                noun = NOUNS[row][2*(m%2)+(side!='q')]
                giver,receiver = ACTORS[actors][person],ACTORS[actors][1-person]
                require(fields[side][idx]==(giver,receiver,noun),'F285 role or concept error')
                first = ACTORS[actors][person^(left if prompt else right)]
                require(bank[events[idx,1 if prompt else 4]]==(' '+first).encode(),'F285 grammar error')
        pairs = np.sort(ids[ix],axis=2)
        require(np.array_equal(pairs[:,:2],pairs[:,2:]),'Role reversal changes the token bag')
    require(np.array_equal(event_slice(panel,'p',panel['p'])[panel['pi']],panel['e'][panel['ei']]),
            'F285 short event differs from the corresponding passage')
    return fields


def event_reads(page,panel,bank,fields):
    payload,correct = {},{}
    filters = page['studies'][285]['detail']
    for reader in ('F263','Synopsis','Next','Shift'):
        path = archive(page,285,'read-'+reader)
        if path is None:
            continue
        out,available = {},{}
        with np.load(path,allow_pickle=False) as data:
            for side in 'qrpe':
                ids = data[side]
                check_ids(ids,panel[side].shape)
                part = event_slice(panel,side,ids)
                parsed = [parse(row,side,bank) for row in part]
                good = np.array([x==y for x,y in zip(parsed,fields[side],strict=True)])
                row = filters[reader][side]
                close([good.mean(),np.mean([x is None for x in parsed]),np.mean(ids==panel[side]),
                       np.mean(part==event_slice(panel,side,panel[side]))],
                      [row['arguments'],row['invalid'],row['tokens'],row['event_tokens']],
                      'F285 recovered fields')
                out[side] = dict(ids=pack(part,'<u2'),good=pack(good,'u1'))
                available[side] = good[canonical(panel,side)]
        payload[reader],correct[reader] = out,available
    return payload,correct


def verify_event_scores(values,report,raw,name,sides,correct):
    """Check both lookup directions, every tie, and the selected detail before shipping examples."""
    require(values.shape==(1536,4,4) and np.isfinite(values).all(),'Invalid F285 similarities')
    combined = np.stack([values,values.transpose(0,2,1)],axis=1)
    for kind,deltas in TASKS.items():
        cols = np.arange(4)[:,None]^np.asarray(deltas)
        a = combined[:,:,np.arange(4)[:,None],cols]
        flags = a>=a.max(-1,keepdims=True)-EPS
        votes = flags/flags.sum(-1,keepdims=True)
        require(np.array_equal(votes*12,raw[name+'_'+kind]),f'F285 {name} {kind} votes mismatch')
        rec = report[kind]
        hit = votes[...,0]
        close([hit.mean(),hit[:,0].mean(),hit[:,1].mean(),(hit==1).all((1,2)).mean()],
              [rec['estimate'],rec['forward'],rec['backward'],rec['complete']],f'F285 {name} rates')
        close(votes.mean((0,1,2)),rec['fractions'],'F285 error categories')
        close(hit.reshape(12,8,2,2,4,2,4).mean((0,1,4,5,6)),rec['grammar'],'F285 grammar')
        require((flags.sum(-1)>1).sum()==rec['ties'],'F285 tie count mismatch')
        for reader,stats in rec.get('joint',{}).items():
            if reader not in correct:
                continue
            okay = np.stack([correct[reader][s] for s in reversed(sides)],axis=1)
            close([np.mean(okay*hit),np.mean(okay)/len(deltas)],[stats['estimate'],stats['uniform']],
                  'F285 joint readout')


def shared_matrices(values):
    """Exact dictionary of duplicate 4×4 matrices in canonical order. Preserve all float64 ties."""
    x = np.ascontiguousarray(values,dtype='<f8').reshape(-1,16)
    bank,index = np.unique(x.view('V128').ravel(),return_inverse=True)
    require(len(bank)<65536 and np.array_equal(bank[index].view('<f8').reshape(x.shape),x),'Score packing error')
    if 2*len(index)+bank.nbytes < x.nbytes:
        return dict(matrix=pack(bank.view('<f8'),'<f8'),rows=pack(index,'<u2'))
    return dict(matrix=pack(x,'<f8'))


def event_data(page,bank):
    path = archive(page,285,'panel')
    if path is None:
        return {}
    with np.load(path,allow_pickle=False) as f:
        panel = dict(f)
    fields = verify_events(panel,bank)
    reads,correct = event_reads(page,panel,bank,fields)
    game = dict(actors=ACTORS,nouns=NOUNS,views={},reads=reads,
                ids={s:pack(panel[s],'<u2') for s in 'qrpe'},
                lookup={s:pack(canonical(panel,s),'<u2') for s in 'qrpe'},
                order={k:pack(panel['o'+k],'u1') for k in 'qp'})
    lookup = [np.argsort(panel['o'+s],axis=1) for s in ('q','p')]
    for tag,sides in VIEWS.items():
        path = archive(page,285,'scores-'+tag)
        if path is None:
            continue
        methods = {}
        with np.load(path,allow_pickle=False) as data:
            for name in EVENT_NAMES:
                scores = data[name+'_sim']
                values = scores[np.arange(len(scores))[:,None,None],lookup[0][:,:,None],lookup[1][:,None,:]]
                report = page['studies'][285]['views'][tag][name]
                verify_event_scores(values,report,data,name,sides,correct)
                stats = {k:[report[k][direction] for direction in ('estimate','forward','backward')]
                         for k in TASKS}
                methods[name] = dict(title=EVENT_NAMES[name],rates=stats,**shared_matrices(values))
        game['views'][tag] = dict(sides=sides,methods=methods)
    return game if game['views'] else {}



def animal_panel(panel,bank):
    """Locate the animal in the original and each intervention at its actual encoded position."""
    ids = panel['ids']
    check_ids(ids,(11,336,16))
    markers = panel['markers']
    pos = panel['pos']
    require(len(markers)==8 and all(bank[t]==(' '+name).encode() for t,name in zip(markers,ANIMALS,strict=True)),
            'F290 family labels changed')
    require(pos.shape==(336,) and pos.dtype.kind in 'iu' and min(pos)>=0 and max(pos)<16,'F290 positions changed')
    q = np.arange(336)
    require(np.array_equal(pos//8,(q//8+q//4%2)%2),'F290 orientation imbalance')
    require(np.array_equal(ids[0,q,pos],markers[q%8]),'F290 animal is not at its labeled position')
    require(all(b''.join(bank[t] for t in row).decode('utf8')==txt
                for row,txt in zip(ids[0],panel['text'],strict=True)),'F290 text bytes changed')
    baseline = ids[0]
    require(np.all(np.sort(ids[2],axis=-1)==np.sort(baseline,axis=-1))
            and np.array_equal(ids[2,q,pos],markers[q%8]),'F290 context shuffle changed the marker')
    for j in (1,3,4,5,6,7):
        values = baseline.copy()
        values[q,pos] = bank.index(b' pet') if j==1 else markers[q%8 ^ 4] if j==3 else markers[q//4%2*4+j-4]
        require(np.array_equal(values,ids[j]),'F290 marker substitution changed the context')
    positions = np.tile(pos,(11,1))
    for k in (8,9,10):
        match = ids[k]==markers[q%8,None]
        require((match.sum(1)==1).all(),'F290 name intervention lost an animal')
        positions[k] = match.argmax(1)
    require(np.array_equal(positions[8],positions[9]) and np.array_equal(positions[8],positions[10]),
            'F290 name intervention moved the target')
    pool = panel['pool']
    require(pool.shape==(42,2,4,42) and pool.dtype.kind=='b' and pool.sum(-1).min()>=3
            and pool.reshape(336,42)[q,q//8].all() and not pool[::2,:,:,1::2].any()
            and not pool[1::2,:,:,::2].any(),'Invalid F290 pool')
    return positions


def animal_wins(values,report,available=None):
    """Validate matched four-way choices including ties and the four fixed contexts."""
    n = 4 if values.ndim==5 else 1
    shape = (42,2,4,4,4) if n==4 else (42,2,4,4)
    require(values.shape==shape and np.isfinite(values).all(),'Malformed animal scores')
    rankings = values.reshape(336,n,4)
    best = rankings>=rankings.max(2,keepdims=True)-EPS
    votes = best/best.sum(2,keepdims=True)
    per = votes[np.arange(336),:,np.arange(336)%4]
    hits = per.reshape(42,2,4,n).mean(3)
    close(hits.mean((1,2)),report['episodes'],'F290 episode choices')
    close(hits.mean(),report['estimate'],'F290 matched score')
    close(hits.mean((0,1)),report['families'],'F290 family labels')
    close(hits.mean((0,2)),report['directions'],'F290 lookup direction')
    close([hits[::2].mean(),hits[1::2].mean()],report['orientations'],'F290 early and late halves')
    require((per==1).sum()==report['strict'] and (best.sum(2)>1).sum()==report['ties'],
            'F290 tie count mismatch')
    if available is not None:
        good = available.reshape(42,2,4)[:,::-1]
        close([np.mean(hits*good),good.mean()/4],[report['joint']['estimate'],report['uniform']],
              'F290 archived details')
    return hits


def animal_pool(sim,nearest,mask,score):
    """Retain the five physical nearest neighbors, the best family contrast and exact tie credit."""
    require(sim.shape==(336,336) and np.isfinite(sim).all() and nearest.shape==(336,5),'Malformed F290 pool')
    order = np.arange(336)
    allowed = mask.reshape(336,42)
    # Each source may use only balanced, complete galleries on the other side.
    row = (order[:,None]//4%2)!=(order[None,:]//4%2)
    row &= allowed[:,order//8]
    ranks = np.where(row,sim,-np.inf)
    chosen = np.argsort(-ranks,kind='stable',axis=1)[:,:5]
    require(np.array_equal(chosen,nearest),'F290 stored neighbors differ from score ordering')
    family = order[:,None]%4==order[None,:]%4
    wins = []
    cut = []
    for k in (1,5):
        scores = ranks[order,chosen[:,k-1]][:,None]
        earlier = ranks>scores+EPS
        equal = np.abs(ranks-scores)<=EPS
        share = (k-earlier.sum(1))/equal.sum(1)
        credit = ((earlier&family).sum(1)+share*(equal&family).sum(1))/k
        group = score['p'+str(k)]
        close(credit.reshape(42,8).mean(1),group['episodes'],'F290 nearest-neighbor episodes')
        close(credit.mean(),group['estimate'],'F290 nearest-neighbor precision')
        wins.append(credit)
        cut.append(share<1)
    pair = [np.where(keep,ranks,-np.inf).argmax(1) for keep in (family,~family)]
    extra = np.column_stack([chosen,*pair])
    require(row[order[:,None],extra].all(),'An ineligible F290 neighbor was displayed')
    return dict(idx=pack(extra,'<u2'),scores=pack(sim[order[:,None],extra],'<f8'),
                credit=pack(np.column_stack(wins),'<f8'),tie=pack(np.column_stack(cut),'u1'))


def animal_data(page,bank):
    panel = archive(page,290,'panel')
    if panel is None:
        return {}
    with np.load(panel,allow_pickle=False) as f:
        raw = dict(f)
    positions = animal_panel(raw,bank)
    doc = page['studies'][290]
    out = dict(ids=pack(raw['ids'],'<u2'),pos=pack(positions,'u1'),animals=ANIMALS,
               sizes=pack(raw['pool'].sum(-1)*4,'<u2'),methods={})
    detail = archive(page,290,'detail')
    known = None
    if detail:
        with np.load(detail,allow_pickle=False) as f:
            original = raw['ids'][0]
            decoded = f['decoded']
            check_ids(decoded,original.shape)
            require(f['wire'].shape==(336,1024) and f['wire'].dtype==np.uint8,'F290 detail packet size')
            where = np.arange(336),positions[0]
            hits = decoded==original
            known = hits.all(1)
            d = doc['detail']
            close([hits.mean(),known.mean(),hits[where].mean()],[d['token'],d['exact'],d['marker']],
                  'F290 detail accuracy')
            out['opened'] = pack(decoded,'<u2')
    groups = np.arange(336).reshape(42,2,4)
    for name,label in ANIMAL_NAMES.items():
        if name not in doc['views']:
            continue
        path = archive(page,290,name)
        if path is None:
            continue
        full = doc['views'][name]['full']
        scores = {}
        with np.load(path,allow_pickle=False) as data:
            sim = data['sim']
            expected = sim[groups[:,:,:,None],groups[:,::-1,None,:]]
            close(data['intact'],expected,'F290 original four-way inputs')
            for view in EDITS:
                if view not in full:
                    continue
                values = data[view]
                animal_wins(values,full[view],known if view=='intact' else None)
                scores[view] = dict(data=pack(values,'<f8'),rate=full[view]['estimate'],title=CONTROL_LABELS[view])
            pooled = animal_pool(sim,data['nearest'],raw['pool'],full['pool'])
        pooled['mean'] = full['pool']['p5']['estimate']
        out['methods'][name] = dict(label=label,scores=scores,pooled=pooled)
    return out if out['methods'] else {}


def collect(data=ROOT,batch=None,*,runs=None,pins=None,required=(),examples=True):
    page = reports(data,batch,runs or {},pins or {},required)
    scripts = {}
    bank = vocabulary(page) if examples else None
    if bank:
        if 285 in page['studies']:
            scripts['events'] = event_data(page,bank)
        if 290 in page['studies']:
            scripts['animals'] = animal_data(page,bank)
    elif examples:
        page['notices'].append('F257 tokenizer bytes are unavailable. Score tables remain available.')
    scripts['bank'] = [v.hex() for v in bank] if bank and any(scripts.values()) else []
    page['payload'] = scripts
    return page



# Score tables remain visible with scripting disabled.
def e(x):
    return escape(str(x),quote=True)


def pct(x):
    if x in (0.,1.):
        return '100%' if x else '0%'
    if x<.00005:
        return '&lt;0.01%'
    if x>.99995:
        return '&gt;99.99%'
    return f'{100*x:.2f}%'


def interval(row):
    return ' – '.join(pct(x) for x in row['ci95'])


def select(key,title,options,selected=None):
    html = []
    items = options.items() if isinstance(options,dict) else enumerate(options)
    for value,label in items:
        active = ' selected' if str(value)==str(selected) else ''
        html.append(f'<option value="{e(value)}"{active}>{e(label)}</option>')
    return f'<label>{e(title)}<select id="{key}">{"".join(html)}</select></label>'


def table(title,columns,rows):
    head = ''.join(f'<th scope="col">{e(label)}</th>' for label in columns)
    body = []
    for row in rows:
        require(len(row)==len(columns),f'Column count changed for {title}')
        cells = ''.join(f'<td data-field="{e(label)}">{value}</td>'
                        for label,value in zip(columns[1:],row[1:],strict=True))
        body.append(f'<tr><th scope="row">{row[0]}</th>{cells}</tr>')
    return (f'<div class="table" role="region" aria-label="{e(title)}" tabindex="0"><table>'
            f'<caption>{e(title)}</caption><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def measures(rows):
    cards = []
    for label,value,base,note in rows:
        cards.append(f'''<div><span>{e(label)}</span><strong>{pct(value)}</strong>
            <div class="track" aria-hidden="true"><i style="width:{100*value:.3f}%"></i>
            <b style="left:{100*base:.2f}%"></b></div><small>{e(note)}</small></div>''')
    return '<div class="measures">'+''.join(cards)+'</div>'


def disclosure(title,content):
    return f'<details><summary>{e(title)}</summary>{content}</details>'


def reference(n):
    return f'<a href="#f{n}">F{n}</a>'


def title(n,subject,question):
    return f'<p class="overline">{reference(n)} · {e(subject)}</p><h1>{e(question)}</h1>'


def event_controls(game):
    views = dict(main='Different nouns · 64',repeat='Repeated noun · 64',
                 event='Different nouns · 16',repeat_event='Repeated noun · 16')
    methods = next(iter(game['views'].values()))['methods']
    top = select('h-method','Search method',{name:value['title'] for name,value in methods.items()})
    top += select('h-test','Alternatives',dict(roles='Reverse roles',object='Change object',both='All four'))
    top += select('h-direction','Look up',['Query → passage','Passage → query'])
    top += select('h-view','Wording · passage length',{k:v for k,v in views.items() if k in game['views']})
    actors = [' / '.join(pair) for pair in ACTORS]
    nouns = {2*i+j:f'{s[j*2]} → {s[j*2+1]}' for i,s in enumerate(NOUNS) for j in range(2)}
    edit = select('h-noun','Query → passage noun',nouns,8)
    edit += select('h-actors','People',actors)
    edit += select('h-voice','First in query',['Giver','Receiver'])
    edit += select('h-mood','First in passage',['Giver','Receiver'],1)
    edit += select('h-position','Event location',[f'Sentence {j}' for j in range(1,5)],1)
    return f"""<section class="live experiment" id="example" aria-labelledby="example-title">
    <div class="titlebar"><h2 id="example-title">Try reversing the handoff</h2>
    <a id="h-link" class="bookmark" href="#example">Link to selection</a></div>
    <div class="controls">{top}</div>
    <div class="edit"><div class="controls">{edit}</div></div>
    <div class="source"><div class="source-head"><span id="h-source-head"></span>
    <button id="h-swap" type="button">⇄ Reverse the handoff</button></div>
    <div id="h-source"></div></div>
    <div id="h-status" class="status" aria-live="polite"></div>
    <div class="grid" id="h-choices"></div>
    <p id="h-summary" class="explain"></p>
    <p class="note">Gold marks the event. The green border marks its true destination.
    Candidates keep their original shuffled numbers. Each lookup compares only the scores shown.
    A tie splits credit equally. Changing the controls selects precomputed cases.</p>
    </section>"""


def events_page(page):
    text = title(285,'Controlled events','Who gave what to whom?')
    if 285 not in page['studies']:
        return text+'<p>The handoff examples need a verified report.</p>'
    r = page['studies'][285]
    main = r['views']['main']
    a = main[PRIMARY]
    text += '''<p class="lede">A short query describes a handoff. Synopsis usually matches the object.
    When the only difference is who gave it to whom, the score falls to chance.</p>'''
    text += measures([('Object alone',a['object']['estimate'],.5,'Two choices · chance 50%'),
                      ('Roles alone',a['roles']['estimate'],.5,'Two choices · chance 50%'),
                      ('Object and roles',a['both']['estimate'],.25,'Four choices · chance 25%')])
    text += '''<p class="note">F284 Synopsis over all 1,536 galleries with different nouns and 64-token passages.
    Vertical markers show chance. Knowing just the object and guessing the direction can yield
    50% on the four-way test.</p>'''
    if game:=page['payload'].get('events'):
        text += event_controls(game)
    else:
        text += '<p class="muted">Example files are unavailable. The summary covers the verified report.</p>'
    text += '<section class="analysis" id="handoff-scores"><h2>Which distinction survives?</h2>'
    results = []
    for k,label in [('object','Object'),('roles','Roles'),('both','Both')]:
        v = a[k]
        flag = r[{'roles':'role_pass','object':'object_pass','both':'both_pass'}[k]]
        results.append([label,pct(v['estimate']),interval(v),pct(v['forward']),pct(v['backward']),
                        'Passed' if flag else 'Missed'])
    text += table('Synopsis · 16-token queries, 64-token passages',
                  ['Test','Correct','95% range','Find passage','Find query','Threshold'],results)
    text += f"""<p>The same 12 noun contrasts and eight actor pairs recur across word orders and locations.
    The ranges resample whole noun rows and actor pairs. They show sensitivity to this selection.
    The role result is <b>{pct(a['roles']['same'])}</b> when both texts mention the same person first
    and <b>{pct(a['roles']['opposite'])}</b> when the order differs.</p>"""
    categories = ('Correct','Wrong object','Reversed roles','Both wrong')
    portions = a['both']['fractions']
    segments = ''.join(f'<i class="c{i}" style="width:{value*100:.4f}%"></i>' for i,value in enumerate(portions))
    legend = ''.join(f'<span><i class="c{i}"></i>{label} <b>{pct(portions[i])}</b></span>'
                     for i,label in enumerate(categories))
    text += f'''<div class="breakdown"><h3>Where the four-way votes went</h3>
    <div class="bar" aria-hidden="true">{segments}</div><div class="legend">{legend}</div>
    <p>With four alternatives the key chose the correct object but swapped the people
    <b>{pct(portions[2])}</b> of the time. That happened about as often as choosing the right story.</p></div>'''
    def comparison(lookup):
        return [[e(label),*(pct(main[k][task]['estimate']) for task in ('object','roles','both')),
                 pct(main[k]['roles']['same']),pct(main[k]['roles']['opposite'])] for k,label in lookup.items()]
    text += disclosure('Compare frozen models, learned keys and hand-written rules',
        table('Matched rivals and all four alternatives',
              ['Method','Object','Roles','Both','Roles · same order','Roles · reversed order'],
              comparison({**EVENT_NAMES,**EXTRA_EVENTS}))+
        '''<p>Synopsis, Next and Shift are F284 search keys learned with supplied descriptions, real continuations
        and incorrect pairings, respectively. Their root controls skip the final projection.
        Frozen keeps the F263 writer unchanged. F283 adds a learned key on top of it.
        The language model averages F258 contextual states.</p>
        <p>The verb rule identifies the transfer and compares literal nouns. The dictionary also supplies the
        24 known mappings. The inverted rule flips one side. These rules check the test itself.
        This small vocabulary and fixed grammar limit the conclusions.</p>''')
    controls = []
    for k,label in [('main','Different · 64'),('repeat','Repeated · 64'),('event','Different · 16'),
                    ('repeat_event','Repeated · 16')]:
        view = r['views'][k][PRIMARY]
        controls.append([label,*(pct(view[j]['estimate']) for j in ('object','roles','both'))])
    text += disclosure('What if both texts use the same noun or the story contains only the event?',
                       table('Synopsis · wording and passage length',['Noun · tokens','Object','Roles','Both'],controls)+
                       '''<p>The query is always 16 tokens. In the repeated condition the query adopts the passage noun.
                       The shorter passage keeps the original 16-token event slice. It removes three background sentences.
                       This changes the length and tree depth together.</p>''')
    joint = a['both']['joint']
    body = table('After selecting an address with the Synopsis key',
                 ['Separate detail reader','Query fields','Passage fields','Both found + intact','Uniform baseline'],
                 [[label,pct(r['detail'][key]['q']['arguments']),pct(r['detail'][key]['p']['arguments']),
                   pct(joint[key]['estimate']),pct(joint[key]['uniform'])]
                  for key,label in [('Synopsis','F284 Synopsis'),('F263','Frozen F263')]])
    text += disclosure('Can the reader still recover the people and the object?',body+
        '''<p>Query and passage fields measure direct recovery from the corresponding packet.
        Joint credit requires choosing the right address among four and opening the right giver, receiver
        and noun at the known event position. Uniform uses the same reader with random addresses.
        A frozen archive needs a separate model.</p>''')
    text += '''<p class="note">The two-choice targets require 60% accuracy, a lower bound above 50% and both
    directions above chance. Roles also require both mention orders above chance. The four-way target
    requires an estimate and lower bound above 50%. The overall test checks gains over Shift and
    trigrams as well as varied keys. The candidate noun pairs include loose synonyms and more specific
    categories such as puppy for dog.</p></section>'''
    return text


def animal_controls(view):
    methods = {name:value['label'] for name,value in view['methods'].items()}
    top = select('a-method','Search method',methods)
    top += select('a-view','Candidates',dict(four='Four choices',five='Five nearest',contrast='Same vs other family'))
    top += select('a-episode','Episode',range(1,43))
    top += select('a-source','Query word',ANIMALS)
    edits = select('a-edit','Text version',CONTROL_LABELS)
    edits += select('a-fixed','Keep the context of',ANIMALS[:4])
    shortcuts = ''
    if 'Synopsis' in methods:
        shortcuts = '''<div class="presets" aria-label="Episode 1 with Synopsis">
        <span>Episode 1 · Synopsis</span>
        <a href="#neighbors?method=Synopsis&amp;view=five&amp;episode=0&amp;source=0">Cat · nearest five</a>
        <a href="#neighbors?method=Synopsis&amp;view=five&amp;episode=0&amp;source=5">Puppy · nearest five</a>
        <a href="#neighbors?method=Synopsis&amp;view=contrast&amp;episode=0&amp;source=1">Dog · compare families</a>
        </div>'''
    return f"""<section class="live experiment" id="neighbors" aria-labelledby="neighbors-title">
    <div class="titlebar"><h2 id="neighbors-title">Inspect a neighborhood</h2>
    <a id="a-link" class="bookmark" href="#neighbors">Link to selection</a></div>{shortcuts}
    <div class="controls">{top}</div>
    <div class="edit" id="a-options"><div class="controls">{edits}<span id="a-edit-note"></span></div></div>
    <div class="source"><div class="source-head"><span id="a-source-head"></span>
    <button id="a-swap" type="button">⇄ Swap word sets</button></div>
    <div id="a-query"></div></div>
    <div id="a-status" class="status" aria-live="polite"></div>
    <div class="grid" id="a-choices"></div>
    <p id="a-summary" class="explain"></p>
    <p class="note">Gold marks the animal token or its replacement. Green marks the same family.
    Truncated text can start or end mid-sentence. Any opened text comes from a separate 1,024-byte
    F263 detail packet. Text edits are synthetic controls.</p></section>"""


def animals_page(page):
    text = title(290,'Natural fragments','Which stories share an animal family?')
    text += '''<p class="lede">Match cat with kitten, dog with puppy, rabbit with bunny and horse with pony.
    Each fragment contains 16 subword tokens from a different story.</p>'''
    if 290 not in page['studies']:
        return text+'<p>Examples and comparisons will appear after the animal study is verified.</p>'
    study = page['studies'][290]
    primary = study['views']['Synopsis']['full']
    intact = primary['intact']
    text += measures([('One of four',intact['estimate'],.25,'Same family · chance 25%'),
                      ('Among the nearest five',primary['pool']['p5']['estimate'],.25,'Family precision · chance 25%'),
                      ('Found and read exactly',intact['joint']['estimate'],intact['uniform'],
                       f"Uniform with same reader · {100*intact['uniform']:.2f}%")])
    text += f'''<p class="note">The primary key, Synopsis, learned from supplied descriptions.
    Next trained on continuations and reached <b>{pct(study['views']['Next']['full']['intact']['estimate'])}</b>
    on the same four choices. The markers show baselines. These 42 groups use 336 different stories.</p>'''
    if view:=page['payload'].get('animals'):
        text += animal_controls(view)
    else:
        text += '<p class="muted">Example files are unavailable. The summary covers the verified report.</p>'
    text += '<section class="analysis" id="family-scores"><h2>Does the pattern hold across stories?</h2>'
    labels = ['Cat · kitten','Dog · puppy','Rabbit · bunny','Horse · pony']
    rows = []
    for i,name in enumerate(labels):
        rows.append([name,*(pct(x) for x in intact['confusion'][i])])
    text += table('Synopsis · fraction of votes by source family',['Source','Cat','Dog','Rabbit','Horse'],rows)
    text += f'''<p>The diagonal is correct. For dog and puppy, the key picked the horse family
        <b>{pct(intact['confusion'][1][3])}</b> of the time and its own family
        <b>{pct(intact['confusion'][1][1])}</b> of the time.</p>
        <p>Synopsis reached <b>{pct(intact['estimate'])}</b>
        over both directions, with a 95% interval of {interval(intact)} when resampling whole groups.
        The intended mapping ranked {intact['rank']} of 24 permutations, including
        {intact['tied_mappings']} at the same score.</p>'''
    text += table('What changed when the words or names changed?',
                  ['Text version','One of four','95% range','A → B','B → A'],
                  [[e(label),pct(primary[key]['estimate']),interval(primary[key]),
                   *(pct(x) for x in primary[key]['directions'])] for key,label in CONTROL_LABELS.items()])
    text += f'''<p>Replacing each animal with “pet” left <b>{pct(primary['neutral']['estimate'])}</b>
        correct. Comparing just the animal embeddings from this model gave
        <b>{pct(study['views']['SynopsisWord']['full']['intact']['estimate'])}</b>.
        Context and the animal itself both matter in this test.</p>
        <p class="note">A contains cat, dog, rabbit and horse. B contains kitten, puppy, bunny and pony.
        Fixing context holds each query intact and changes only the candidate animal, averaging four settings.
        Name controls retain an eight-token anchor and insert the same short sentence with different names.</p>'''
    def comparison(fields):
        rows = []
        for name,label in fields.items():
            if name not in study['views']:
                continue
            all_rows = study['views'][name]
            r = all_rows['full']
            rows.append([e(label),pct(r['intact']['estimate']),pct(all_rows['strict']['intact']['estimate']),
                         pct(r['pool']['p1']['estimate']),pct(r['pool']['p5']['estimate']),
                         pct(r['intact']['joint']['estimate'])])
        return table('All 42 groups and the stricter first 20',['Method','All','First 20','Nearest','Nearest 5','Found + exact'],rows)
    other = {k:k for k in study['views'] if k not in ANIMAL_NAMES}
    text += disclosure('Compare search keys and word-only controls',comparison({**ANIMAL_NAMES,**other})+
        '''<p>Word-only and frequency controls receive the location of the animal.
        The primary key receives all 16 tokens without a marker position. Nearest-five precision uses only
        complete opposite-side galleries of matching orientation with no shared content stem.
        Each eligible gallery has one item per family.</p>''')
    rows = []
    for name in ('Synopsis','Next','Synopsis3','Synopsis12','Synopsis48','Next3','Next12','Next48'):
        arm = name.rstrip('0123456789')
        r = study['views'][name]['full']['intact']
        interval_text = '—'
        if arm!=name:
            lo,hi = study['paired'][name][arm]['ci95']
            interval_text = f'{100*lo:+.2f} to {100*hi:+.2f}'
        gates = study['checks'][name]
        failed = [k for k,v in gates.items() if not v]
        reason = ', '.join({'spread':'Key diversity','retained':'Retention'}.get(k,k) for k in failed)
        rows.append([e(ANIMAL_NAMES[name]),pct(r['estimate']),interval_text,
                     'Passed' if study['passed'][name] else 'Missed · '+e(reason)])
    text += disclosure('What changes when an address is compressed?',
        table('Continuous keys and discrete alternatives',['Key','One of four','95% change vs full (pp)','Target'],rows)+
        '''<p>The full key occupies 1,024 bytes. Each discrete format uses its own 4 MiB dictionary.
        Retention requires a paired lower bound above −5 percentage points versus the full key.
        Key diversity requires variance of at least 0.001 and at most 5% of packets identical to the
        most common one. A short key points to separate detail storage.</p>''')
    verdict = 'passed' if study['passed']['Synopsis'] else 'missed'
    text += f'''<p class="note">The registered Synopsis comparison {verdict} its complete test.
       The screen requires 40% accuracy, a lower bound over 25%, both directions and both early/late
       orientations above chance, nearest-five precision above chance, varied keys and paired gains over
       Shift, the neutral edit, the frozen root and trigrams. Four familiar word pairs cannot establish
       general concept learning. A high score can reflect word associations.</p></section>'''
    return text



def evidence(page,base):
    rows = []
    for n,record in page['records'].items():
        title_text = e(TITLES[n])
        if n in page['studies']:
            links = []
            for filename,caption in [('verified','Report JSON'),('setup','Setup')]:
                path = (record['path']/(filename+'.json')).resolve()
                link = os.path.relpath(path,Path(base).resolve())
                links.append(f'<a href="{e(link)}">{caption} ↗</a>')
            decision = e(page['studies'][n]['decision'])
            pinned = 'Pinned' if record['pinned'] else 'Local'
            message = f'{decision} · {pinned} <code>{record["sha"][:12]}</code>'
            info = ' '.join(links)
        else:
            info = ''
            message = e(record['pending'])
        rows.append(f'<article id="f{n}"><strong>F{n} · {title_text}</strong>'
                    f'<span>{message}</span><div>{info}</div></article>')
    notices = ''.join(f'<p class="note">{e(x)}</p>' for x in page['notices'])
    return f'''<p class="overline">Evidence and limits</p><h1>What these tests measure</h1>
    <p class="lede">The examples use saved outputs. This page never sends text to a model.
    The results concern two small open panels, with the closed exam left untouched.</p>
    <div class="records">{"".join(rows)}</div>{notices}
    <h2>How the two tests fit together</h2>
    <p>Finding a story about a kitten from a cue about a cat requires recognizing a related word.
    Swapping the two people in a handoff keeps every word but changes the event. Success on one
    test gives no guarantee on the other.</p>
    <h2>Search and reconstruction</h2>
    <p>A key points to a stored record. A detail packet lets a separate reader reconstruct text at that address.
    These are different operations. The F284 search representations come from tuning one shared Transformer
    and a search projection. F263 provides the original frozen tree. F283 learns only the projection.</p>
    <h2>Reading the scores</h2>
    <p>Within each search the largest score wins. Centered cosine compares the angles of representations
    after subtracting a validation average. Lexical methods compare the original text instead.
    Scores have meaning within one method and candidate set. Tiny differences up to 10⁻⁹ share a vote.
    The page ranks with the recorded precision before rounding for display.</p>
    <p>Handoff labels come from a fixed dictionary and role grammar. Animal labels follow four preassigned
    word families. The search model receives neither these labels nor the marker location. Some explicit
    controls receive word positions, a dictionary or both. Those controls help explain shortcuts.</p>
    <p class="note">The builder checks experiment, setup and display-file digests and recounts choices from
    saved scores. A pinned result also matches an expected SHA-256 digest. Local JSON links work beside the
    original experiment folders. The interactive panels work offline after copying this HTML file.</p>'''


STYLE = r"""
:root{--ink:#162b40;--navy:#142940;--sub:#455f73;--teal:#00685e;--mint:#dff3eb;--slate:#36598f;--blue:#e6eefb;
 --rust:#9e3922;--gold:#ffd365;--sand:#f8e7dc;--page:#f7f8f3;--paper:#fffefa;--line:#ccd9db;
 --sans:"Avenir Next",system-ui,-apple-system,"Segoe UI",sans-serif;--serif:Charter,Georgia,serif;
 --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;color-scheme:light}
*{box-sizing:border-box}
html{scroll-padding-top:4.8rem}
body{background:var(--page);color:var(--ink);margin:0;font:1rem/1.56 var(--sans);font-variant-numeric:tabular-nums}
.frame{margin-inline:auto;width:min(66rem,100% - clamp(2rem,8vw,7rem))}
a{color:var(--teal);text-underline-offset:.23rem;text-decoration-thickness:1px}
a:hover{color:var(--rust)}
:focus-visible{outline:3px solid #4774cc;outline-offset:3px}
.skip{position:fixed;left:-100rem;top:1em;z-index:6;background:white}
.skip:focus{left:1rem}
.top{background:var(--navy);color:white}
.top .frame,nav .frame,.brand,.titlebar,.line,.source-head,.controls,.legend{display:flex;align-items:center}
.top .frame{justify-content:space-between;gap:1rem;padding:1.1rem 0}
.brand{font-size:1.06rem;font-weight:700}
.brand i{display:inline-block;width:10px;height:22px;border-radius:2px;background:#93e5c7;transform:skewX(-12deg);margin-right:4px}
.brand i+i{background:#f8e77d;margin-right:.76rem}
.top a{color:#e0f8f1;font-size:.91rem;font-weight:660;padding:.36rem 0}
nav{position:sticky;top:0;z-index:5;background:var(--page)}
nav .frame{gap:.6rem;padding:.57rem 0;border-bottom:1px solid var(--line)}
nav a{flex:1;text-align:center;text-decoration:none;font-weight:670;font-size:.95rem;padding:.64rem .25rem;border-radius:.48rem}
nav a[aria-current]{background:var(--teal);color:white}
nav a:hover{background:var(--mint);color:var(--teal)}
.chapter{padding:clamp(1.7rem,3.8vw,3rem) 0 2.8rem}
h1,h2,h3,p{margin:0}
p{max-width:77ch;margin:.8rem 0}
h1,h2{font:normal clamp(2.35rem,5.2vw,4.3rem)/1.03 var(--serif);letter-spacing:-.046em;text-wrap:balance}
h2{font-size:clamp(1.72rem,3.25vw,2.35rem);margin:1.7rem 0 .85rem;letter-spacing:-.036em}
h3{font-size:1.02rem;margin:.9rem 0 .45rem}
.overline,.source-head,.eyebrow{font-size:.78rem;letter-spacing:.095em;text-transform:uppercase;font-weight:750}
.overline{color:var(--teal);margin:0 0 .55rem}
.lede{font-size:clamp(1.04rem,1.9vw,1.18rem);max-width:78ch;line-height:1.45}
.note,.muted{font-size:.9rem;color:var(--sub);max-width:93ch}
.measures{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:1rem;margin:1.35rem 0 .72rem}
.measures>div{display:grid;gap:.24rem;border:1px solid var(--line);border-radius:.63rem;background:var(--paper);
 padding:.9rem 1.12rem 1rem;align-content:start}
.measures span{font-size:.92rem;font-weight:650}
.measures strong{font:normal clamp(1.95rem,3.9vw,2.65rem)/1.17 var(--serif);font-variant-numeric:lining-nums tabular-nums}
.measures small{color:var(--sub);font-size:.83rem}
.track{height:.47rem;border-radius:.12rem;background:#e1e8e8;position:relative;margin:.26rem 0 .32rem}
.track i{display:block;height:100%;border-radius:.12rem;background:var(--teal)}
.track b{position:absolute;top:-.19rem;height:.85rem;width:2px;background:var(--ink)}
.experiment,.analysis{margin-top:1.65rem;padding-top:1.55rem;border-top:1px solid var(--line)}
.titlebar{gap:.5rem 1rem;justify-content:space-between;flex-wrap:wrap;margin-bottom:1rem}
.titlebar h2,.analysis>h2{margin:0}
.bookmark{font-size:.88rem;font-weight:650}
.presets{display:flex;align-items:center;gap:.42rem 1.2rem;flex-wrap:wrap;margin:0 0 1rem;
 font-size:.86rem;color:var(--sub);font-weight:590}
.presets a{padding:.27rem 0}
.controls{flex-wrap:wrap;gap:.6rem .88rem;align-items:end}
.controls label{display:grid;gap:.26rem;color:var(--sub);font-size:.81rem;font-weight:665;max-width:100%}
[hidden]{display:none!important}
button,select{font:610 .95rem/1.3 var(--sans);color:var(--ink);background:var(--paper);padding:.45rem .6rem;
 height:2.8rem;border-radius:.49rem;cursor:pointer;border:1px solid #90a5ab;max-width:100%;min-width:0}
select:hover{border-color:var(--teal);background:var(--mint)}
.edit{margin:.78rem 0 1.1rem;padding:.87rem .95rem;border:1px solid var(--line);background:#edf1ef;border-radius:.6rem}
.edit select{font-size:.9rem}
.edit .controls{gap:.5rem .7rem}
.edit span{font-size:.86rem;font-weight:500;color:var(--sub);max-width:60ch;align-self:center;margin-top:.8rem}
.source,.choice,.status,.breakdown{border-radius:.68rem;padding:1.02rem 1.17rem}
.source{margin-top:1rem;color:white;background:var(--navy)}
.source-head{justify-content:space-between;gap:.55rem;flex-wrap:wrap;color:#9ae5d3}
.source button{background:#23415d;border:1px solid #6b8a9d;color:white;font-size:.91rem}
.source button:hover{color:var(--navy);background:var(--mint)}
.fragment{font:1.23rem/1.42 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere;margin:.46rem 0 0}
.source .fragment{font-size:1.39rem;margin-top:.62rem}
.fragment mark{background:#ffedaf;color:var(--navy);border-radius:.12rem}
.source .fragment mark{background:#ffe597}
.fragment .miss{color:var(--rust);background:#fbe5d8;text-decoration:underline dashed 1.2px;text-underline-offset:.18rem}
.status{margin:.7rem 0;background:var(--mint);padding:.82rem 1.13rem}
.status.wrong{background:var(--sand)}
.status.split{background:var(--blue)}
.line{justify-content:space-between;gap:.18rem .8rem;flex-wrap:wrap;font-size:.92rem}
.status small,.choice small{display:block;color:var(--sub);font-size:.87rem;margin-top:.28rem}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.72rem;align-items:stretch}
.choice,.breakdown{min-width:0;background:var(--paper);border:1px solid var(--line)}
.choice.chosen{background:#f4f6fb;border-color:#96abcd}
.choice.target{background:#f2faf6;border:2px solid var(--teal)}
.choice.wide{grid-column:1/-1}
.choice .line{font-size:.91rem;color:var(--sub)}
.choice.target .line{color:var(--teal)}
.choice .line strong{font-size:1.01rem;color:var(--ink)}
.choice code,.records code{font:.86rem var(--mono)}
.tags{display:flex;gap:.4rem .75rem;align-items:center;flex-wrap:wrap;margin-top:.43rem}
.tags span{font-weight:650;font-size:.84rem}
.tags span:first-child{color:var(--sub)}
.tags strong{color:var(--teal);font-size:.9rem}
.tags em{font-size:.83rem;font-style:normal;font-weight:700;color:var(--rust)}
.explain{background:#e7edf2;color:#243d53;padding:.82rem 1.08rem;max-width:none;border-radius:.55rem;
 margin-top:.82rem;font-weight:585;font-size:.94rem}
details{border-top:1px solid var(--line);margin-top:.8rem;padding:.72rem 0 .35rem}
summary{font-weight:660;color:var(--teal);cursor:pointer}
summary:hover{color:var(--rust)}
.choice details{margin-top:.83rem;padding:.72rem 0 .05rem}
.choice summary{font-size:.86rem}
.choice details .fragment{font-size:1.11rem}
.table{background:var(--paper);border:1px solid var(--line);border-radius:.66rem;margin:1.15rem 0;overflow:auto}
table{width:100%;border-collapse:collapse;font-size:.92rem}
caption{text-align:left;font-size:.88rem;font-weight:680;padding:.8rem .94rem .3rem}
th,td{text-align:right;padding:.8rem .9rem;border-bottom:1px solid #dfe5e5}
th:first-child{text-align:left}
thead th{color:var(--sub);font-size:.84rem;line-height:1.36}
tbody tr:last-child th,tbody tr:last-child td{border:none}
tbody tr:hover{background:var(--mint)}
.breakdown{margin:1.12rem 0 1.45rem}
.breakdown h3{margin:0}
.bar{display:flex;height:1.14rem;overflow:hidden;border-radius:.26rem;margin:.78rem 0}
.legend{flex-wrap:wrap;gap:.35rem 1.24rem;font-size:.85rem}
.legend i{display:inline-block;width:.73rem;height:.73rem;border-radius:.1rem;margin-right:.33rem}
.c0{background:var(--teal)}.c1{background:#daa435}.c2{background:#b54e31}.c3{background:#647693}
.records article{display:grid;grid-template-columns:1.2fr 1fr auto;gap:.35rem 1rem;
 padding:.9rem 0;border-bottom:1px solid var(--line);font-size:.9rem}
.records article>div{display:flex;gap:1.1rem}
footer{display:flex;justify-content:space-between;gap:1rem;border-top:1px solid var(--line);
 padding:1.35rem 0 2.5rem;font-size:.9rem}
@media(max-width:960px){
 .controls{gap:.65rem}
 .measures{gap:.68rem}
 .measures>div{padding:.85rem}
 .measures span{font-size:.86rem;line-height:1.3}
 .edit span{margin:.5rem 0 .1rem}
 th,td{padding:.68rem .6rem}
 .records article{grid-template-columns:1fr 1fr}
}
@media(max-width:740px){
 html{scroll-padding-top:4.1rem}
 .top .frame{padding:.73rem 0}.brand{font-size:.97rem}.top a{font-size:.81rem}
 nav a{font-size:.88rem;padding:.58rem .1rem}
 nav .frame{gap:.28rem;padding:.39rem 0}
 .measures{display:block;border-top:1px solid var(--line);margin-top:1rem}
 .measures>div{grid-template-columns:minmax(0,1fr) auto;column-gap:1rem;row-gap:.13rem;
   padding:.65rem 0;border-width:0 0 1px 0;border-radius:0;background:transparent}
 .measures strong{grid-row:1/4;grid-column:2;align-self:center;font-size:1.93rem}
 .measures small{font-size:.76rem}
 .track{height:.36rem;margin:.24rem 0}.track b{top:-.17rem;height:.7rem}
 .titlebar{margin-bottom:.85rem}
 .experiment,.analysis{margin-top:1.28rem;padding-top:1.25rem}
 .controls,.edit .controls{gap:.52rem .63rem}
 .controls label{flex-grow:1}
 .edit{padding:.7rem}
 button,select,.edit select{font-size:.87rem;padding:.4rem}
 .grid{grid-template-columns:minmax(0,1fr)}
 .choice,.source,.breakdown{padding:.84rem .94rem}
 .source .fragment{font-size:1.22rem}
 .source-head{font-size:.75rem}
 .source button{font-size:.84rem;height:2.65rem}
 .status{padding:.74rem .86rem}
 .status small,.choice small{font-size:.81rem}
 .fragment{font-size:1.15rem}
 .records article{grid-template-columns:1fr}
 table,tbody,caption{display:block}
 thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.4rem .66rem;
   padding:.72rem .92rem;border-bottom:1px solid var(--line);font-size:.88rem}
 tbody tr:last-child{border:none}
 tbody th,tbody td{border:none;text-align:left;padding:0;overflow-wrap:anywhere}
 tbody th{grid-column:1/-1}
 td::before{content:attr(data-field);display:block;font-size:.74rem;font-weight:570;color:var(--sub)}
 .legend{display:grid;grid-template-columns:1fr 1fr;gap:.35rem .6rem}
}
@media(max-width:430px){
 h1{font-size:2.13rem}.top .frame{gap:.35rem}.note{font-size:.85rem}
 .controls label{font-size:.77rem}
 .controls{gap:.43rem .54rem}
 .edit .controls{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .edit span,.edit label:first-child{grid-column:1/-1}
 .presets{gap:.35rem .85rem}
 .presets span{flex-basis:100%}
 .legend{grid-template-columns:1fr}
 tbody tr{grid-template-columns:repeat(2,minmax(0,1fr))}
 tbody td{font-size:.87rem}
}
@media(max-width:366px){
 .controls label{flex-basis:100%}
 .edit .controls{grid-template-columns:1fr}
 .choice .line{font-size:.82rem}
 .measures strong{font-size:1.68rem}
}
@media print{
 nav,.live,.skip,footer{display:none!important}
 .chapter[hidden]{display:block!important}
 .table{break-inside:avoid}
}
"""



SCRIPT = r"""
(()=>{
 'use strict';
 const $=id=>document.getElementById(id);
 const page=JSON.parse($('payload').textContent);
 const decoder=new TextDecoder(),cache=new Map();
 const bank=page.bank.map(hex=>Uint8Array.from(hex.match(/../g),v=>parseInt(v,16)));
 const get=id=>$(id).value;
 const num=id=>Number(get(id));
 const label=id=>$(id).selectedOptions[0].textContent;
 function el(kind,text,css){
   const node=document.createElement(kind);
   if(text!==undefined)node.textContent=text;
   if(css)node.className=css;
   return node;
 }
 function bytes(value){
   if(!cache.has(value))cache.set(value,new DataView(Uint8Array.from(atob(value),c=>c.charCodeAt(0)).buffer));
   return cache.get(value);
 }
 const u8=(value,i)=>bytes(value).getUint8(i);
 const u16=(value,i)=>bytes(value).getUint16(2*i,true);
 const f64=(value,i)=>bytes(value).getFloat64(8*i,true);
 function tokens(value,i,n){
   const a=bytes(value);
   return Array.from({length:n},(_,j)=>a.getUint16(2*(n*i+j),true));
 }
 const decode=ids=>decoder.decode(Uint8Array.from(ids.flatMap(i=>Array.from(bank[i]))));
 const pct=value=>value===0?'0%':value===1?'100%':(value*100).toFixed(2)+'%';
 function fragment(ids,start=-1,count=1,reference=null){
   const text=el('div',undefined,'fragment');
   const kind=i=>reference&&ids[i]!==reference[i]?'miss':i>=start&&i<start+count?'mark':'';
   for(let i=0;i<ids.length;){
     let j=i+1;
     while(j<ids.length && kind(i)===kind(j))j++;
     const group=el(kind(i)==='mark'?'mark':'span',decode(ids.slice(i,j)),kind(i)==='miss'?'miss':'');
     group.title=i+1===j?'Token '+j:'Tokens '+(i+1)+'–'+j;
     text.append(group);
     i=j;
   }
   if(text.textContent!==decode(ids)){
     text.textContent=decode(ids);
     text.title='A UTF-8 character crosses a boundary. Showing the text without highlighting.';
   }
   return text;
 }
 function verdict(id,title,panel,description,hit,tied=false){
   const wrap=$(id);
   wrap.className='status'+(tied?' split':hit?'':' wrong');
   const line=el('div',undefined,'line');
   line.append(el('strong',title),el('span',panel));
   wrap.replaceChildren(line,el('small',description));
 }
 function card(title,sub,score,ids,start,length,correct,chosen,rank){
   const wrap=el('article',undefined,'choice'+(correct?' target':'')+(chosen?' chosen':''));
   const top=el('div',undefined,'line');
   const value=el('code',score.toFixed(5));
   value.title=String(score);
   top.append(el('strong',title),value);
   const tags=el('div',undefined,'tags');
   tags.append(el('span',sub));
   if(rank)tags.append(el(correct?'strong':'em',rank));
   wrap.append(top,tags,fragment(ids,start,length));
   return wrap;
 }
 function readback(title,source,read,ok,fields=false){
   const count=read.reduce((n,v,i)=>n+Number(v===source[i]),0);
   const section=el('details');
   const label=title+' · '+count+' / 16'+(fields?(ok?' · fields intact':' · field error'):'');
   section.append(el('summary',label),fragment(read,-1,0,source));
   if(fields)section.append(el('small','Only the 16-token event is shown. Fields check both people in their roles and the noun.'));
   return section;
 }
 function bookmark(id,prefix,fields,extra={}){
   const params=new URLSearchParams();
   fields.forEach(name=>{
     const x=$(prefix+name);
     if(!x.disabled&&!x.closest('label').hidden&&!x.closest('[hidden]:not(.chapter)'))params.set(name,x.value);
   });
   for(const [name,value] of Object.entries(extra))params.set(name,String(value));
   $(prefix+'link').href='#'+id+'?'+params.toString();
 }
 function bind(prefix,fields,fn){
   for(const name of fields)$(prefix+name).addEventListener('change',fn);
   fn();
 }
 function restore(prefix,fields,params){
   for(const k of fields){
     const x=$(prefix+k);
     if(params.has(k)&&Array.from(x.options).some(o=>o.value===params.get(k)))x.value=params.get(k);
   }
 }

 // The four stored event labels are two nouns crossed with the two directions.
 const events=page.events, hFields=['method','test','direction','view','noun','actors','voice','mood','position'];
 const readerFor={F284Synopsis:'Synopsis',F284Next:'Next',F284Shift:'Shift',RootSynopsis:'Synopsis'};
 const hDescriptions={
   F284Synopsis:'The projected key learned to match supplied synopses.',
   F284Next:'The projected key learned to match continuations.',
   F284Shift:'The training pairs were deliberately mismatched.',
   RootSynopsis:'The Synopsis writer scores with its unprojected root.',
   F283Synopsis:'Only the search projection was trained. The tree stayed frozen.',
   F263:'The frozen tree compares the detail roots directly.',
   F258:'The language model compares average contextual states.',
   Trigram:'Compare sets of three-character strings.',
   Word:'Compare word counts. Reversing the names keeps the same counts.',
   First:'Match only the first person mentioned.',
   Verb:'Parse roles from the verb and reward a literal noun match.',
   Oracle:'The verb rule has the 24 noun mappings. This is a positive control.',
   Flipped:'The dictionary rule deliberately reverses one direction.'
 };
 let exchange=0;
 function handoff(){
   const method=get('h-method'),test=get('h-test'),direction=num('h-direction'),variant=get('h-view');
   const view=events.views[variant],reader=view.methods[method];
   const [prompt,target]=direction?[view.sides[1],view.sides[0]]:[view.sides[0],view.sides[1]];
   const actors=num('h-actors'),nouns=num('h-noun'),setting=Math.floor(nouns/2),position=num('h-position');
   const family=events.nouns[setting],people=events.actors[actors];
   const episode=((((setting*8+actors)*2+num('h-voice'))*2+num('h-mood'))*4+position);
   const row=reader.rows?u16(reader.rows,episode):episode;
   const source=2*exchange+nouns%2;
   const index=(side,id)=>u16(events.lookup[side],4*episode+id);
   const text=(side,id)=>tokens(events.ids[side],index(side,id),side==='p'?64:16);
   const order=side=>Array.from({length:4},(_,i)=>u8(events.order['qr'.includes(side)?'q':'p'],4*episode+i));
   const address=(side,id)=>('qr'.includes(side)?'Q':'P')+(order(side).indexOf(id)+1);
   const tag=(side,id)=>people[id>>1]+' → '+people[1-(id>>1)]+' · '+family[2*(id%2)+(side==='q'?0:1)];
   const role=(source,id)=>['Correct event','Wrong object','Reversed roles','Both wrong'][source^id];
   const offset=side=>side==='p'?position*16:0;
   const word=side=>side==='p'?'Passage':side==='e'?'Event':'Query';
   const rank=focus=>{
     const allowed={roles:[0,2],object:[0,1],both:[0,1,2,3]}[test];
     const list=order(target).filter(id=>allowed.includes(id^focus)).map(id=>{
       const col=direction?id*4+focus:focus*4+id;
       return {id,score:f64(reader.matrix,16*row+col)};
     });
     const best=Math.max(...list.map(x=>x.score));
     const high=list.filter(x=>x.score>=best-1e-9).map(x=>x.id);
     return {list,high,answer:high.map(id=>address(target,id)).join(' + ')};
   };
   for(const opt of $('h-noun').options){
     const j=Number(opt.value),g=events.nouns[j>>1],k=2*(j%2);
     opt.textContent=view.sides[0]==='q'?g[k]+' → '+g[k+1]:g[k+1]+' → '+g[k+1];
   }
   const words=text(prompt,source);
   $('h-source-head').textContent=word(prompt)+' '+address(prompt,source)+' · '+tag(prompt,source)+' · '+words.length+' tokens';
   $('h-source').replaceChildren(fragment(words,offset(prompt),16));
   const picked=rank(source),tied=picked.high.length>1,correct=picked.high.includes(source);
   const relevant=reader.rates[test];
   const choice=reader.title+(tied?' tied ':' chose ')+picked.answer+' · Correct '+address(target,source);
   verdict('h-status',choice,'All cases '+pct(relevant[0])+' · This direction '+pct(relevant[1+direction]),
     hDescriptions[method]+' '+(tied?'A tie shares the vote. ':'')+'Gallery '+(episode+1)+' of 1,536.',correct,tied);
   const grid=$('h-choices');
   grid.replaceChildren();
   for(const {id,score} of picked.list){
      const input=text(target,id), chosen=picked.high.includes(id), start=offset(target);
      const item=card(address(target,id)+' · '+tag(target,id),role(source,id),score,input,start,16,
                      id===source,chosen,chosen?(tied?'Tied':'Nearest'):'');
      const own=readerFor[method];
      const policies=own?[own,'F263']:['F263','F283Synopsis'].includes(method)?['F263']:[];
      for(const k of policies){
        if(!events.reads[k])continue;
        const field=events.reads[k][target], ii=index(target,id);
        const decoded=tokens(field.ids,ii,16);
        const title=(k==='F263'?'Frozen tree':k+' tree')+(chosen?' · open':' · inspect');
        item.append(readback(title,input.slice(start,start+16),decoded,u8(field.good,ii),true));
      }
      grid.append(item);
   }
   const other=rank(source^2);
   const changed=other.answer!==picked.answer;
   const contrast='Reversing the handoff makes '+address(target,source^2)+' correct. ';
   $('h-summary').textContent=test==='object'?
     'Both choices preserve the roles. Only the object changes. Reversing the handoff changes both candidates too.':
     contrast+reader.title+(other.high.length>1?' then ties ':' then chooses ')+other.answer+
     (changed?'. The selected address changes.':'. The selected address stays the same.');
   bookmark('example','h-',hFields,{reverse:exchange});
 }
 if($('h-method')){
   bind('h-',hFields,handoff);
   $('h-swap').addEventListener('click',()=>{exchange^=1;handoff();});
 }

 const animals=page.animals,aFields=['method','view','episode','source','edit','fixed'];
 const interventions={
   intact:'No word substitutions. Both texts are real fragments.',
   neutral:'Replace each animal by “pet”. Labels still refer to the original animal.',
   scramble:'Keep the animal in place and shuffle all other subwords.',
   same:'Use the query-side animal words in all four candidates.',
   fixed:'Hold one candidate context constant and change only its animal.',
   name_match:'Add the same name on both sides for each family.',
   name_rotate:'Rotate the names across the four families on side B.',
   name_constant:'Use Ben in all four families on both sides.'
 };
 const variants={intact:0,neutral:1,scramble:2,same:3,name_match:8,name_rotate:9,name_constant:10};
 function activity(){
   const method=get('a-method'),entry=animals.methods[method],mode=get('a-view');
   const pool=mode!=='four',episode=num('a-episode'),src=num('a-source');
   const q=episode*8+src, side=src>>2, family=src%4, targetSide=4*(1-side);
   const names=animals.animals, marker=(variant,id)=>u8(animals.pos,336*variant+id);
   const text=(variant,id)=>tokens(animals.ids,336*variant+id,16);
   const edit=$('a-edit');
   for(const option of edit.options)option.disabled=!(option.value in entry.scores);
   if(!(edit.value in entry.scores))edit.value='intact';
   edit.disabled=pool||Object.keys(entry.scores).length===1;
   const current=pool?'intact':edit.value, version=entry.scores[current], fixed=current==='fixed';
   const context=num('a-fixed'), target=names[targetSide+family];
   const changing=current==='same'||fixed;
   const queryMode=changing?0:variants[current];
   $('a-options').hidden=pool;
   for(const option of $('a-fixed').options)option.textContent=names[targetSide+Number(option.value)];
   $('a-fixed').closest('label').hidden=!fixed;
   $('a-edit-note').textContent=edit.disabled?'Only original text was scored for this method.':interventions[current];
   const noun=names[src], goal=current==='same'?noun:target;
   $('a-source-head').textContent='Episode '+(episode+1)+' · '+(side?'B → A':'A → B')+' · '+noun+' → '+goal;
   $('a-query').replaceChildren(fragment(text(queryMode,q),marker(queryMode,q)));
   const grid=$('a-choices');
   grid.replaceChildren();
   let title,cut,about,ok,tied,help;
   const sourceNote=method.endsWith('Word')?'This control receives the isolated animal word. ':
      method.endsWith('Input')?'This control averages the input embeddings. ':
      /\d+$/.test(method)?'This discrete address requires its own 4 MiB dictionary. ':'';
   if(!pool){
     const idScores=Array.from({length:4},(_,j)=>f64(version.data,(fixed?(4*q+context):q)*4+j));
     const max=Math.max(...idScores);
     const winners=idScores.map((s,i)=>s>=max-1e-9?i:-1).filter(j=>j>=0);
     const who=i=>names[(current==='same'?4*side:targetSide)+i];
     ok=winners.includes(family);
     tied=winners.length>1;
     title=entry.label+(tied?' tied ':' chose ')+winners.map(who).join(' + ')+' · Correct '+goal;
     cut='All groups '+pct(version.rate);
     about=sourceNote+(fixed?'The score above averages all four candidate contexts.':
       current==='neutral'?'The original family labels are shown even though the text no longer names the animal.':
       'All groups include both directions. Each card shows its score against this query.');
     for(let j=0;j<4;j++){
       const id=episode*8+targetSide+(fixed?context:j), variant=fixed?4+j:variants[current];
       const ids=text(variant,id), chosen=winners.includes(j);
       const title=(current==='neutral'?'Original · ':'')+who(j);
       const cardNode=card(title,j===family?'Same family':'Other family',idScores[j],ids,
                   marker(variant,id),1,j===family,chosen,chosen?(tied?'Tied':'Nearest'):'');
       if(current==='intact'&&animals.opened){
         cardNode.append(readback('Open frozen detail',ids,tokens(animals.opened,id,16)));
       }
       grid.append(cardNode);
     }
     help=current==='intact'?'Try “Five nearest” to search other episodes. Each eligible group contributes one fragment per family.':
          'A control changes the text seen by the model. The expected category still comes from the original family assignment.';
   }else{
     const group=entry.pooled;
     const rows=mode==='five'?[0,1,2,3,4]:[5,6];
     const total=u16(animals.sizes,q);
     const nearest=f64(group.credit,2*q), p5=f64(group.credit,2*q+1);
     tied=Boolean(u8(group.tie,2*q));
     const boundary=Boolean(u8(group.tie,2*q+1));
     ok=nearest>0;
     title=entry.label+' · '+total+' eligible fragments';
     cut='This top five '+pct(p5)+' · All top fives '+pct(group.mean);
     about=sourceNote+'Nearest family credit '+pct(nearest)+'. '+
         (tied||boundary?'Ties share credit. Physical order breaks display ties.':'Only complete eligible groups enter this search.');
     const best=Math.max(f64(group.scores,7*q+5),f64(group.scores,7*q+6));
     if(mode==='contrast'){
       const same=f64(group.scores,7*q+5),other=f64(group.scores,7*q+6);
       const split=Math.abs(same-other)<=1e-9;
       cut=split?'The two families tie':same>other?'Same family wins':'Another family wins';
       about=sourceNote+'The best score on each side is shown. Nearest family credit '+pct(nearest)+
         (tied?'. Tied fragments share credit.':'.');
     }
     for(const rank of rows){
        const id=u16(group.idx,7*q+rank), score=f64(group.scores,7*q+rank), same=id%4===family;
        const ids=text(0,id);
        const heading=(rank<5?'#'+(rank+1)+' · ':'')+names[id%8]+' · Episode '+(1+(id>>3));
        const nearestHere=score>=best-1e-9;
        const cardNode=card(heading,same?'Same family':'Other family',score,ids,marker(0,id),1,
            same,nearestHere,nearestHere?(tied?'Top tie':'Nearest'):'');
        if(rank===4)cardNode.classList.add('wide');
        if(animals.opened)cardNode.append(readback('Open frozen detail',ids,tokens(animals.opened,id,16)));
        grid.append(cardNode);
     }
     help=mode==='five'?
       'All eligible opposite-side groups use the same early or late orientation. A shared content stem removes the entire group from this query.':
       'These two examples were selected after ranking, one from the target family and one from all other families. The label filter is for inspection only.';
   }
   verdict('a-status',title,cut,about,ok,tied);
   $('a-summary').textContent=help;
   bookmark('neighbors','a-',aFields);
 }
 if($('a-method')){
   bind('a-',aFields,activity);
   $('a-swap').addEventListener('click',()=>{
     $('a-source').value=String(num('a-source')^4);
     activity();
   });
 }

 function navigate(){
   const [id,query]=location.hash.slice(1).split('?');
   const params=new URLSearchParams(query||'');
   if(id==='example' && query && $('h-method')){
     restore('h-',hFields,params);
     exchange=params.get('reverse')==='1'?1:0;
     handoff();
   }
   if(id==='neighbors' && query && $('a-method')){
     restore('a-',aFields,params);
     activity();
   }
   const previous=document.querySelector('.chapter:not([hidden])');
   const dest=id?$(id):null, active=dest?.closest('.chapter')||((id==='top'||id==='main')&&previous)||$('handoffs');
   document.querySelectorAll('.chapter').forEach(node=>node.hidden=node!==active);
   document.querySelectorAll('nav a').forEach(a=>{
     if(a.getAttribute('href')==='#'+active.id)a.setAttribute('aria-current','page');
     else a.removeAttribute('aria-current');
   });
   if(dest)dest.scrollIntoView({block:'start'});
 }
 window.addEventListener('hashchange',navigate);
 document.querySelectorAll('.presets a').forEach(a=>a.addEventListener('click',()=>{
   if(a.hash===location.hash)navigate();
 }));
 navigate();
})();
"""



def html(page,base):
    payload = json.dumps(page['payload'],allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · Objects, roles and animal families</title>
<style>{STYLE}</style><noscript><style>.live{{display:none!important}}</style></noscript></head>
<body><a href="#main" class="skip">Skip to results</a>
<header class="top" id="top"><div class="frame"><div class="brand"><i></i><i></i>TinyStories</div>
<a href="index.html">← Study guide</a></div></header>
<nav aria-label="Explore"><div class="frame">
<a href="#handoffs">Handoffs</a><a href="#animals">Animals</a><a href="#evidence">Evidence</a>
</div></nav><main id="main" class="frame">
<noscript><p>The summary tables are available below. Enable JavaScript to change the examples.</p></noscript>
<section class="chapter" id="handoffs">{events_page(page)}</section>
<section class="chapter" id="animals">{animals_page(page)}</section>
<section class="chapter" id="evidence">{evidence(page,base)}</section>
</main><footer class="frame"><a href="index.html">← Back to the study guide</a><a href="#top">Top ↑</a></footer>
<script type="application/json" id="payload">{payload}</script><script>{SCRIPT}</script></body></html>
"""


def study_id(value):
    n = int(str(value).removeprefix('F'))
    if n not in RUNS:
        raise ValueError('Expected F257, F285 or F290')
    return n


def assigned(values,pin=False):
    out = {}
    for arg in values:
        name,value = arg.split('=',1)
        n = study_id(name)
        require(n not in out and value,'Duplicate or empty assignment')
        if pin:
            require(re.fullmatch('[0-9a-f]{64}',value),'Invalid SHA-256 digest')
        out[n] = value
    return out


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    src = cli.add_mutually_exclusive_group()
    src.add_argument('--data',type=Path,default=ROOT,help='Published root or llm-fundamentals directory')
    src.add_argument('--batch',type=Path,help='Staged tree of numbered study folders')
    cli.add_argument('--run',action='append',default=[],metavar='N=DIR',help='Override one study directory')
    cli.add_argument('--pin',action='append',default=[],metavar='N=SHA256',help='Expected result digest')
    cli.add_argument('--require',action='append',default=[],type=study_id,metavar='N',
                     help='Stop if the required study is missing')
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument('--no-examples',action='store_true',help='Skip tokenizer and signed NPZ reads')
    mode.add_argument('--complete',action='store_true',help='Require all three verified runs and example files')
    cli.add_argument('-o','--out',type=Path,help='Output HTML destination, default stdout')
    args = cli.parse_args(argv)
    try:
        page = collect(args.data,args.batch,runs=assigned(args.run),pins=assigned(args.pin,pin=True),
                       required=RUNS if args.complete else args.require,examples=not args.no_examples)
        if args.complete:
            require(not page['notices'],' '.join(page['notices']))
        out = args.out.expanduser() if args.out else None
        text = html(page,out.parent if out else Path.cwd())
        if out:
            require(out.suffix.lower() in ('.html','.htm') and out.name.lower() not in ('index.html','index.htm'),
                    'Choose an HTML filename beside index.html, for example meaning.html')
            out.parent.mkdir(parents=True,exist_ok=True)
            out.write_text(text,encoding='utf8')
        else:
            print(text)
    except (OSError,ValueError,KeyError) as exc:
        cli.error(str(exc))


if __name__=='__main__':
    main()
