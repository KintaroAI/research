"""Offline TinyStories synopsis search. Read verified archives using Python and NumPy.

    python -B subword_natural_guide.py --batch /tmp/subtree-1230 -o natural.html
    python -B subword_natural_guide.py --data ~/data/research --combined -o index.html

No checkpoint or model invocation. All decisions come from saved similarity tables
or the published character-trigram rule. Every displayed ranking is checked against
its registered panel. Keep this file beside subword_guide.py and subword_followups.py.
"""
from argparse import ArgumentParser
from base64 import b64encode
import json
from pathlib import Path
import re

import numpy as np

import subword_guide as ui
import subword_followups as more
from subword_guide import e, metric, ref, require, select, section, table


TITLES = {
    275:'Pilot pool for synopsis matching',
    276:'Open a recursive message to search its contents',
    277:'Recognize the next fragment by contrasting alternatives',
    278:'Expanded synopsis and passage galleries',
    281:'Two different descriptions of the same training passage',
    283:'Learn a search key from descriptions or next fragments',
}
LATER = {
    279:'Compare recursive summaries by depth',
    280:'Train with three levels of precision per component',
    282:'Keep exact text with a root and corrections',
    284:'Adapt the tree while learning to search',
    285:'Find the object, giver and recipient together',
    286:'Reduce the number of bits in a search key',
    287:'Measure what reconstruction preserves for a language model',
}
PINS = {
    **more.PINS,
    270:'24a5c69fabe5149bbe127b822d62860a391c1641147ec1daa268a285c2ee7c8b',
    274:'3adad49bee1ae34808962272de6b6767cdfa6c057a7afceee37f89ffe6f1b068',
    276:'c9715d47732075528b065e993d1352215c272a419e12e1e0e3e3961a2edfa967',
    277:'9894ab10b116f061ca2e31b2a304cafa96f6b8d2ac9d49683148938bf0f1b78c',
    278:'01501d0615df982250854f3f46538e6b8c62e32e100b3071e8fc98bbc163421d',
    281:'e0409a96922a7f3901469ff22606c53c86776405744d5d602703b42876cd9316',
    283:'a18af7f4dd78eb018d5379a533408ba8bca794f837cbdd5180a708238f8d777b',
}
READINGS = {275:'benchmark',276:'scores',277:'training',278:'lookup',281:'training',283:'bridge'}
SPLITS = ('hard','random')
ROOTS = ('Mean','Vector','Sign')
PRIMARY = 'Mean · Open'
LEXICAL = 'Character trigrams'
EPS = 1e-9
# A later search study can add one loader per verified study and one text/table renderer.
# Loaders get (page, split, raw_queries, raw_passages, panel) and may call add_view.
# Renderers get page and return trusted, escaped HTML. Use ui.SECTIONS for plain tables.
LOADERS = {}
CHAPTERS = {}


def packed(values,dtype):
    """Browser payloads are little-endian and contiguous, including on big-endian hosts."""
    return b64encode(np.ascontiguousarray(values,dtype=dtype).tobytes()).decode('ascii')


def packet_ids(ids,shape):
    values = np.asarray(ids)
    require(values.shape==shape and values.dtype.kind in 'ui' and
            values.size and 0<=values.min() and values.max()<10_000,
            f'Expected text IDs of shape {shape}')
    return packed(values,'<u2')


def word_text(row,bank):
    return b''.join(bank[i] for i in row).decode('utf8')


def trigrams(q,p,bank):
    """Recreate F278's literal character-set Jaccard, preserving punctuation and spaces."""
    def grams(row):
        s = word_text(row,bank).casefold()
        return {s[j:j+3] for j in range(len(s)-2)}
    def episode(a,b):
        left,right = [list(map(grams,words)) for words in (a,b)]
        return [[len(x&y)/len(x|y) for y in right] for x in left]
    return np.array([episode(a,b) for a,b in zip(q,p,strict=True)],dtype='f8')


def panel_labels(t,rival,exact):
    """Validate the query-to-passage permutation and the symmetric matched rivals."""
    n = len(t)
    require(n>0 and t.shape==rival.shape==exact.shape==(n,4) and
            t.dtype.kind in 'iu' and rival.dtype.kind=='i' and exact.dtype==bool,
            'Invalid panel labels')
    require(np.all(np.sort(t,axis=1)==np.arange(4)),'Invalid story permutation')
    if np.all(rival==-1):
        require(not exact.any(),'Random gallery contains a fabricated matched pair')
    else:
        require(np.all(np.sort(rival,axis=1)==np.arange(4)) and np.all(rival!=t),
                'Invalid matched rivals')
        reverse = np.argsort(t,axis=1)
        twin = np.take_along_axis(reverse,rival,axis=1)
        require(np.all(np.take_along_axis(twin,twin,axis=1)==np.arange(4)) and
                np.array_equal(exact,np.take_along_axis(exact,twin,axis=1)),
                'Asymmetric matched rivals')
    return dict(n=n,truth=t.tolist(),rival=rival.tolist(),exact=exact.tolist())


def recount(matrix,panel,record):
    """Check per-episode votes, including the opposite direction and exact-word subset."""
    scores = np.asarray(matrix,dtype='f8')
    require(scores.shape==(panel['n'],4,4) and np.isfinite(scores).all(),'Invalid query scores')
    a,b,exact = (np.asarray(panel[k]) for k in ('truth','rival','exact'))
    verify = ['four'] if np.all(b==-1) else ['four','two','exact_two']
    for kind in verify:
        if kind=='exact_two' and not exact.any():
            continue
        right = []
        tied = []
        counts = []
        for transpose in (False,True):
            lookup,other = (np.argsort(a,axis=1),np.argsort(b,axis=1)) if transpose else (a,b)
            view = scores.transpose(0,2,1) if transpose else scores
            true = np.take_along_axis(view,lookup[:,:,None],axis=2)[:,:,0]
            if kind=='four':
                valid = view >= view.max(axis=2,keepdims=True)-EPS
                ties = valid.sum(2)>1
                hit = (true>=view.max(2)-EPS)/valid.sum(2)
            else:
                wrong = np.take_along_axis(view,other[:,:,None],axis=2)[:,:,0]
                ties = np.minimum(true,wrong)>=np.maximum(true,wrong)-EPS
                hit = np.where(ties,.5,(true>wrong).astype(float))
            keep = np.ones_like(exact)
            if kind=='exact_two':
                keep = np.take_along_axis(exact,lookup,axis=1) if transpose else exact
            right.append(hit*keep)
            tied.append(ties&keep)
            counts.append(keep)
        right,counts = np.array(right),np.array(counts)
        expected = record[kind]
        numbers = counts.sum(axis=(0,2))
        means = right.sum(axis=(0,2))/np.maximum(1,numbers)
        require(np.array_equal(numbers,expected['counts']) and
                np.allclose(means,expected['episodes'],rtol=0,atol=1e-12) and
                np.sum(tied)==expected['ties'] and int((right==1).sum())==expected['strict'] and
                int(numbers.sum())==expected['queries'] and
                abs(right.sum()/numbers.sum()-expected['estimate'])<=1e-12 and
                all(abs(right[i].sum()/counts[i].sum()-expected[k])<=1e-12
                    for i,k in enumerate(('forward','backward'))),
                f'Ranking disagrees with the verified {kind} panel')
    return {k:ui.pct(record[k]['estimate']) for k in verify if k in record}


def add_view(panel,label,matrix,record,description,writer=None,child=None):
    """Register a matrix with one score per synopsis–story pair and a verified report record."""
    require(label not in panel['views'],'Duplicate search method')
    require(writer is None or writer in panel['decodes'],'Missing archived reader')
    stats = recount(matrix,panel,record)
    entry = dict(scores=packed(matrix,'<f8'),stats=stats,about=description,writer=writer)
    if label.endswith(' · Stored'):
        entry['childOnly'] = True
    if child is not None:
        require(child.shape==matrix.shape and child.min()>=0 and child.max()<4,
                'Child index outside the passage')
        entry['child'] = packed(child,'u1')
    panel['views'][label] = entry


def highlight(raw,cal,name,n):
    """Recover which 16-token child provided the archived Open or Stored maximum."""
    def vectors(blob,size):
        require(blob.shape==(size,1024) and blob.dtype==np.uint8,'Bad FP16 child buffer')
        rows = np.ascontiguousarray(blob).view('<f2').astype('f8')
        require(np.isfinite(rows).all(),'Nonfinite child packet')
        return rows

    def centered(field,rows):
        v = vectors(raw[field],rows)-vectors(cal[field],1024).mean(axis=0)
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-30)

    kind = {'Open':'predicted','Stored':'stored'}[name]
    q = centered('qwire',n*4).reshape(n,4,512)
    p = centered(kind,n*16).reshape(n,16,512)
    sims = (q @ p.transpose(0,2,1)).reshape(n,4,4,4)
    require(np.allclose(sims.max(3),raw[name],rtol=0,atol=1e-12)
            and np.allclose(sims.mean(3),raw[name+'Avg'],rtol=0,atol=1e-12),
            f'Child similarities disagree with saved {name} scores')
    return sims.argmax(axis=3)


def check_readback(pred,original,known):
    require(pred.shape==original.shape and pred.dtype.kind in 'ui','Readout dimensions changed')
    same = pred==original
    require(float(same.mean())==known['token'] and
            float(same.all(-1).mean())==known['exact'] and
            float(same.reshape(-1,8).all(1).mean())==known['leaf'],
            'Readout accuracy disagrees with F276')
    return packet_ids(pred,original.shape)


ABOUT = {
    'Root':'Compare the 16-token synopsis with one 64-token passage root by centered cosine.',
    'Open':'Expand one passage root into four predicted children. Use the highest centered cosine with a 16-token child.',
    'Stored':'Use the highest centered cosine with four saved 16-token children. This uses 4,096 bytes per passage.',
    'Unpacked':'Read both texts back from their roots and compare their token counts. Rare IDs carry more weight.',
}


def read_archives(page,split,q,p,panel):
    """Open only the NPZ files actually named in F276's verification."""
    study = page['studies'][276]
    n = panel['n']
    for writer in (*ROOTS,'Dense'):
        key = writer+'-'+split
        file = more.archive(page,276,key+'.npz',study['raw'][key])
        if file is None:
            continue
        reports = study['views'][split][writer]
        with np.load(file,allow_pickle=False) as raw:
            if writer=='Dense':
                add_view(panel,'Dense · Context',raw['Hidden'],reports['Hidden'],
                         'Use the average final states of the F258 language model. There is no free text decoder for this comparison.')
                continue
            require(raw['pwire'].shape==(n*4,64 if writer=='Sign' else 1024) and
                    raw['qwire'].shape==(n*4,1024),'Unexpected F276 message size')
            quality = study['fidelity'][split][writer]
            panel['decodes'][writer] = dict(
                q=check_readback(raw['qp'].reshape(q.shape),q,quality['query']),
                p=check_readback(raw['pp'].reshape(p.shape),p,quality['passage']))
            calkey = writer+'-val'
            calfile = more.archive(page,276,calkey+'.npz',study['raw'][calkey])
            children = {}
            if calfile is not None:
                with np.load(calfile,allow_pickle=False) as cal:
                    for name in ('Open','Stored'):
                        children[name] = highlight(raw,cal,name,n)
            for name in ('Open','Root','Stored','Unpacked'):
                add_view(panel,writer+' · '+name,raw[name],reports[name],ABOUT[name],
                         writer=writer,child=children.get(name))
            if writer=='Mean':
                add_view(panel,'Original · IDs',raw['Text'],reports['Text'],
                         'Compare the original texts by weighted token counts. F276 uses inverse square-root frequency weights.')


def panels(page,bank):
    study = page['studies'].get(278)
    if study is None or bank is None:
        return {}
    def file(name):
        return more.archive(page,278,name,study['raw'][name])
    inputs,labels = file('inputs.npz'),file('labels.npz')
    if not inputs or not labels:
        return {}
    data = {}
    with np.load(inputs,allow_pickle=False) as text, np.load(labels,allow_pickle=False) as record:
        for split in SPLITS:
            q,p = text[split+'_queries'],text[split+'_passages']
            panel = panel_labels(*(record[split+'_'+k] for k in ('truth','rival','exact')))
            n = panel['n']
            require(n==study['counts'][split] and len(study['records'][split])==n,
                    'F278 episode count differs')
            panel.update(q=packet_ids(q,(n,4,16)),p=packet_ids(p,(n,4,64)),
                         views={},decodes={},stems=[[row['shared'] for row in g['rows']]
                                                  for g in study['records'][split]])
            add_view(panel,LEXICAL,trigrams(q,p,bank),study['lexical'][split]['trigram'],
                     'Compare sets of lowercase three-character strings. Punctuation and spaces count. This method sees both original texts.')
            if 276 in page['studies']:
                read_archives(page,split,q,p,panel)
            for number,loader in LOADERS.items():
                if number in page['studies']:
                    loader(page,split,q,p,panel)
            data[split] = panel
    return data


def readout_check(raw,matrix,panel,decodes):
    """F283 archives actual selected words. Check every saved vote and chosen read."""
    n = len(matrix)
    for direction in (0,1):
        t,r = [np.asarray(panel[k]) for k in ('truth','rival')]
        if direction:
            t,r = t.argsort(1),r.argsort(1)
        scores = matrix.transpose(0,2,1) if direction else matrix
        for width in ('four','two') if panel['rival'][0][0]>=0 else ('four',):
            view = scores
            if width=='two':
                allowed = (np.arange(4)==t[...,None]) | (np.arange(4)==r[...,None])
                view = np.where(allowed,scores,-np.inf)
            mask = view>=view.max(2,keepdims=True)-EPS
            weights = mask/mask.sum(2,keepdims=True)
            require(np.array_equal(raw[width+'_votes'][:,direction],weights),
                    'Stored votes differ from the key scores')
            field = ('passage','query')[direction]
            chosen = decodes[field][np.arange(n)[:,None],weights.argmax(2)]
            require(np.array_equal(chosen,raw[width+'_'+field]),
                    'The opened text differs from the selected original detail')


def add_projected_key(page,panel,n,split,name,description,*,fixed=None):
    """F283-style terminal projection. Supply fixed=(writer,decoded) for a shared reader.

    Otherwise this checks the trained reader's own qp and pp in its arm archive, which
    permits comparisons where learning also changes the summary writer and reader.
    """
    study = page['studies'][n]
    key = name+'-'+split
    file = more.archive(page,n,key+'.npz',study['raw'][key])
    if not file:
        return
    size = panel['n']
    label = f'F{n} · '+name
    with np.load(file,allow_pickle=False) as raw:
        matrix = raw['sim']
        require(matrix.shape==(size,4,4) and np.isfinite(matrix).all(),f'Malformed F{n} score matrix')
        if fixed is not None:
            writer,decoded = fixed
        else:
            writer = label
            decoded = dict(query=raw['qp'].reshape(size,4,16),passage=raw['pp'].reshape(size,4,64))
            panel['decodes'][writer] = dict(q=packet_ids(decoded['query'],(size,4,16)),
                                            p=packet_ids(decoded['passage'],(size,4,64)))
        readout_check(raw,matrix,panel,decoded)
        add_view(panel,label,matrix,study['views'][split][name]['key'],description,writer=writer)


def bridge_views(page,split,q,p,panel):
    """Learned maps share the original F276 Mean reader."""
    study = page['studies'][283]
    if 276 in page['studies']:
        require(study['references']==page['studies'][276]['views'],'F283 reference differs from F276')
    def artifact(name):
        key = name+'-'+split
        return more.archive(page,283,key+'.npz',study['raw'][key])
    original = artifact('Raw')
    if original is None:
        return
    with np.load(original,allow_pickle=False) as raw:
        decoded = dict(query=raw['qp'].reshape(q.shape),passage=raw['pp'].reshape(p.shape))
        packet = dict(q=packet_ids(decoded['query'],q.shape),p=packet_ids(decoded['passage'],p.shape))
        require(panel['decodes'].setdefault('Mean',packet)==packet,'F283 detail differs from F276')
        if 276 in page['studies']:
            require(study['views'][split]['Raw']['key']==study['references'][split]['Mean']['Root'],
                    'F283 raw key differs from Mean Root')
    definitions = {
        'Synopsis':'Learn one shared key by matching a passage to its supplied synopsis. This is direct supervision.',
        'Next':'Learn a shared key by matching a passage to its continuation. Search here still uses a synopsis.',
        'Shift':'Learn on the same passages and synopsis targets with the pairings shifted within each batch.',
    }
    for name,definition in definitions.items():
        description = definition+' Search uses centered cosine. The selected address opens its original Mean message.'
        add_projected_key(page,panel,283,split,name,description,fixed=('Mean',decoded))


LOADERS[283] = bridge_views


def training_pairs(page,bank):
    """Show only the reserved F281 panel. The NPZ stores both partitions in one array."""
    if bank is None or 281 not in page['studies']:
        return []
    path = more.archive(page,281,'pairs.npz',page['studies'][281]['raw'])
    if not path:
        return []
    picks = (0,4,8,12)
    rows = [dict(batch=b+1) for b in picks]
    with np.load(path,allow_pickle=False) as fields:
        for key,width in [('Passage',64),('Next',16),('Synopsis',16)]:
            token_ids = fields[key]
            require(token_ids.shape==(1040,256,width) and token_ids.dtype.kind in 'ui',
                    'Unexpected F281 record layout')
            for row,i in zip(rows,picks,strict=True):
                row[key] = ui.fragment(token_ids[i,0].tolist(),bank)['text']
    return rows


def collect(data=ui.DATA,batch=None,runs=None,pins=None,extras=None,required=(),
            examples=True,combined=False,through=283,depth=False,readers=False):
    """Validate cross-study references before exposing any model output to the reader."""
    through = ui.positive_id(through)
    require(through>=283,'Use --through for studies from F283 onward')
    later = {n:LATER.get(n,f'Study {n}') for n in range(284,through+1)}
    if depth:
        import subword_depth_guide as storage
        combined = True
        extras = {**storage.TITLES,**(extras or {})}
        pins = {**storage.PINS,**(pins or {})}
    if readers:
        import subword_reader_guide as adapted
        extras = {**adapted.TITLES,**(extras or {})}
        pins = {**adapted.PINS,**(pins or {})}
    add = {**more.TITLES,**more.LATER,**TITLES,**later,**(extras or {})}
    if combined:
        add = {**{n:title for n,title in LATER.items() if n<=through},**add}
    page = ui.collect(data,batch,runs=runs,extras=add,required=required,
                    pins={**PINS,**(pins or {})},examples=examples and combined,followups=combined)
    page['combined'] = combined
    bank = None
    if examples and 257 in page['studies']:
        path = page['evidence'][257]['path']
        bank = ui.vocabulary(path,ui.checked(path,page['evidence'][257]['sha'])[0][1])
        if bank is None:
            page['notices'].append('The verified piece table is missing. Story examples are unavailable.')
    examples_277 = []
    if 277 in page['studies']:
        examples_277 = more.gallery_examples(page['studies'][277]['arms'],'natural',('MSE','Shift','Contrast'))
    gallery = panels(page,bank)
    page['natural'] = dict(gallery=gallery,pairs=training_pairs(page,bank),adjacent=examples_277,
                           bank=[p.hex() for p in bank] if gallery or ((depth or readers) and bank) else [])
    if readers:
        page['readers'] = adapted.prepare(page,bank)
    if depth:
        page['depth'] = storage.prepare(page,bank)
    if not combined:
        visible = {257,263,270,273,*TITLES,*later,*(extras or {}),*(runs or {}),*(pins or {}),*required}
        page['evidence'] = {k:item for k,item in page['evidence'].items() if k in visible}
    return page


def interval(row):
    return ' – '.join(metric(x) for x in row['ci95'])


def columns(views):
    return [metric(views[s][kind]['estimate']) for s,kind in
            (('random','four'),('hard','four'),('hard','two'),('hard','exact_two'))]


def headline(page):
    studies = page['studies']
    if 276 not in studies or 278 not in studies:
        return ''
    test = studies[276]
    cards = [
        ('Story tokens read back',test['fidelity']['hard']['Mean']['passage']['token'],'Mean · 64-token passage'),
        ('Mean · Open',test['views']['hard']['Mean']['Open']['two']['estimate'],'Matched rival · 50% chance'),
        ('Character trigrams',studies[278]['lexical']['hard']['trigram']['two']['estimate'],
         'Matched rival · 50% chance'),
    ]
    if 283 in studies:
        cards.append(('Synopsis key',studies[283]['views']['hard']['Synopsis']['key']['two']['estimate'],
                      'Matched rival · 50% chance'))
    return '<div class="hero-numbers">'+''.join(
        f'<div><span>{label}</span><strong>{metric(value)}</strong><small>{note}</small></div>'
        for label,value,note in cards)+'</div>'


def introduction(page,links):
    menu = ''.join(f'<a href="#{e(k)}">{e(title)}</a>' for k,title in links)
    return f"""
    <header id="top"><div class="frame topbar">
      <div class="brand"><span class="seal" aria-hidden="true"><i></i><i></i></span>TinyStories</div>
      <div class="edition">Natural text · Open research panels</div>
    </div></header>
    <div class="hero"><div class="frame">
      <div class="kicker">Reading and searching</div>
      <h1>Which story fits?</h1>
      <p>Two stories about Lily can both mention hide and seek. Can a short description
      find its own story among them? Compare the text a model can recover with the story it chooses.</p>
      {headline(page)}
    </div></div>
    <nav class="frame" aria-label="Sections">{menu}</nav>"""


def lookup(page):
    data = page['natural']['gallery']
    items = ['''<p>Each synopsis is the first 16 subwords of a separate description.
         Each story excerpt is subwords 33–96. A match means both came from the same
         TinyStories record. Several excerpts may fit the description.</p>''']
    if page['combined'] or 'readers' in page:
        link = '<a href="#retention">What the reader kept ↓</a>' if 'readers' in page else ''
        items.append('<p class="jump"><a href="#scores">Full results ↓</a>'
                     '<a href="#training">Learning signals ↓</a><a href="#bridge">Trained search ↓</a>'+link+'</p>')
    if data:
        methods = list(data['hard']['views'])
        if PRIMARY in methods:
            methods.remove(PRIMARY)
            methods.insert(0,PRIMARY)
        controls = select('problem','Candidates',['Hard pair','Hard four','Random four'])
        controls += ui.chooser('episode',['1']).replace('>Example<','>Episode<')
        controls += select('direction','Direction',['Synopsis → story','Story → synopsis'])
        controls += select('source','Query',['1','2','3','4'])
        controls += select('search-method','Search method',methods)
        items.append(f"""
        <div class="controls live">{controls}</div>
        <div id="lookup-example" class="live" aria-live="polite"></div>
        <div id="lookup-comparison" class="live"></div>
        <p class="note">The highest score wins. A tie splits one vote.
        The green border identifies the correct record. The method only sees the texts or
        their representations. Compare scores within one method. Rounding is for display.</p>""")
        items.append('''<details><summary>How to read this example</summary>
         <p>The hard pair shares the same content stems with the query. Some pairs even tie
         on exact content words. “Hard four” keeps that rival and adds two alternatives.
         “Random four” uses a separate pool. All four stories share the hero, data source
         and length band.</p><p>A highlighted segment is the highest-scoring 16-token child.
         Open generates it from the root. Stored uses the actual child from the writer.
         A text readout always comes from the archived root. For Stored it is a separate
         diagnostic. Dashed underlines on a readout mark changes relative to its own source.</p>
         <p>When several addresses tie we show them all. F283 also saves one example read
         from the first tied address, while official scores keep the fractional votes.</p>
         <p>The example numbers follow the original report order. Both directions and every
         report episode are included. The panels exclude all pilots. Try hard episodes 5
         and 9 for examples with different levels of ambiguity.</p></details>''')
    else:
        items.append(ui.pending(278,'Story browsing needs the verified F257 piece table and F278 text and label archives.'))
    return section('lookup','Gallery · F278 and F276','Find the matching record', ''.join(items))


PANEL_HEAD = ['Method','Random four','Hard four','Hard pair','Exact-word pair']


def scores(page):
    studies = page['studies']
    parts = []
    if 276 in studies:
        d = studies[276]
        point = d['views']['hard']['Mean']['Open']['two']
        effect = d['gains']['Root']['two']
        delta = ' to '.join(ui.change(x) for x in effect['ci95'])
        parts.append(f'''<p>{ref(276)} Mean Open selected the right member of the hard pair
          <strong>{metric(point["estimate"])}</strong> of the time. Its 95% interval was {interval(point)}.
          Guessing gives 50%. The paired gain over comparing the root directly was
          {ui.change(effect["estimate"])} with a 95% interval of {delta}.</p>''')
        rows = []
        def add(writer,name,label):
            views = {s:d['views'][s][writer][name] for s in SPLITS}
            rows.append([e(label),*columns(views)])
        add('Mean','Open','Mean · Open')
        add('Mean','Root','Mean · Root')
        add('Mean','Stored','Mean · Stored')
        add('Mean','Unpacked','Mean · Unpacked')
        add('Mean','Rotated','Mean · Rotated')
        add('Mean','Text','Original · IDs')
        add('Dense','Hidden','Dense · Context')
        if 278 in studies:
            rows.append([LEXICAL,*columns({s:studies[278]['lexical'][s]['trigram'] for s in SPLITS})])
        if 283 in studies:
            rows.append(['F283 · Synopsis',*columns({s:studies[283]['views'][s]['Synopsis']['key'] for s in SPLITS})])
        parts.append(table('Both directions combined',PANEL_HEAD,rows,'followtable')+
            '''<p class="note">Four candidates give 25% chance. The matched pair gives 50%.
            The exact-word column restricts that pair test to 668 of the 1,024 decisions
            where even the overlap of content words ties. Intervals resample whole episodes.</p>''')
        other = []
        for w in ('Vector','Sign'):
            for k in ('Root','Open','Stored','Unpacked'):
                other.append([w+' · '+k,*columns({s:d['views'][s][w][k] for s in SPLITS})])
        parts.append('<details><summary>Other readers and the cost of each search</summary>'+
             table('F276 · Vector and Sign',PANEL_HEAD,other,'followtable')+
             '''<p>Each eight-token leaf becomes two vectors. A parent merges the two
             messages below it into another pair of vectors. The passage has eight leaves,
             four 16-token children, two 32-token parents and one 64-token root.
             Mean and Vector store 1,024 bytes per passage root. Sign uses 64 bytes.
             Every query still needs 1,024 bytes. Root compares the two messages directly.
             Open expands the passage twice, taking the best of four predicted children.
             Stored keeps the four real 16-token messages at 4,096 bytes per passage.
             Rotated sends each Open match to the next address. Unpacked compares weighted
             token counts after decoding. Original uses the same inverse square-root weighting
             before any compression. Dense uses mean contextual states.
             A 64-token source costs 128 bytes as 16-bit IDs.</p></details>''')
        rows = []
        for w in ROOTS:
            arm = d['fidelity']['hard'][w]
            rows.append([w,*[metric(arm[k][m]) for k in ('query','passage') for m in ('token','exact')]])
        parts.append('<h3>How much of the text could each reader recover?</h3>'+
                     table('F276 · Hard episodes only',['Reader','Query tokens','Full query','Story tokens','Full story excerpt'],
                           rows,'followtable')+
                     '''<p class="note">These readouts use the correct saved address. Finding that address is
                     a separate test. One wrong subword costs the entire 16- or 64-token exact match.</p>''')
    else:
        parts.append(ui.pending(276,'No verified root search results in this snapshot.'))
    return section('scores','Comparison · F276','Reading the words and finding the story',''.join(parts))


def benchmark(page):
    studies = page['studies']
    parts = []
    for n in (275,278):
        if n not in studies:
            parts.append(ui.pending(n,'The source panel is awaiting verification.'))
            continue
        d = studies[n]
        count = d['counts']
        caption = ('The original three story files fell short of the 64 required hard episodes.'
                   if n==275 else 'The six-shard pool qualified for the search comparison.')
        parts.append(f'<p>{ref(n)} {caption} It supplied {count["hard"]} hard episodes and '
                     f'{count["random"]} random episodes after reserving the pilots.</p>')
    if 278 in studies:
        d = studies[278]
        rows = []
        for k,label in [('stem_count','Shared stems'),('content_count','Content words'),('word','Word overlap'),
                        ('weighted_id','ID overlap · log weights'),('trigram',LEXICAL)]:
            rows.append([label,*columns({s:d['lexical'][s][k] for s in SPLITS})])
        parts.append(table('F278 · Text alone',PANEL_HEAD,rows,'followtable')+
                 '''<p class="note">The character rule divides the number of three-character strings in
                 both fragments by the number found in either. Spaces and punctuation count.
                 F278 weights token counts by log inverse frequency, a different rule from F276.</p>''')
    if 275 in studies and 278 in studies:
        parts.append(f'''<p class="note">The two panels share {studies[278]["support"]["shared_F275"]} stories including pilots.
                   F275 supplied the initial benchmark check. Only F278 enters the model comparisons.</p>''')
    return section('benchmark','Sampling · F275 and F278','Why match a close rival?', ''.join(parts))


def training(page):
    parts = []
    studies = page['studies']
    if 277 in studies:
        d = studies[277]
        info = d['temporal']['arms']
        main = d['arms']['Contrast']['natural']['full']['intact']
        parts.append(f'''<p>{ref(277)} Contrast found the true next fragment in
         <strong>{metric(info["Contrast"]["accuracy"])}</strong> of four-way choices.
         Using that same key to find a related animal in a different story gave
         <strong>{metric(main["estimate"])}</strong>. Both tasks give 25% for guessing.</p>''')
        rows = []
        for name in ('Raw','MSE','Shift','Contrast'):
            v = d['arms'][name]
            x = v['spread']['report']
            rows.append([name,metric(info[name]['accuracy']),metric(info[name]['disjoint']),
                         metric(v['natural']['full']['intact']['estimate']),
                         f'{x["variance"]:.6f}',f'{x["rank"]:.1f}'])
        parts.append(table('F277 · 8,192 pairs and 512 animal searches',
                     ['Key','Next','No shared ID','Animal','Variance','Effective dimensions'],rows,'followtable')+
                   f'''<p class="note">Each message covers eight subwords. Raw copies it. MSE is
                  the {ref(273)} forecast trained with squared error. Contrast learns which pair belongs together.
                  Shift rotates targets during contrastive training. The no-shared-ID column uses 2,950 pairs.
                  All four maps produced 8,113 distinct packets. Shift still had almost no variation
                  before centering. The task and scoring rule changed together.</p>''')
        cases = page['natural']['adjacent']
        if cases:
            parts.append('<details><summary>What did these keys retrieve?</summary>'
                         '<p>The target here is a word family, such as cat and kitten. '
                         'These are the four archived animal queries from the separate open test.</p>'
                         '<div class="controls live">'+select('animal-case','Story gallery',
                            [f'Line {x["line"]} · {x["side"]}' for x in cases])+'</div>'
                         '<div class="live" id="animal-results" aria-live="polite"></div></details>')
    else:
        parts.append(ui.pending(277,'The contrastive comparison is pending.'))
    return section('training','Learning · F277','Does predicting the next phrase help with meaning?', ''.join(parts))


def bridge(page):
    studies = page['studies']
    parts = []
    if 281 in studies:
        d = studies[281]
        parts.append(f'''<p>{ref(281)} Each passage has two partners.
          <strong>Next</strong> is the actual continuation. <strong>Synopsis</strong> starts a separate
          description of the same story. Each has 16 subwords. A batch shares its opening name.
          The study reserved 4,096 examples and set aside 262,144 for fitting.</p>''')
        if page['natural']['pairs']:
            items = [f'Batch {row["batch"]} · first row' for row in page['natural']['pairs']]
            parts.append('<div class="controls live">'+select('matched-row','Reserved record',items)+'</div>'
                         '<div class="live" id="matched-pair" aria-live="polite"></div>'
                         '<p class="note">These are fixed examples from the first sixteen reserved batches. '
                         'A cut can fall inside a word. The open F278 search gallery uses different records.</p>')
        a = d['lexical']
        parts.append(f'''<p>Comparing token counts in groups of four gave
          {metric(a["Synopsis"]["estimate"])} for Synopsis and {metric(a["Next"]["estimate"])}
          for Next on the reserved data. F281 trained no predictor.</p>''')
    else:
        parts.append(ui.pending(281,'The paired training data are not available in this snapshot.'))
    if 283 not in studies:
        parts.append(ui.pending(283,'The learned key comparison will appear after verification.'))
    else:
        d = studies[283]
        rows = []
        for name in ('Raw','Shift','Next','Synopsis'):
            panels = {s:d['views'][s][name]['key'] for s in SPLITS}
            joint = d['views']['hard'][name]['detail']['two']['joint']
            rows.append([name,*columns(panels),metric(joint['estimate'])])
        parts.append('<h3>Which key retrieves the original story?</h3>'+
                     f'''<p>{ref(283)} Raw compares the two frozen Mean messages. Next learns
                     from continuations. Synopsis learns from the supplied descriptions. Shift
                     receives the same descriptions reassigned within each batch. Each learned key
                     costs 1,024 extra bytes if cached. Only the chosen address reaches the original reader.</p>'''+
                     table('F283 · F278 open galleries',[*PANEL_HEAD,'Pair found + exact'],rows,'followtable')+
                     '<p class="note">The final column requires both the correct address and a perfect '
                     'read of the target in the hard pair. A tie splits credit. Both directions count.</p>')
        point = d['views']['hard']['Synopsis']['key']['two']
        effect = d['paired']['hard']['Synopsis']['lexical']['trigram']['two']
        diff = ' to '.join(ui.change(x) for x in effect['ci95'])
        verdict = 'passed' if d['decision']=='success' else 'did not pass'
        parts.append(f'''<p class="callout">The primary Synopsis comparison {verdict}.
           Hard-pair retrieval reached {metric(point["estimate"])} with a 95% interval of
           {interval(point)}. The paired difference from character trigrams was
           {ui.change(effect["estimate"])} with a 95% interval of {diff}.</p>
           <p class="note">A pass required over 60% correct, each direction above 50% and positive
           paired lower bounds over both Mean Root and character trigrams. These checks
           concern source-record matching on the open panels.</p>''')
        rows = []
        for name in ('Raw','Shift','Next','Synopsis'):
            held = d['held'][name]
            probe = d['views']['hard'][name]['key']['two']
            rows.append([name,metric(held['Next']['estimate']),metric(held['Synopsis']['estimate']),
                         metric(probe['forward']),metric(probe['backward'])])
        parts.append('<details><summary>How did the same keys do on the reserved examples?</summary>'+
            table('F281 reserved groups and F278 matched rival',
                  ['Key','Reserved next','Reserved synopsis','Pair → story','Pair → synopsis'],rows,'followtable')+
            '<p>The two reserved views have four alternatives and use uncentered cosine. '
            'The pair columns have two alternatives and use centered cosine. '
            'Success in one setting does not guarantee success in the other.</p></details>')
    return section('bridge','Matched training · F281 and F283','One passage, two ways to train a key',''.join(parts))


STYLE = r"""
.natural-only nav.frame{grid-template-columns:repeat(4,minmax(0,1fr))}
.natural-combined nav.frame{grid-template-columns:repeat(7,minmax(0,1fr))}
.natural-only #scores,.natural-only #training{border-bottom:0}
.natural-only #scores+#benchmark,.natural-only #training+#bridge{padding-top:.6rem}
#lookup .controls{gap:.7rem .85rem}
#lookup .note{max-width:96ch}
#episode{min-width:4.9rem}
#lookup-example,#lookup-comparison{scroll-margin-top:.9rem}
.natural-query,.natural-candidate,.search-status,.training-fragment{border:1px solid var(--line);
   padding:1.05rem 1.15rem;border-radius:.66rem;overflow-wrap:anywhere;background:var(--paper)}
.natural-query{background:var(--deep);border-color:var(--deep);color:var(--paper)}
.lookup-label,.natural-title{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.35rem 1rem;
  font-size:.9rem;font-weight:680}
.natural-query .lookup-label{color:#a6e8d7}
.lookup-grid{margin-top:.7rem;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:.7rem;align-items:start}
.lookup-grid details{margin-top:.9rem;padding:.4rem 0 0}
.lookup-grid summary{font-size:.88rem}
.natural-title{font-size:.9rem;min-height:1.7rem}
.natural-title strong{font-size:1.1rem}
.natural-title span{font-weight:650}
.natural-title code{font-size:.91rem}
.natural-text{font:1.22rem/1.45 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere;margin:.4rem 0 .1rem}
.natural-text .change{color:var(--rust);text-decoration:underline dashed .085em;text-underline-offset:.17em;background-color:#fae8dc}
.natural-text mark{background:#fff1a8;color:#243e53;border-radius:.14rem}
.natural-query .natural-text{font-size:1.39rem}
.natural-query .natural-text.long{font-size:1.22rem}
.natural-candidate.target{border:2px solid var(--sea)}
.natural-candidate.target .natural-title{color:var(--sea)}
.natural-candidate.chosen.target{background:#f0fbf6}
.natural-candidate.chosen:not(.target){border:2px solid #bd715c}
.natural-candidate.chosen:not(.target) .natural-title{color:var(--rust)}
.natural-candidate .child-note,.natural-candidate small,.decoded-head{display:block;
   font-size:.83rem;color:var(--sub);margin:.5rem 0 .2rem}
.natural-candidate .child-note{background:#fff8d9;color:#5a4d26;padding:.25rem .48rem;border-radius:.3rem}
.natural-candidate .reverse{font:.96rem/1.4 var(--serif);display:block}
.natural-candidate .decoded{margin-top:.8rem;border-top:1px solid var(--line);padding-top:.55rem}
.decoded-head{font-weight:660;margin:.15rem 0}
.natural-candidate details summary.decoded-head{display:list-item;color:var(--sea)}
.natural-candidate .decoded .natural-text{font-size:1.12rem}
.search-status{margin-top:.7rem;background:var(--mist);border:none}
.search-status strong,.search-status span{display:block}
.search-status .lookup-label{color:var(--sea)}
.search-status small{margin-top:.2rem;display:block;line-height:1.5;font-size:.87rem;color:#3f5759}
.search-status.incorrect{background:var(--sand)}
.search-status.incorrect .lookup-label{color:var(--rust)}
.search-status.split{background:var(--sky)}
.search-status.split .lookup-label{color:var(--blue)}
.method-list{display:grid;grid-template-columns:repeat(auto-fit,minmax(13.7rem,1fr));gap:.54rem}
.method-list button{border-color:#afc5c0;display:flex;flex-direction:column;align-items:start;
    justify-content:space-between;gap:.27rem;width:100%;height:auto;text-align:left;
    font:550 .9rem/1.4 var(--sans);padding:.75rem .81rem}
.method-list button span{display:flex;width:100%;justify-content:space-between;align-items:center;gap:.35rem}
.method-list button .muted{font-size:.8rem}
.method-list button[aria-pressed=true]{border:2px solid var(--sea);background:var(--mist)}
.training-fragment{margin-top:.55rem}
.training-fragment small{font-size:.85rem;color:var(--sub)}
#matched-pair .lookup-grid,#animal-results .lookup-grid{align-items:stretch}
#animal-results .training-fragment{margin-top:0}
#lookup-comparison .note{margin-top:.3rem}
.natural-only .hero-numbers{grid-template-columns:repeat(auto-fit,minmax(min(11.6rem,100%),1fr))}
@media(max-width:900px){
 .natural-combined nav.frame{grid-template-columns:repeat(4,minmax(0,1fr))}
 html:has(.natural-combined){scroll-padding-top:6.75rem}
 .natural-only .hero-numbers{grid-template-columns:repeat(2,minmax(0,1fr))}
 .natural-query,.natural-candidate,.search-status,.training-fragment{padding:.85rem .9rem}
}
@media(max-width:710px){
 .lookup-grid{grid-template-columns:minmax(0,1fr)}
 .natural-only nav.frame{grid-template-columns:repeat(2,minmax(0,1fr))}
 .natural-text,.natural-query .natural-text.long{font-size:1.15rem}
 .natural-query .natural-text{font-size:1.25rem}
 .natural-combined nav.frame a{font-size:.8rem}
 .natural-combined .records li{scroll-margin-top:1rem}
 html:has(.natural-combined){scroll-padding-top:6rem}
 #lookup .controls{gap:.45rem}
 #lookup .bookmark{padding:.3rem .1rem}
 .method-list{grid-template-columns:repeat(2,minmax(0,1fr))}
 .method-list button{padding:.55rem .6rem;font-size:.85rem}
 .method-list button span{flex-wrap:wrap}
 .method-list button .muted{font-size:.77rem}
}
@media(max-width:410px){
 .natural-combined nav.frame a{font-size:.77rem}
 .method-list{grid-template-columns:1fr}
 .method-list button{flex-direction:row;justify-content:space-between;align-items:center}
 .method-list button span{display:inline}
 .method-list button .muted{max-width:46%;text-align:right}
 .method-list button strong{display:block}
 .natural-title{gap:.3rem .48rem}
 .natural-title span{font-size:.84rem}
 .natural-title code{font-size:.81rem}
 #episode{min-width:4.25rem}
}
"""


SCRIPT = r"""
 const nat=data.natural, frozen=new Map();
 function stored(b64) {
   if (!frozen.has(b64)) {
     const bytes=Uint8Array.from(atob(b64),c=>c.charCodeAt(0));
     frozen.set(b64,new DataView(bytes.buffer));
   }
   return frozen.get(b64);
 }
 const dictionary=nat.bank.map(hex=>Uint8Array.from(hex.match(/../g),x=>parseInt(x,16)));
 const decodeText=new TextDecoder();
 function decodeIDs(ids) {
   return decodeText.decode(Uint8Array.from(ids.flatMap(id=>Array.from(dictionary[id]))));
 }
 function fragmentAt(panel,kind,g,row) {
   const width=kind==='q'?16:64, bytes=stored(panel[kind]), base=(4*g+row)*width;
   return Array.from({length:width},(_,i)=>bytes.getUint16((base+i)*2,true));
 }
 function storyText(ids,expected=null,part=null) {
   const shell=el('div',undefined,'natural-text'+(ids.length===64?' long':''));
   let start=0;
   while(start<ids.length) {
     const bad=expected&&expected[start]!==ids[start];
     let end=start+1;
     while(end<ids.length &&
           (!expected || (expected[end]!==ids[end])===bad) &&
           (part==null||Math.floor(end/16)===Math.floor(start/16))) end++;
     const mark=part!=null && Math.floor(start/16)===part;
     const text=el(mark?'mark':'span',decodeIDs(ids.slice(start,end)),bad?'change':'');
     text.title='Subwords '+(start+1)+'–'+end+(bad?' · altered':'');
     shell.append(text);
     start=end;
   }
   if(shell.textContent!==decodeIDs(ids)) {
     shell.textContent=decodeIDs(ids);
     shell.title='A UTF-8 character crosses the boundary. The full text is shown without highlights.';
   }
   return shell;
 }
 function closest(panel,key,g,index,reverse,choices) {
   const scores=stored(key.scores);
   const candidates=choices.map(id=>{
     const k=16*g+(reverse?4*id+index:4*index+id);
     return {id,cos:scores.getFloat64(8*k,true),part:key.child?stored(key.child).getUint8(k):null};
   });
   const high=Math.max(...candidates.map(x=>x.cos));
   return {candidates,nearest:candidates.filter(x=>x.cos>=high-1e-9).map(x=>x.id)};
 }
 function decodedCard(chosen,key,read,source) {
   const hits=read.reduce((n,id,i)=>n+Number(id===source[i]),0);
   const node=el(chosen?'div':'details',undefined,'decoded');
   const role=chosen && !key.childOnly?'Opened text':'Root readout';
   const label=role+' · '+key.writer+' · '+hits+' / '+read.length+' correct';
   node.append(el(chosen?'div':'summary',label,'decoded-head'));
   node.append(storyText(read,source));
   return node;
 }
 function naturalExample() {
   const mode=active('problem'), split=mode===2?'random':'hard', reverse=Boolean(active('direction'));
   const panel=nat.gallery[split], g=active('episode'), index=active('source');
   const method=$('search-method').options[active('search-method')].textContent;
   const key=panel.views[method], pair=mode===0;
   const truth=panel.truth[g], rival=panel.rival[g];
   const target=reverse?truth.indexOf(index):truth[index], query=reverse?target:index;
   const options=pair?[target,reverse?rival.indexOf(index):rival[index]].sort((a,b)=>a-b):[0,1,2,3];
   const kind=reverse?'p':'q', answer=reverse?'q':'p';
   const labels=reverse?['1','2','3','4']:['A','B','C','D'];
   const position=reverse?'ABCD'[index]:String(index+1);
   const source=fragmentAt(panel,kind,g,index), holder=$('lookup-example');
   const {nearest,candidates}=closest(panel,key,g,index,reverse,options);
   const result=nearest.includes(target), tied=nearest.length>1, verdict=tied?'split':result?'':'incorrect';
   const chosenLabel=nearest.map(j=>labels[j]).join(' + ');
   const request=el('div',undefined,'natural-query');
   const title=el('div',undefined,'lookup-label');
   const current=reverse?'Story ':'Synopsis ';
   title.append(el('span',current+position+' · '+source.length+' subwords'),
                el('span','Episode '+(g+1)+' · '+(pair?'Matched pair':split==='hard'?'Hard four':'Random four')));
   request.append(title,storyText(source));
   const status=el('div',undefined,'search-status '+verdict);
   const line=el('div',undefined,'lookup-label');
   const decision=tied?' tied '+chosenLabel: ' chose '+chosenLabel;
   line.append(el('strong',method+decision+' · Correct record '+labels[target]),
       el('span','Panel '+key.stats[pair?'two':'four']+' correct'));
   status.append(line,el('small',key.about));
   if(key.frozen && data.readers && data.readers.cases[key.writer]){
     const swap=el('a','Compare the original and updated readers ↓');
     swap.href='#retention?'+new URLSearchParams({model:key.writer,packet:'This passage'});
     status.append(swap);
   }
   if(tied)status.append(el('small',result?'The source earns 1/'+nearest.length+' of a vote.':'The tied entries exclude the source.'));
   if(pair) {
     const actual=panel.stems[g][query].join(', ');
     status.append(el('small','Shared stems · '+actual+(panel.exact[g][query]?' · Exact-word overlap also ties.':'')));
   }
   const grid=el('div',undefined,'lookup-grid');
   for(const {id,cos,part} of candidates) {
     const correct=id===target, chosen=nearest.includes(id);
     const title=el('div',undefined,'natural-title');
     title.append(el('strong',labels[id]));
     const flags=[];
     if(chosen)flags.push(tied?'Tied':'Nearest');
     if(correct)flags.push('Correct record');
     title.append(el('span',flags.join(' · ')),el('code',cos.toFixed(5)));
     const card=el('article',undefined,'natural-candidate'+(correct?' target':'')+(chosen?' chosen':''));
     const original=fragmentAt(panel,answer,g,id);
     card.append(title,storyText(original,null,reverse?null:part));
     if (part!=null) {
       const detail=el('span','Closest child · passage positions '+(part*16+1)+'–'+(part*16+16),'child-note');
       if(reverse)detail.append(el('span','“'+decodeIDs(source.slice(part*16,part*16+16)).trim()+'”','reverse'));
       card.append(detail);
     }
     if(key.writer) {
       const output=fragmentAt(panel.decodes[key.writer],answer,g,id);
       card.append(decodedCard(chosen,key,output,original));
       if(chosen && key.frozen && panel.decodes.Mean) {
         const fixed=fragmentAt(panel.decodes.Mean,answer,g,id);
         card.append(decodedCard(false,{writer:'Frozen Mean'},fixed,original));
       }
     }
     grid.append(card);
   }
   holder.replaceChildren(request,status,grid);
   const links=el('div',undefined,'method-list');
   const include=['Character trigrams','Original · IDs','Dense · Context','Mean · Root','Mean · Open',
                  'Mean · Stored','Mean · Unpacked','Sign · Open','F283 · Synopsis','F283 · Next','F283 · Shift',method];
   if(data.readers)include.splice(-1,0,...data.readers.keys);
   for(const label of new Set(include)) {
     const alternative=panel.views[label];
     if (!alternative)continue;
     const ranked=closest(panel,alternative,g,index,reverse,options).nearest;
     const button=el('button');
     button.type='button';
     button.setAttribute('aria-pressed',String(label===method));
     const description=el('span');
     description.append(el('strong',label));
     const got=ranked.map(j=>labels[j]).join(' + ');
     const hit=ranked.includes(target);
     description.append(el('b',got,hit?'correct':'error'));
     button.append(description,el('span',(ranked.length>1?'Tied':hit?'Matched':'Missed')+' · Panel '+
                           alternative.stats[pair?'two':'four'],'muted'));
     button.addEventListener('click',()=>{
       const control=$('search-method');
       Array.from(control.options).find(option=>option.textContent===label).selected=true;
       control.dispatchEvent(new Event('change'));
       holder.scrollIntoView({block:'start'});
     });
     links.append(button);
   }
   const compare=$('lookup-comparison');
   compare.replaceChildren(el('h3','What would another method choose?'),
      el('p','Select a method to inspect its scores and any available readout. Each percentage covers both directions on this panel.','note'),links);
 }
 function fillSelector(name,choices,selected=0) {
   const menu=$(name);
   menu.replaceChildren();
   choices.forEach((value,i)=>{
     const option=el('option',value);
     option.value=String(i);
     menu.append(option);
   });
   menu.options[Math.min(selected,choices.length-1)].selected=true;
 }
 function updatePanel() {
   const panel=nat.gallery[active('problem')===2?'random':'hard'];
   const g=active('episode'), selected=$('search-method').options[active('search-method')].textContent;
   const labels=Object.keys(panel.views);
   if(data.readers)for(const preferred of [...data.readers.keys].reverse()) {
     const index=labels.indexOf(preferred);
     if(index>=0)labels.unshift(labels.splice(index,1)[0]);
   }
   for(const favorite of ['Mean · Root','Character trigrams','F283 · Synopsis','Mean · Open']) {
     const first=labels.indexOf(favorite);
     if(first>=0)labels.unshift(labels.splice(first,1)[0]);
   }
   fillSelector('search-method',labels,Math.max(0,labels.indexOf(selected)));
   fillSelector('episode',Array.from({length:panel.n},(_,i)=>String(i+1)),g<panel.n?g:0);
   naturalExample();
 }
 function switchDirection() {
   fillSelector('source',active('direction')?['A','B','C','D']:['1','2','3','4'],active('source'));
   naturalExample();
 }
 function passageView(title,content,primary=false) {
   const card=el('div',undefined,primary?'natural-query':'training-fragment');
   card.append(el('div',title,'lookup-label'),el('div',content.trim(),'natural-text'));
   return card;
 }
 function reservedPair() {
   const record=nat.pairs[active('matched-row')];
   const cards=el('div',undefined,'lookup-grid');
   cards.append(passageView('Next · 16 subwords',record.Next),passageView('Synopsis · 16 subwords',record.Synopsis));
   $('matched-pair').replaceChildren(passageView('Passage · 64 subwords',record.Passage,true),cards);
 }
 function adjacencies() {
   const row=nat.adjacent[active('animal-case')], grid=el('div',undefined,'lookup-grid');
   grid.append(passageView('Target family',row.candidates[row.correct]));
   for(const [k,entry] of Object.entries(row.methods)) {
     const result=entry.nearest.length>1?'Tie':entry.nearest.includes(row.correct)?'Matched':'Missed';
     const value=entry.nearest.map(i=>entry.decodes[i].trim()).join(' / ');
     grid.append(passageView(k+' · '+result,value));
   }
   $('animal-results').replaceChildren(passageView('Animal query',row.query,true),grid);
 }
 listen(['problem'],updatePanel);
 listen(['direction'],switchDirection);
 listen(['episode','source','search-method'],naturalExample);
 listen(['matched-row'],reservedPair);
 listen(['animal-case'],adjacencies);
 bookmark('lookup',{panel:'problem',episode:'episode',direction:'direction',query:'source',method:'search-method'});
"""


def chapter(name,content):
    return f'<div class="chapter" data-chapter="{name}">{content}</div>'


def html(page,base):
    """Render as a standalone field guide or add one tab to the previous six chapters."""
    payload = dict(examples=page['examples'],blocks=page['blocks'],roles=[],natural=page['natural'],
                   more=page.get('followups',{}))
    extra = ''.join(render(page) for n,render in CHAPTERS.items() if n in page['studies'])
    readings = {**(more.READINGS if page['combined'] else {}),**READINGS}
    widgets,styles = SCRIPT,STYLE
    if 'readers' in page:
        import subword_reader_guide as adapted
        payload['readers'] = page['readers']
        readings.update(adapted.READINGS)
        widgets += '\n'+adapted.SCRIPT
        styles += '\n'+adapted.STYLE
        extra += adapted.render(page)
    if 'depth' in page:
        import subword_depth_guide as storage
        payload['depth'] = page['depth']
        readings.update(storage.READINGS)
        widgets += '\n'+storage.SCRIPT
        styles += '\n'+storage.STYLE
    if page['combined']:
        payload['roles'] = [x['examples'] for x in page['roles']]
        links,main = more.chapters(page,base)
        original = ui.evidence(page,base,more.READINGS)
        require(main.count(original)==1,'Shared evidence chapter changed')
        main = main.replace(original,ui.evidence(page,base,readings),1)
        links.insert(-1,('lookup','Stories'))
        main += chapter('lookup',lookup(page)+scores(page)+benchmark(page)+training(page)+bridge(page)+extra)
        css = 'natural-combined'
        if 'depth' in page:
            css += ' has-depth'
            links.insert(-1,('storage','Storage'))
            main += chapter('storage',storage.render(page))
        header = ui.hero(page,links)
    else:
        links = [('lookup','Find a story'),('scores','Scores'),('training','Learning'),('evidence','Evidence')]
        header = introduction(page,links)
        main = (chapter('lookup',lookup(page))+
                chapter('scores',scores(page)+benchmark(page))+
                chapter('training',training(page)+bridge(page)+extra)+
                chapter('evidence',ui.evidence(page,base,readings)+ui.additions(page)))
        css = 'natural-only'
    # Keep the navigation and bookmark machinery identical to the main guide.
    mark = ' const pages=Array.from('
    require(more.SCRIPT.count(mark)==1 and ui.SCRIPT.count('/* Follow-up widgets */')==1,
            'Shared navigation hook changed')
    script = ui.SCRIPT.replace('/* Follow-up widgets */',more.SCRIPT.replace(mark,widgets+'\n'+mark))
    encoded = json.dumps(payload,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · Reading and searching</title>
<style>{ui.STYLE}{more.STYLE}{styles}</style><noscript><style>.live{{display:none!important}}</style></noscript></head>
<body class="{css}"><a class="skip" href="#main">Skip to results</a>{header}
<main class="frame" id="main">
<noscript>Enable JavaScript to switch story examples. The summary tables remain available below.</noscript>
{main}
</main><footer class="frame"><a href="#top">Back to the start ↑</a></footer>
<script id="payload" type="application/json">{encoded}</script><script>{script}</script>
</body></html>
"""


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--data',type=Path,default=ui.DATA,help='Published root or llm-fundamentals folder')
    mode.add_argument('--batch',type=Path,help='Read only staged study folders')
    parser.add_argument('--combined',action='store_true',help='Include F257–F274 and the new Stories chapter')
    parser.add_argument('--depth',action='store_true',help='Add Storage to the combined guide (F279, F280, F282 and F287)')
    parser.add_argument('--readers',action='store_true',help='Include F284 and F289 adapted readers in Stories')
    parser.add_argument('--through',default=283,type=ui.positive_id,metavar='N',help='List later studies through N')
    parser.add_argument('--extra',action='append',default=[],metavar='N=TITLE',help='Add or rename a study')
    parser.add_argument('--run',action='append',default=[],metavar='N=DIR',help='Override one results folder')
    parser.add_argument('--pin',action='append',default=[],metavar='N=SHA256',help='Trusted result digest')
    parser.add_argument('--require',action='append',type=ui.positive_id,default=[],metavar='N',
                        help='Fail on a missing study')
    parser.add_argument('--no-examples',action='store_true',help='Skip all NPZ and byte-table reads')
    parser.add_argument('-o','--out',type=Path,help='HTML destination. Defaults to standard output')
    args = parser.parse_args(argv)
    path = args.out.expanduser() if args.out else None
    try:
        pins = ui.assignments(args.pin)
        require(all(re.fullmatch('[a-f0-9]{64}',v) for v in pins.values()),'Invalid SHA-256 pin')
        page = collect(args.data,args.batch,runs=ui.assignments(args.run),pins=pins,extras=ui.assignments(args.extra),
                       required=args.require,examples=not args.no_examples,combined=args.combined,through=args.through,
                       depth=args.depth,readers=args.readers)
        output = html(page,path.parent if path else Path.cwd())
        if path:
            require(path.suffix.lower() in ('.html','.htm'),'Use an HTML output path')
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(output,encoding='utf-8')
        else:
            print(output)
    except (OSError,KeyError,ValueError) as exc:
        parser.error(str(exc))


if __name__=='__main__':
    main()
