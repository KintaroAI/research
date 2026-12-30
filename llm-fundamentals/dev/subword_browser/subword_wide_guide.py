"""Build an offline companion to F310, using its three published JSON files.

    python -B subword_wide_guide.py --data ~/data/research --pin SHA256 -o wide.html
    python -B subword_wide_guide.py --batch /tmp/subtree-1230 --pin SHA256 -o wide.html

Pass the reviewed F310 verified.json SHA-256 and place beside index.html and reports.html.
Python and NumPy only. No tokenizer, checkpoints, model calls or raw arrays.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import re
import sys

import numpy as np


LABELS = ['Vehicles','Clothing','Instruments','Furniture','Prepared food','Weather','Family','Tableware']
GROUPS = [s.split() for s in (
    'car truck train boat','hat coat dress shirt','piano guitar violin drum','chair table bed couch',
    'bread cake sandwich pizza','rain snow wind storm','brother sister mommy grandma','spoon bowl fork knife')]
MARKER = re.compile(r' (?P<word>'+'|'.join(w for words in GROUPS for w in words)+r')\b')
READERS = ('Adjacent','Protected','Next','Synopsis','Both','Rotate','Mean')
ROOTS = tuple(k+'Root' for k in READERS if k!='Mean')
OTHER = ('Input','Hidden','Trigram','Frequency')
ALL = READERS+ROOTS+OTHER
VIEWS = ('intact','neutral','rotated','fixed')
RECOVERY = ('marker','exact','token','marker_return','joint','uniform','donor')
DESC = {
    'Adjacent':'F299 · Match a passage with the next 16 subwords in a raw stream of stories.',
    'Protected':'F299 · Adjacent plus practice reading both initial and current summary formats.',
    'Next':'F284 · Match passages with continuations in a selected story collection.',
    'Synopsis':'F284 · Match passages with their supplied summaries.',
    'Both':'F289 · Synopsis plus practice reading both initial and current summary formats.',
    'Rotate':'F299 · Same training text as Adjacent, with deliberately mismatched partners.',
    'Mean':'F263 · Original tree trained to reconstruct text. Search uses the root itself.',
    'Input':'F258 · Average the input embeddings from a language model.',
    'Hidden':'F258 · Average contextual representations from the language model.',
    'Trigram':'Overlap of character triples between the lowercased texts, divided by their union.',
    'Frequency':'Choose a marker with a similar log training count. This control receives the marked position.',
}
BASE = Path.home()/'data/research'
CHANCE = 1/8


def require(ok,msg):
    if not ok:
        raise ValueError(msg)


def close(x,y,label):
    a,b = np.asarray(x),np.asarray(y)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a,b,rtol=0,atol=1e-11),'Inconsistent '+label)


def load(path,pin=None):
    raw = path.read_bytes()
    require(pin is None or sha256(raw).hexdigest()==pin,'Digest mismatch for '+str(path))
    return json.loads(raw)


@lru_cache(maxsize=1)
def draws():
    rng = np.random.default_rng(3101)
    return np.column_stack([rng.choice(np.arange(j,48,2),size=(5000,24)) for j in range(2)])


def interval(r,name,diff=False):
    x = np.array(r['episodes'],dtype=float)
    require(x.shape==(48,) and np.isfinite(x).all() and np.all(x>=(-1 if diff else 0)) and np.all(x<=1),
            'Bad gallery scores for '+name)
    close(x.mean(),r['estimate'],name+' mean')
    close(np.percentile(x[draws()].mean(1),[2.5,97.5]),r['ci95'],name+' interval')
    return x


def verify_scores(report):
    """Recheck displayed estimates, fractional confusion, paired tests and the decision."""
    views,paired = report['views'],report['paired']
    require(set(views)==set(ALL),'Unexpected F310 method list')
    for k,v in views.items():
        fields = VIEWS+(RECOVERY if k not in OTHER else ())
        x = {f:interval(v[f],k+' '+f) for f in fields}
        square = np.asarray(v['confusion'])
        require(square.shape==(8,8) and (square>=0).all(),'Incorrect matrix for '+k)
        close(square.sum(1),np.ones(8),k+' row totals')
        close(square.diagonal(),v['families'],k+' group scores')
        close(square.trace()/8,v['intact']['estimate'],k+' confusion total')
        require(len(v['directions'])==2 and all(0<=n<=1 for n in v['directions']),'Bad directions')
        close(np.mean(v['directions']),v['intact']['estimate'],k+' directions')
        require(isinstance(v['ties'],int) and 0<=v['ties']<=768,'Invalid tie count')
        if k not in OTHER:
            close(x['uniform'],x['exact']/8,k+' uniform control')
            for a,b in [('joint','marker_return'),('joint','exact'),('marker_return','intact'),
                        ('marker_return','marker'),('exact','token'),('exact','marker')]:
                require((x[a]<=x[b]+1e-12).all(),k+' inconsistent recovery rates')
            if k in ROOTS:
                base = views[k.removesuffix('Root')]
                for f in ('marker','exact','token','donor'):
                    close(x[f],base[f]['episodes'],k+' direct read')
    checks = {}
    for k in ('Protected','Adjacent'):
        v,table = views[k],paired[k]
        for name in ('neutral','Rotate','Mean','Trigram'):
            dest = v['neutral'] if name=='neutral' else views[name]['intact']
            observed = interval(table[name],k+' vs '+name,True)
            close(observed,np.subtract(v['intact']['episodes'],dest['episodes']),k+' vs '+name)
        checks[k] = bool(v['intact']['estimate']>=.25 and v['intact']['ci95'][0]>CHANCE
                         and min(v['directions'])>CHANCE and sum(z>CHANCE for z in v['families'])>=6
                         and all(table[t]['ci95'][0]>0 for t in ('neutral','Rotate','Mean','Trigram'))
                         and v['largest']<=.05 and v['variance']>=.001)
    v = views['Protected']
    for k,y in [('adjacent',views['Adjacent']['joint']),('uniform',v['uniform'])]:
        close(interval(paired['joint'][k],k,True),np.subtract(v['joint']['episodes'],y['episodes']),k)
    checks['combined'] = (checks['Protected'] and v['joint']['estimate']>.20 and v['marker']['estimate']>.90
                          and min(paired['joint'][k]['ci95'][0] for k in ('adjacent','uniform'))>0)
    require(checks==report['checks'] and report['decision']==('success' if checks['Adjacent'] else 'negative'),
            'F310 verdict disagrees with its scores')


def fragments(examples):
    require(len(examples)==768,'Expected 48 galleries with 16 queries each')
    rows = []
    for i,item in enumerate(examples):
        query = item['query']
        require(item['group']==i%8 and query.isascii(),'Bad source group or text')
        require(item['target']==examples[i^8]['query'],'Inconsistent two-way link')
        matches = list(MARKER.finditer(query))
        require(len(matches)==1 and matches[0][1] in GROUPS[i%8],'Unexpected F313 marker')
        start,stop = matches[0].span('word')
        rows.append([query[:start],query[start:stop],query[stop:]])
    require(len({(a,b) for a,_,b in rows})==768,'Repeated contexts after masking')
    for group,words in enumerate(GROUPS):
        for parity in (0,1):
            pairs = [(rows[g*16+group][1],rows[g*16+8+group][1]) for g in range(parity,48,2)]
            require(Counter(pairs)==Counter(list(permutations(words,2))*2),'Unbalanced word pairs')
    return rows


def winners(examples,name,record):
    """Examples store the lowest-index winner and tie size, without all tied addresses."""
    lower,upper = (np.zeros((768,8),float) for _ in range(2))
    choices,ties,reads = [],[],[None]*768
    for i,row in enumerate(examples):
        trial = row[name]
        choice,n = trial['choice'],trial['tied']
        require(type(choice) is int and type(n) is int and 0<=choice<8 and 1<=n<=8-choice,
                'Invalid first winner or tie size')
        target = ((i//8)^1)*8+choice
        require(trial['original']==examples[target]['query'],'Selected text is inconsistent')
        read = trial['read']
        require(isinstance(read,str) and reads[target] in (None,read),'One packet has multiple readings')
        reads[target] = read
        choices.append(choice)
        ties.append(n)
        lower[i,choice] = upper[i,choice] = 1/n
        if n>1:
            upper[i,choice:] = 1/n
            if choice+n==8:
                lower[i,choice:] = 1/n
    require(sum(t>1 for t in ties)==record['ties'],'Incorrect number of tied examples')
    # If every winner is unique this reconstructs every displayed confusion cell exactly.
    lo,hi = (a.reshape(48,2,8,8) for a in (lower,upper))
    matrix = np.array(record['confusion'])
    require((lo.mean((0,1))<=matrix+1e-12).all() and (hi.mean((0,1))>=matrix-1e-12).all(),
            'Choices contradict the confusion matrix for '+name)
    l,h = (v.diagonal(axis1=-2,axis2=-1) for v in (lo,hi))
    for axis,score in [((1,2),record['intact']['episodes']),((0,2),record['directions'])]:
        require((l.mean(axis)<=np.asarray(score)+1e-12).all() and (h.mean(axis)>=np.asarray(score)-1e-12).all(),
                'Choices contradict the search totals')
    # Equal text may have different underlying token IDs. A changed string rules out an exact ID match.
    possible = np.array([r is None or examples[i]['query']==r for i,r in enumerate(reads)]).reshape(48,2,8)
    require((possible.mean((1,2))+1e-12>=record['exact']['episodes']).all() and
            ((h*possible[:,::-1]).mean((1,2))+1e-12>=record['joint']['episodes']).all(),
            'Decoded text cannot support the reported return rate')
    return dict(choice=choices,ties=ties,read=reads)


def collect(root,pin,batch=None):
    require(re.fullmatch('[0-9A-Fa-f]{64}',pin),'Supply the reviewed F310 verified.json SHA-256 digest')
    if batch is None:
        base = Path(root).expanduser()
        if base.name!='llm-fundamentals' and not (base/'exp_00310').is_dir():
            base /= 'llm-fundamentals'
        folder = base/'exp_00310'/'001_breadth'
    else:
        folder = Path(batch).expanduser()/'310'/'001_breadth'
    result = load(folder/'verified.json',pin.lower())
    require(result==load(folder/'scores.json'),'F310 has not replayed')
    if (folder/'setup.json').is_file():
        setup = load(folder/'setup.json',result['setup'])
        require(re.fullmatch(r'[a-f0-9]{64}',setup.get('f313','')),'Expected the filtered F313 panel')
    verify_scores(result)
    examples = load(folder/'examples.json',result['examples'])
    data = dict(rows=fragments(examples),labels=LABELS,methods={},confusion={},facts={},descriptions=DESC)
    for k in READERS:
        view = result['views'][k]
        data['methods'][k] = winners(examples,k,view)
        data['facts'][k] = [rate(view,f) for f in ('intact','marker_return','joint')]
    for k,v in result['views'].items():
        data['confusion'][k] = v['confusion']
    blob = json.dumps(data,allow_nan=False,separators=(',',':'),ensure_ascii=True).replace('<',r'\u003c')
    return dict(record=result,pin=pin.lower(),payload=blob)


def pct(x):
    return f'{x*100:.2f}%'


def bounds(row):
    return ' to '.join(pct(x) for x in row['ci95'])


def rate(view,key):
    return pct(view[key]['estimate'])


def title(name):
    return name.removesuffix('Root')+' root' if name in ROOTS else name


def selector(id_,caption,rows,selected=None):
    choices = ''.join(f'<option value="{k}"{" selected" if k==selected else ""}>{v}</option>'
                      for k,v in rows)
    return f'<label>{caption}<select id="{id_}">{choices}</select></label>'


def methods(names):
    return [(k,title(k)) for k in names]


def table(caption,headers,rows,tag=None):
    name = f' id="{tag}"' if tag else ''
    heading = ''.join(f'<th scope="col">{v}</th>' for v in headers)
    body = []
    for k,*values in rows:
        cells = ''.join(f'<td data-label="{label}">{v}</td>'
                        for label,v in zip(headers[1:],values,strict=True))
        body.append(f'<tr><th scope="row">{k}</th>{cells}</tr>')
    return (f'<div class="table"><table{name}><caption>{caption}</caption><thead><tr>{heading}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def headline(topic,question,summary):
    return f'<p class="cap">F310 · {topic}</p><h1>{question}</h1><p class="lede">{summary}</p>'


def examples_page(r):
    views = r['views']
    cards = []
    for id_ in ('one','two'):
        cards.append(f'''<article class="card" id="{id_}">
          <div class="line"><strong id="{id_}-name"></strong><span class="tag" id="{id_}-hit"></span></div>
          <small id="{id_}-method"></small>
          <div class="kicker" id="{id_}-chosen"></div><div class="text" id="{id_}-source"></div>
          <div class="kicker" id="{id_}-label"></div><div class="text" id="{id_}-read"></div>
          <p class="note" id="{id_}-description"></p></article>''')
    rows = [[f'<a href="#example?reader={k}">{k} ↗</a>',*[rate(views[k],f) for f in ('intact','marker_return','joint')],
             rate(views[k],'uniform')] for k in READERS]
    a = views['Adjacent']
    return headline('Eight groups','Can a reader find the story and read it back?',
            'Each search compares one excerpt with eight others. Only one contains another word from '
            'the same group. The model sees the text. The labels and highlights are for us.')+f'''
    <div class="facts" aria-label="Results for all 768 queries" aria-live="polite">
     <div><b id="primary">Adjacent · right group</b><strong id="find">{rate(a,'intact')}</strong><small>of all searches · chance 12.5%</small></div>
     <div><b>Right group + word</b><strong id="find-word">{rate(a,'marker_return')}</strong><small>target word at its original position</small></div>
     <div><b>Right group + full text</b><strong id="find-full">{rate(a,'joint')}</strong><small>all 16 original subword IDs</small></div>
    </div>
    <p class="note"><a href="#scores">Compare scores for all readers ↓</a></p>
    <section class="live" id="example">
     <div class="line"><h2>Compare two readers</h2><a class="bookmark" id="link" href="#example">Link to selection ↗</a></div>
     <div class="pick">
        {selector('reader','Reader',methods(READERS))}
        {selector('compare','Compare with',methods(READERS),'Protected')}
        {selector('family','Query group',list(enumerate(LABELS)))}
        {selector('gallery','Gallery',[(k,f'{k+1} of 48') for k in range(48)])}
        {selector('direction','Direction',[(0,'A → B'),(1,'B → A')])}
     </div>
     <div class="line presets" id="presets">
       <button type="button" id="diverge">Different results</button>
       <button type="button" id="changed">Right group, changed text</button>
       <button type="button" id="same">Right group, same text</button>
       <button type="button" id="miss">Wrong group</button>
     </div>
     <div class="query"><div class="line"><strong id="source-label"></strong>
       <button type="button" id="swap">Reverse search ⇄</button></div>
       <div id="query" class="text"></div>
       <div id="target-label"></div><div class="text" id="target"></div>
     </div>
     <div class="pair">{"".join(cards)}</div>
     <p class="note" id="tie" hidden></p>
     <p class="note">Gold marks each group word. The positions count subwords starting at one.
     Underlines compare characters in the selected story and its reading. Different token IDs can display
     the same text, so the exact scores use the archived ID checks.</p>
     <details id="all"><summary>See all eight candidates</summary><div class="pair" id="options"></div></details>
     <details id="compare-all"><summary>Same query through all seven trees</summary><div id="others"></div></details>
     <p class="note">The opening example favors a case where both readers find the target but only one
     restores the displayed text. The shortcuts cycle in gallery order for the first reader.
     “Different results” compares both. The scores below include every query.</p>
    </section>
    <h2 id="scores">How often does the right text come back?</h2>
    {table('768 searches · same denominator in every column',
        ['Reader','Find','Find + word','Find + all 16','Random + all 16'],rows,'joint')}
    <p>“Find” gives credit for selecting the correct story. “Find + word” also requires its marker ID
    at the original position. “Find + all 16” requires every ID in that story. The last column uses a
    random address and the same reader. Ties split credit.</p>
    <p class="note"><a href="#groups">See which word groups were confused →</a> ·
    <a href="#reading">What if we supply the right address? →</a></p>'''


def groups_page(r):
    scores = r['views']
    names = ('Adjacent','Protected','Next','Synopsis','Both')
    rows,legend = [],[]
    for i,(label,family) in enumerate(zip(LABELS,GROUPS,strict=True)):
        rows.append([label,*[pct(scores[k]['families'][i]) for k in names]])
        legend.append(f'<div><b>{i+1} · {label}</b><span>{", ".join(family)}</span></div>')
    numbers = ''.join(f'<span>{i+1} {name}</span>' for i,name in enumerate(LABELS))
    return headline('Group by group','Which words end up together?',
                    'Each row starts with one group of queries. The columns show which group the method '
                    'picked. The diagonal gives the correct matches. Chance is 12.5% per cell.')+f'''
    <section class="live" id="matrix">
      <div class="line"><div class="choose">{selector('matrix-reader','Method',methods(ALL))}</div>
        <button type="button" id="big-miss">Largest off-diagonal cell</button></div>
      <p class="note">Percent of 96 searches per row, rounded. Green marks correct selections,
        orange marks other choices. Select a cell for its precise rate and an example when available.</p>
      <div class="numbers">{numbers}</div>
      <div id="heat" role="group" aria-label="Queries by selected group"></div>
      <div class="result" aria-live="polite"><b id="chosen-cell"></b><p id="cell-note"></p>
         <a href="#example" id="show-cell">Open one search →</a></div>
    </section>
    <div class="legend">{"".join(legend)}</div>
    <p class="note">Some words have several senses. “Train” can be a verb. F313 favors noun uses but
    does not assign an intended meaning to every sentence. These are word groups selected by the experimenters.</p>
    <h2>Which groups generalize?</h2>
    {table('Correct matches by query group · both directions',['Group',*names],rows,'families')}
    <p>The 32 words were selected for this test. They may be familiar from training.
    Correct grouping here alone cannot establish knowledge of the objects themselves.</p>'''


def controls_page(r):
    views = r['views']
    def rates(keys):
        return [[title(k),*[rate(views[k],q) for q in VIEWS]] for k in keys]
    columns = ['Method','Original','Thing','Moved','Fixed']
    direct = [[k,*[rate(views[k],q) for q in ('marker','exact','token','donor')]] for k in READERS]
    descriptions = ''.join(f'<div><b>{k}</b><span>{DESC[k]}</span></div>' for k in READERS+OTHER)
    return headline('Controls','Follow the word or the setting?',
                    'Change the marker while keeping the surrounding words. A strong result on natural '
                    'text can depend on both. The controls help separate their contributions.')+f'''
    <section class="live" id="edits">
      <div class="line"><h2>Try the edits</h2><a href="#examples">Change the query ↗</a></div>
      <p class="note">These examples illustrate the edits. <a href="#effects">Compare scores across all searches ↓</a></p>
      <div class="line choose">
       {selector('edit','View',[('intact','Original'),('neutral','Thing'),('rotated','Moved'),('fixed','Fixed')])}
       {selector('offset','Move by',[(i,i) for i in range(1,8)])}
       {selector('context','Use the context from',list(enumerate(LABELS)))}
      </div>
      <div class="query"><b id="edit-caption"></b><div class="text" id="edited-query"></div></div>
      <p id="edit-meaning"></p>
      <div id="edited" class="pair"></div>
      <p class="note">Only aggregate scores are available for edited texts.
      Some replacements produce awkward sentences.</p>
    </section>
    <h2 id="effects">What changes in the scores?</h2>
    <p>“Thing” replaces both sides’ markers. The expected address stays fixed. “Moved” rotates only
    the candidate words through seven nonzero offsets. The expected address follows the word.
    “Fixed” compares the eight words in the same candidate context, repeated for all eight contexts.</p>
    {table('Search accuracy · 12.5% chance',columns,rates(READERS+OTHER),'conditions')}
    <details><summary>Compare the original root with the projected key</summary>
    <p>The adapted readers learn a search projection. The table below bypasses that projection
    and searches directly with the summary. Mean already uses the root.</p>
    {table('Search with the raw summary',columns,rates(ROOTS),'roots')}</details>
    <details><summary>What each method learned</summary><div class="legend desc">{descriptions}</div>
      <p class="note">Rotate names a training control with wrong partners. Moved names an evaluation
      control that moves words among the candidate contexts. Every method is frozen for F310.</p></details>
    <section id="reading"><h2>Suppose the address is known</h2>
    <p>This removes search from the task. The reader receives the actual saved summary for each excerpt.
    We check the marker at its original position, then check the entire fragment.</p>
    {table('Recovery from the correct packet, with a wrong-packet control',
           ['Reader','Marker','All 16','Per ID','Donor per ID'],direct,'recovery')}
    <p class="note">Donor per ID measures accuracy after rotating each set of eight stored packets by one.
    Each 16-ID summary uses 1,024 bytes. Direct 14-bit storage of those IDs takes 28 bytes.
    Shared weights and any separate search keys are excluded.</p>
    </section>'''


def evidence_page(r,pin):
    views,checks,pairs = r['views'],r['checks'],r['paired']
    rows = [[title(k),rate(v,'intact'),bounds(v['intact']),pct(v['directions'][0]),pct(v['directions'][1]),v['ties']]
            for k in READERS+OTHER for v in (views[k],)]
    def points(name,row):
        lo,hi = row['ci95']
        return [name,f"{100*row['estimate']:+.2f}",f"{100*lo:+.2f} to {100*hi:+.2f}"]
    diffs = []
    for k in ('Adjacent','Protected'):
        for control in ('neutral','Rotate','Mean','Trigram'):
            q = pairs[k][control]
            name = 'Thing' if control=='neutral' else control
            diffs.append(points(k+' − '+name,q))
    for key,title_ in [('uniform','random address'),('adjacent','Adjacent')]:
        q = pairs['joint'][key]
        diffs.append(points('Full return · Protected − '+title_,q))
    outcome = lambda flag:'Passed' if flag else 'Did not pass'
    a,p = (views[k] for k in ('Adjacent','Protected'))
    spread = [[k,str(sum(x>CHANCE for x in v['families']))+' of 8',v['unique'],pct(v['largest']),f'{v["variance"]:.5f}']
              for k,v in [('Adjacent',a),('Protected',p)]]
    return headline('Evidence','What counted as a pass?',
                    'Adjacent is the primary test. Protected is a second test. A separate criterion '
                    'asks whether Protected both selects and opens the right text.')+f'''
    <div class="checks"><div>Adjacent search <b>{outcome(checks['Adjacent'])}</b></div>
     <div>Protected search <b>{outcome(checks['Protected'])}</b></div>
     <div>Protected combined <b>{outcome(checks['combined'])}</b></div></div>
    <h2>Search criteria</h2>
    <p>At least 25% correct, a 95% lower bound above 12.5%, both directions above chance and at least
    six groups above chance. Require positive paired lower bounds against Thing, Rotate, Mean and Trigram.
    No single key can exceed 5% of records. Summed coordinate variance must reach 0.001.</p>
    {table('Original searches · 768 queries',
           ['Method','Overall','95% interval','A → B','B → A','Ties'],rows,'direction-table')}
    {table('Minimum breadth and key diversity',
           ['Method','Groups above chance','Distinct','Top share','Variance'],spread)}
    <h2>Combined criterion</h2>
    <p>Protected must pass the search test. It also needs over 20% correct searches with all 16 IDs restored
    and over 90% marker accuracy at known addresses. Its full returns must beat Adjacent and uniform selection
    with positive paired lower bounds. It achieved <b>{rate(p,'joint')}</b> full returns and
    <b>{rate(p,'marker')}</b> known-address marker accuracy.</p>
    {table('Paired differences in percentage points · first method minus second',
           ['Comparison','Difference','95% interval'],diffs,'paired')}
    <h2>How to interpret this panel</h2>
    <p>There are 48 galleries of 16 different stories. Each side has one excerpt per group. The
    marker is the fifth subword on one side and the twelfth on the other. Each ordered word pair
    occurs four times per direction. The first panel had training overlaps. F310 uses the F313 panel,
    which excludes exact 16-ID matches in the training sources checked here and screens for overlapping
    content stems across sides. Context may still be informative.</p>
    <p>Each search compares all eight alternatives independently, with no assignment rule.
    Neural representations use centered cosine similarity. Ties within 10⁻⁹ split the vote. Only
    original and Thing scores enter the search criteria. Intervals resample whole galleries 5,000 times,
    separately for each position arrangement. These comparisons use one open panel without adjustment for
    optional tests. The closed exam stays sealed.</p>
    <p class="note">The builder checks the pinned result, score agreement, example digest, gallery
    balance, reported intervals and thresholds. Each example records the first tied winner and tie count.
    The confusion matrix preserves fractional credit for all tied winners. Exact recovery scores
    come from the study’s archived token comparisons. This file never calls a model.</p>
    <p class="note">F310 verified SHA-256 <code>{pin}</code></p>
    <p><a href="reports.html#f310">Read the F310 report →</a></p>'''


STYLE = r"""
:root{--ink:#162b40;--navy:#142940;--sub:#455f73;--sea:#00685e;--mint:#def1eb;--rust:#993b23;
 --blush:#fbe8de;--wash:#f7f8f3;--paper:#fffefa;--line:#ccd9db;--serif:Charter,Georgia,serif;
 --sans:"Avenir Next",system-ui,-apple-system,"Segoe UI",sans-serif;color-scheme:light}
*{box-sizing:border-box}
[hidden]{display:none!important}
html{scroll-padding-top:4.6rem}
body{margin:0;background:var(--wash);color:var(--ink);font:1rem/1.54 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(66rem,100% - clamp(1.6rem,8vw,7rem));margin-inline:auto}
a{color:var(--sea);text-underline-offset:.22rem;text-decoration-thickness:1px}
a:hover,summary:hover{color:var(--rust)}
:focus-visible{outline:3px solid #4677d5;outline-offset:.19rem}
.top{background:var(--navy);color:white}
.line,.top .frame,.brand,nav .frame,footer,.choose,.choose label,.legend>div{display:flex;align-items:center}
.top .frame,footer,.line{justify-content:space-between;gap:.48rem .9rem;flex-wrap:wrap}
.top .frame{padding:.99rem 0}
.brand{font-size:1.05rem;font-weight:720}
.brand i{display:inline-block;width:10px;height:22px;border-radius:2px;margin-right:4px;
 background:#93e5c7;transform:skewX(-12deg)}
.brand i+i{background:#f8e77d;margin-right:.76rem}
.top a{color:#dcf7ef;font-size:.91rem;font-weight:650;padding:.34rem 0}
nav{position:sticky;top:0;z-index:5;background:var(--wash)}
nav .frame{gap:.5rem;padding:.48rem 0;border-bottom:1px solid var(--line)}
nav a{flex:1;text-align:center;font-weight:680;font-size:.95rem;text-decoration:none;border-radius:.46rem;padding:.63rem .12rem}
nav a[aria-current]{background:var(--sea);color:white}
nav a:hover:not([aria-current]){background:var(--mint);color:var(--sea)}
.chapter{padding:clamp(1.6rem,3.6vw,2.7rem) 0 2.6rem}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(2.15rem,5.05vw,3.9rem)/1.035 var(--serif);letter-spacing:-.042em;text-wrap:balance}
h2{font-size:clamp(1.66rem,3.1vw,2.3rem);margin:1.75rem 0 .74rem;letter-spacing:-.034em}
p{margin:.79rem 0;max-width:78ch}
.lede{font-size:clamp(1.04rem,1.9vw,1.17rem);line-height:1.45}
.note{font-size:.89rem;color:var(--sub);max-width:96ch}
code{overflow-wrap:anywhere}
.cap,.kicker,#source-label,#target-label,#edit-caption{font-size:.765rem;text-transform:uppercase;
 font-weight:740;letter-spacing:.087em}
.cap{color:var(--sea);margin:0 0 .54rem}
.facts,.checks{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:1.2rem 0}
.facts>div,.checks>div,.card,.table,.tile,.row{border:1px solid var(--line);border-radius:.67rem;background:var(--paper)}
.facts>div,.checks>div{display:grid;align-content:start;gap:.21rem;padding:.89rem 1.03rem;font-size:.91rem}
.facts small{font-size:.83rem;color:var(--sub)}
.facts strong,.checks b{font:normal clamp(1.84rem,3.45vw,2.45rem)/1.16 var(--serif);font-variant-numeric:lining-nums tabular-nums}
.live{margin-top:1.48rem;padding-top:1.22rem;border-top:1px solid var(--line)}
.line h2{margin:0}
.line a,.bookmark{font-size:.87rem;font-weight:650}
.pick{display:grid;grid-template-columns:1fr 1fr 1.1fr .85fr .8fr;gap:.74rem;margin-top:.93rem}
.pick label{display:grid;gap:.22rem;min-width:0}
button,select{font:650 .93rem/1.24 var(--sans);color:var(--ink);background:var(--paper);min-width:0;
 max-width:100%;padding:.42rem .6rem;min-height:2.71rem;border-radius:.44rem;cursor:pointer;border:1px solid #90a6ad}
button:hover:not(:disabled),select:hover{background:var(--mint);border-color:var(--sea)}
button:disabled{cursor:default;opacity:.52}
label{color:var(--sub);font-size:.82rem;font-weight:680}
.pick select{width:100%}
.choose,.choose label{gap:.53rem .69rem;flex-wrap:wrap;justify-content:flex-start}
#edits .choose{margin-top:1rem}
.presets{gap:.47rem;justify-content:flex-start;margin:.76rem 0 .3rem}
.presets button{min-height:2.3rem;font-size:.85rem;padding:.4rem .76rem;border-radius:1.25rem;color:var(--sea);border-color:#afc8c3}
.query{background:var(--navy);color:white;margin-top:.89rem;padding:.95rem 1.15rem 1.05rem;border-radius:.67rem}
.query button{min-height:2.4rem;background:#25405b;color:white;border-color:#6e8ca4;font-size:.85rem}
.query button:hover:not(:disabled){color:var(--navy)}
#source-label,#target-label,#edit-caption{color:#a7e9d5}
#target-label{padding-top:.76rem;margin-top:.83rem;border-top:1px solid #3f5871}
.text{font:1.23rem/1.43 var(--serif);overflow-wrap:anywhere;white-space:pre-wrap;margin-top:.46rem}
.query .text{font-size:1.36rem}
mark{background:#ffe49b;color:var(--ink);border-radius:.12rem}
.diff{background:#fee6dc;color:#8a2d18;text-decoration:underline dashed 1px;text-underline-offset:.16rem}
mark .diff,.diff mark{background:#ffdfa0}
.pair,.legend{display:grid;gap:.74rem;grid-template-columns:repeat(2,minmax(0,1fr));margin-top:.76rem}
.card{padding:.99rem 1.11rem}
.card,.query,.tile,.row,.result{overflow-wrap:anywhere;min-width:0}
.kicker{color:var(--sub);font-size:.72rem;margin-top:.93rem}
.card .note{margin:.85rem 0 0}
.card small{display:block;font-size:.84rem;line-height:1.45;color:var(--sub);margin-top:.4rem}
.tag{font-size:.83rem;font-weight:680;padding:.24rem .54rem;border-radius:.3rem;background:var(--mint);color:var(--sea)}
.tag.wrong{color:var(--rust);background:var(--blush)}
.tag.tie{background:#e4ecfa;color:#335889}
.tile,.row{padding:.8rem .96rem;color:var(--sub);font-size:.85rem}
.tile .text,.row .text{color:var(--ink);font-size:1.12rem}
.tile.target{border:2px solid var(--sea);background:#f1faf4;color:var(--sea)}
.row{margin-top:.56rem}
details{margin:.86rem 0;padding:.8rem 0 .16rem;border-top:1px solid var(--line)}
summary{cursor:pointer;color:var(--sea);font-weight:650}
.legend{gap:.2rem 1.4rem;margin:1rem 0}
.legend>div{align-items:baseline;gap:.27rem .8rem;flex-wrap:wrap;border-bottom:1px solid var(--line);
  padding:.62rem 0;font-size:.915rem}
.legend>div b{min-width:8.85rem}
.legend>div span{color:var(--sub)}
.desc{display:block}
.desc>div span{flex:1 1 23rem}
.numbers{display:none}
@supports (grid-template-rows:subgrid){
 @media(min-width:746px){
  .pair:has(.card){row-gap:0}
  .pair>.card{display:grid;grid-template-rows:subgrid;grid-row:span 7}
 }
}
#heat{display:grid;grid-template-columns:minmax(7rem,1.4fr) repeat(8,minmax(0,1fr));
 gap:.33rem;align-items:stretch;margin-top:.88rem}
#heat button{border:1px solid #14334c11;font-size:.955rem;border-radius:.36rem;padding:.31rem .15rem;
 min-height:3.1rem;font-variant-numeric:tabular-nums}
#heat button.correct{border:1.5px solid var(--sea)}
#heat button:hover,#heat button[aria-pressed=true]{box-shadow:0 0 0 2px var(--navy);z-index:1}
#heat button:focus-visible{z-index:2}
#heat span{font-weight:675;font-size:.82rem;align-self:center}
#heat span.column{text-align:center}
#heat .num{display:none}
.result{background:#e8eff8;padding:.81rem 1.05rem;border-radius:.59rem;color:#193e63;margin:1rem 0;font-size:.94rem}
.result p{margin:.18rem 0}
.result a{display:inline-block;padding-top:.26rem;font-weight:650}
.table{overflow:auto;margin:1.07rem 0}
table{border-collapse:collapse;width:100%;font-size:.92rem}
caption{text-align:left;padding:.81rem .93rem .3rem;font-size:.87rem;font-weight:670}
th,td{text-align:right;border-bottom:1px solid #dfe5e5;padding:.74rem .85rem}
th:first-child{text-align:left}
thead th{font-size:.84rem;line-height:1.35;color:var(--sub)}
tbody tr:last-child th,tbody tr:last-child td{border:none}
tbody tr:hover{background:#edf6f3}
footer{border-top:1px solid var(--line);padding:1.32rem 0 2.38rem;font-size:.91rem}
@media(max-width:970px){
 .facts,.checks,.pick{gap:.62rem}
 .facts>div,.checks>div{padding:.8rem}
 .facts b{font-size:.85rem}
 .facts small{font-size:.78rem}
 th,td{padding:.65rem .56rem}
 button,select{font-size:.89rem;padding:.4rem}
 .text,.query .text{font-size:1.19rem}
 #heat{gap:.3rem}
 #heat .num{display:inline}
 #heat .row-name .num{margin-right:.27rem}
 #heat .column .word{display:none}
 .legend>div{display:grid;gap:.14rem}
}
@media(max-width:745px){
 html{scroll-padding-top:4.15rem}
 .top .frame{padding:.73rem 0}
 .brand{font-size:.97rem}.top a{font-size:.83rem}
 nav a{font-size:.84rem}
 nav .frame{padding:.37rem 0;gap:.19rem}
 .chapter{padding-top:1.34rem}
 .facts,.checks{display:block;border-top:1px solid var(--line);margin:.94rem 0}
 .facts>div,.checks>div{grid-template-columns:minmax(0,1fr) auto;align-items:center;column-gap:.7rem;row-gap:.06rem;
   padding:.55rem 0;border-width:0 0 1px;border-radius:0;background:transparent}
 .facts strong,.checks b{grid-column:2;grid-row:1/3;font-size:1.69rem}
 .live{margin-top:1.1rem;padding-top:1.04rem}
 .pick{grid-template-columns:repeat(6,minmax(0,1fr));gap:.5rem .65rem}
 .pick label{grid-column:span 2}
 .pick label:nth-child(-n+2){grid-column:span 3}
 .presets{display:grid;grid-template-columns:repeat(2,minmax(0,1fr))}
 .presets button{font-size:.82rem;padding:.37rem .47rem;border-radius:.49rem}
 .query,.card{padding:.86rem .93rem}
 .query button{font-size:.79rem}
 .text,.query .text{font-size:1.14rem}
 .pair{grid-template-columns:minmax(0,1fr);gap:.59rem}
 .tile .text,.row .text{font-size:1.05rem}
 .note,.line a{font-size:.84rem}
 .legend{gap:.25rem .81rem}
 .legend>div b{min-width:0}
 .legend>div{font-size:.84rem}
 .numbers{display:flex;flex-wrap:wrap;gap:.18rem .65rem;color:var(--sub);font-size:.78rem}
 #heat .word{display:none}
 #heat{grid-template-columns:1.6rem repeat(8,minmax(0,1fr));gap:.265rem}
 #heat button{min-height:2.68rem;font-size:.84rem}
 table,tbody,caption{display:block}
 thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.42rem .68rem;
   padding:.72rem .92rem;border-bottom:1px solid var(--line);font-size:.88rem}
 tbody tr:last-child{border:none}
 tbody th,tbody td{padding:0;border:none;text-align:left;overflow-wrap:anywhere}
 tbody th{grid-column:1/-1}
 td::before{content:attr(data-label);display:block;font-size:.77rem;font-weight:620;color:var(--sub)}
}
@media(max-width:500px){
 #heat{gap:.23rem;grid-template-columns:1rem repeat(8,minmax(0,1fr))}
 #heat button{padding:.16rem 0;font-size:.77rem;min-height:2.45rem;border-radius:.22rem}
 .choose label{flex:1 1 auto;gap:.34rem}
 .choose label select{flex:1}
 #matrix>.line>.choose{width:100%}
 .pick label:nth-child(3){grid-column:span 6}
 .pick label:nth-child(n+4){grid-column:span 3}
 .pick select{min-height:2.57rem}
 .query button{font-size:.83rem;padding:.31rem .52rem}
 .tag{font-size:.79rem}
 .facts strong,.checks b{font-size:1.55rem}
 .note,.result{font-size:.84rem}
 .cap,.kicker,#source-label,#target-label,#edit-caption{font-size:.71rem}
 nav a{font-size:.78rem}
 tbody tr{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media(max-width:370px){
 .frame{width:calc(100% - 1.34rem)}
 .brand i{width:8px;height:19px}
 .brand i+i{margin-right:.52rem}
 nav a{font-size:.73rem}
 .facts strong,.checks b{font-size:1.4rem}
 .facts small{font-size:.725rem}
 .facts b{font-size:.8rem}
 .presets button{font-size:.78rem}
 .legend>div{font-size:.8rem}
 .text,.query .text{font-size:1.1rem}
 #heat button{min-height:2.24rem;font-size:.73rem}
}
"""


SCRIPT = r"""
'use strict';
(()=>{
const by=id=>document.getElementById(id),D=JSON.parse(by('data').textContent);
const rows=D.rows,models=D.methods,names=Object.keys(models),labels=D.labels;
const elements=(selector)=>[...document.querySelectorAll(selector)];
const texts=rows.map(parts=>parts.join(''));
const indices=rows.map((_,i)=>i);
const own=(v,k)=>Object.prototype.hasOwnProperty.call(v,k);
function node(tag,text='',cls=''){
  const n=document.createElement(tag);n.textContent=text;if(cls)n.className=cls;return n;
}
function set(id,s){by(id).textContent=s}
function show(id,value){by(id).hidden=!value}
const group=i=>i%8;
const gallery=i=>Math.floor(i/16);
const side=i=>Math.floor(i/8)%2;
const other=i=>(i^8)-group(i);
const position=i=>side(i)===(gallery(i)%2)?5:12;
const channel=i=>side(i)?'B → A':'A → B';
const pct=x=>(x*100).toFixed(2)+'%';
const numeric=(n,min,max,fallback)=>Number.isInteger(n)&&n>=min&&n<=max?n:fallback;
const state={i:0,reader:'Adjacent',compare:'Protected',method:'Adjacent',r:0,col:0};
function observation(k,i){
  const v=models[k],c=v.choice[i],j=other(i)+c;
  return {c,j,read:v.read[j],right:c===group(i),same:v.read[j]===texts[j],ties:v.ties[i]};
}
function label(obs){
  if(obs.ties>1)return 'Tie · '+obs.ties+' candidates';
  return obs.right?'Right group':'Wrong group';
}
function storyLink(i,k,b){
  return '#example?'+new URLSearchParams({reader:k,compare:b,gallery:gallery(i)+1,
      side:side(i)?'B':'A',group:group(i)+1});
}
// The archive contains decoded strings. Highlight a character alignment only, never infer token IDs.
function diff(a,b){
  const left=[...a],right=[...b],m=left.length,n=right.length;
  const x=new Uint8Array(m).fill(1),y=new Uint8Array(n).fill(1);
  if(m*n>1e6)return [x,y];
  const lengths=Array.from({length:m+1},()=>new Uint16Array(n+1));
  for(let i=m-1;i>=0;i--)for(let j=n-1;j>=0;j--){
    lengths[i][j]=left[i]===right[j]?1+lengths[i+1][j+1]:Math.max(lengths[i+1][j],lengths[i][j+1]);
  }
  for(let i=0,j=0;i<m&&j<n;){
    if(left[i]===right[j]){x[i++]=0;y[j++]=0}
    else if(lengths[i+1][j]>=lengths[i][j+1])i++;
    else j++;
  }
  return [x,y];
}
function runs(where,text,flags,offset=0){
  const s=[...text];
  for(let i=0;i<s.length;){
    let j=i+1;
    const altered=flags&&flags[i+offset];
    while(j<s.length&&(!flags||flags[j+offset]===altered))j++;
    const part=s.slice(i,j).join('');
    where.append(altered?node('span',part,'diff'):document.createTextNode(part));i=j;
  }
}
function passage(el,j,marker=rows[j][1],flags=null){
  const [before,_,after]=rows[j],word=node('mark');
  el.replaceChildren();
  runs(el,before,flags);
  runs(word,marker,flags,before.length);
  el.append(word);
  runs(el,after,flags,before.length+marker.length);
}
function candidate(target,caption,at,word){
  const tile=node('article','','tile'+(target?' target':''));
  const text=node('div','','text');
  passage(text,at,word);
  tile.append(node('b',caption),text);
  return tile;
}
function panel(id,name){
  const obs=observation(name,state.i),{j,read,c,same,ties}=obs;
  const [remove,insert]=diff(texts[j],read);
  set(id+'-name',name);
  set(id+'-method',D.descriptions[name]);
  const tag=by(id+'-hit');
  tag.className='tag'+(ties>1?' tie':obs.right?'':' wrong');
  tag.textContent=label(obs);
  set(id+'-chosen',(ties>1?'First tied choice':'Selected')+' · '+labels[c]);
  passage(by(id+'-source'),j,rows[j][1],remove);
  const output=by(id+'-read');
  output.replaceChildren();runs(output,read,insert);
  set(id+'-label',same?'Reading · same displayed text':'Reading · displayed text changed');
  set(id+'-description',ties>1?
    'Only the first tied candidate is shown. The score divides credit among all tied candidates.':
    !obs.right&&same?'The reader reproduced the text of a different candidate.':
    obs.right&&!same?'It found the correct story but changed its wording.':
    obs.right?'It found the correct story and reproduced the same displayed text.':
    'The group and the returned text both differ from the target.');
  return obs;
}
function qualifies(key,a,b){
  if(key==='diverge')return a.c!==b.c||a.read!==b.read;
  if(a.ties!==1)return false;
  return key==='changed'?a.right&&!a.same:key==='same'?a.right&&a.same:!a.right;
}
function candidates(what){
  return indices.filter(i=>qualifies(what,observation(state.reader,i),observation(state.compare,i)));
}
function firstCase(){
  const pick=indices.find(i=>{
    const a=observation(state.reader,i),b=observation(state.compare,i);
    return a.ties===1&&b.ties===1&&a.right&&b.right&&a.same!==b.same;
  });
  return pick??candidates('changed')[0]??candidates('diverge')[0]??0;
}
function render(){
  const {i,reader,compare}=state;
  const [a1,a2,a3]=D.facts[reader];
  set('primary',reader+' · right group');set('find',a1);set('find-word',a2);set('find-full',a3);
  by('reader').value=reader;by('compare').value=compare;
  by('direction').value=side(i);by('family').value=group(i);by('gallery').value=gallery(i);
  for(const op of by('compare').options)op.disabled=op.value===reader;
  for(const btn of elements('#presets button')){
    const choices=candidates(btn.id);btn.disabled=!choices.length;
    btn.title=choices.length+' matching queries, select to advance';
  }
  set('source-label','Gallery '+(gallery(i)+1)+' · '+channel(i)+' · '+labels[group(i)]);
  passage(by('query'),i);passage(by('target'),i^8);
  set('target-label','Target · '+rows[i][1]+' at position '+position(i)+' → '+rows[i^8][1]+' at '+position(i^8));
  const a=panel('one',reader),b=panel('two',compare);
  show('tie',a.ties>1||b.ties>1);
  set('tie','A tied example shows one possible reading. It cannot tell us every tied address.');
  by('link').href=storyLink(i,reader,compare);
  by('options').replaceChildren(...labels.map((name,c)=>{
    const fields=[(c+1)+' · '+name];
    if(c===group(i))fields.push('Target');
    if(a.c===c)fields.push(reader+(a.ties>1?' (tie)':''));
    if(b.c===c)fields.push(compare+(b.ties>1?' (tie)':''));
    return candidate(c===group(i),fields.join(' · '),other(i)+c);
  }));
  const others=by('others');others.replaceChildren();
  for(const k of names){
    const v=observation(k,i),article=node('article','','row');
    const line=node('div','','line'),choice=node('a',k+' → '+rows[v.j][1]);
    choice.href=storyLink(i,k,k===compare?reader:compare);
    line.append(choice,node('b',label(v)+' · '+(v.same?'Same text':'Text changed')));
    article.append(line,node('div',v.read,'text'));others.append(article);
  }
  edits();
}
function edits(){
  const i=state.i,mode=by('edit').value;
  const neutral=mode==='neutral',fixed=mode==='fixed';
  const shift=mode==='rotated'?Number(by('offset').value):0;
  const place=Number(by('context').value);
  by('offset').parentElement.hidden=mode!=='rotated';
  by('context').parentElement.hidden=!fixed;
  set('edit-caption','Query · gallery '+(gallery(i)+1)+' · '+channel(i)+' · '+labels[group(i)]);
  passage(by('edited-query'),i,neutral?'thing':rows[i][1]);
  const next=(group(i)+shift)%8;
  set('edit-meaning',({
    intact:'The original target is candidate '+(next+1)+'.',
    neutral:'All nine markers become “thing”. The expected address stays at '+(next+1)+'.',
    rotated:'The target word moves from candidate '+(group(i)+1)+' to '+(next+1)+'. The story contexts stay in place.',
    fixed:'All eight use the original '+labels[place].toLowerCase()+' context. Only the inserted word varies.'
  })[mode]);
  by('edited').replaceChildren(...labels.map((_,c)=>{
    const context=other(i)+(fixed?place:c),word=neutral?'thing':rows[other(i)+(c+8-shift)%8][1];
    const tag='Candidate '+(c+1)+(c===next?' · Expected':'');
    return candidate(c===next,tag,context,word);
  }));
}
by('reader').onchange=()=>{
  if(by('reader').value===state.compare)state.compare=state.reader;
  state.reader=by('reader').value;render();
};
by('compare').onchange=()=>{state.compare=by('compare').value;render()};
for(const field of ['family','direction','gallery']){
  by(field).onchange=()=>{
    state.i=Number(by('gallery').value)*16+Number(by('direction').value)*8+Number(by('family').value);
    render();
  };
}
by('swap').onclick=()=>{state.i^=8;render()};
for(const field of ['edit','offset','context'])by(field).onchange=edits;
for(const btn of elements('#presets button')){
  btn.onclick=()=>{
    const cases=candidates(btn.id);
    state.i=cases.find(i=>i>state.i)??cases[0]??state.i;render();
  };
}
function cell(){
  const {method,r,col}=state;
  const value=D.confusion[method][r][col];
  for(const item of elements('#heat button')){
    item.setAttribute('aria-pressed',String(+item.dataset.index===r*8+col));
  }
  set('chosen-cell',labels[r]+' → '+labels[col]+' · '+pct(value));
  const a=names.includes(method)?indices.filter(i=>group(i)===r&&models[method].choice[i]===col):[];
  const i=a.find(x=>models[method].ties[x]===1)??a[0];
  const info=r===col?'Correct group. ':'Different group. ';
  const note=names.includes(method)?
     (i!==undefined?'':value?'This vote came from ties without an archived first choice here.':'No recorded choice in this cell.'):
     'Individual readings are available for the seven tree readers only.';
  set('cell-note',info+Number((value*96).toFixed(3))+' weighted votes out of 96. '+note);
  show('show-cell',i!==undefined);
  if(i!==undefined){
    const link=by('show-cell');
    link.textContent='Open “'+rows[i][1]+'” → “'+rows[other(i)+col][1]+'” '+(models[method].ties[i]>1?'(tie) ':'')+'↗';
    link.href=storyLink(i,method,method==='Protected'?'Adjacent':'Protected');
  }
}
function matrix(){
  const heat=by('heat'),m=D.confusion[state.method];
  heat.replaceChildren(node('span','%'));
  by('matrix-reader').value=state.method;
  function caption(c,cls=''){
    const el=node('span','',cls);
    el.append(node('span',String(c+1),'num'),node('span',labels[c],'word'));
    el.title=labels[c];return el;
  }
  for(let c=0;c<8;c++)heat.append(caption(c,'column'));
  for(let r=0;r<8;r++){
    heat.append(caption(r,'row-name'));
    for(let c=0;c<8;c++){
      const correct=r===c,v=m[r][c],q=Math.min(1,v/.6);
      const start=[255,254,250],end=correct?[0,104,94]:[168,61,30];
      const button=node('button',v>0&&v<.005?'<1':String(Math.round(v*100)),correct?'correct':'');
      button.type='button';button.dataset.index=r*8+c;
      const rgb=start.map((x,j)=>Math.round(x+q*(end[j]-x)));
      const lum=rgb.reduce((sum,x,j)=>sum+[.2126,.7152,.0722][j]*
              (x<=10?x/3294.6:((x/255+.055)/1.055)**2.4),0);
      button.style.backgroundColor='rgb('+rgb.join(',')+')';
      button.style.color=lum<.18?'white':lum<.3?'black':'#142940';
      button.title=labels[r]+' → '+labels[c]+' · '+pct(v);
      button.setAttribute('aria-label',button.title);
      button.onclick=()=>{state.r=r;state.col=c;cell()};
      heat.append(button);
    }
  }
  cell();
}
by('matrix-reader').onchange=()=>{state.method=by('matrix-reader').value;matrix()};
by('big-miss').onclick=()=>{
  const m=D.confusion[state.method];
  let best=-1;
  for(let r=0;r<8;r++)for(let c=0;c<8;c++)if(c!==r&&m[r][c]>best){
    best=m[r][c];state.r=r;state.col=c;
  }
  cell();
};
function restore(q){
  const k=q.get('reader'),alt=q.get('compare');
  state.reader=own(models,k)?k:'Adjacent';
  state.compare=own(models,alt)&&alt!==state.reader?alt:state.reader==='Protected'?'Adjacent':'Protected';
  const g=numeric(Number(q.get('gallery')),1,48,1),c=numeric(Number(q.get('group')),1,8,1);
  state.i=q.has('gallery')||q.has('group')?(g-1)*16+(q.get('side')==='B'?8:0)+c-1:firstCase();
  render();
}
let current='examples';
function route(){
  const [key,q]=location.hash.slice(1).split('?'),el=by(key);
  current=!key?'examples':el?.closest('.chapter')?.id||current;
  if(key==='example'&&q)restore(new URLSearchParams(q));
  for(const tab of elements('.chapter'))tab.hidden=tab.id!==current;
  for(const tab of elements('nav a')){
    if(tab.hash==='#'+current)tab.setAttribute('aria-current','page');
    else tab.removeAttribute('aria-current');
  }
  if(el&&el.offsetParent!==null)el.scrollIntoView({block:'start'});
}
addEventListener('hashchange',route);
document.addEventListener('click',e=>{
  const a=e.target.closest('a[href^="#"]');
  if(a&&a.hash===location.hash){e.preventDefault();route()}
});
state.i=firstCase();render();matrix();route();
document.body.dataset.ready='yes';
})();
"""


def html(page):
    r = page['record']
    tabs = [('examples','Examples',examples_page(r)),('groups','Groups',groups_page(r)),
            ('controls','Controls',controls_page(r)),('evidence','Evidence',evidence_page(r,page['pin']))]
    nav = ''.join(f'<a href="#{key}">{label}</a>' for key,label,_ in tabs)
    body = ''.join(f'<section id="{key}" class="chapter">{v}</section>' for key,_,v in tabs)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'">
<title>TinyStories · Eight word groups</title><style>{STYLE}</style>
<noscript><style>.live{{display:none!important}}</style></noscript></head>
<body>
<header class="top" id="top"><div class="frame">
<div class="brand"><i></i><i></i>TinyStories</div><a href="index.html">← Study guide</a></div></header>
<nav aria-label="Explore"><div class="frame">{nav}</div></nav><main class="frame">
<noscript><p>All score tables appear below. Enable JavaScript for the 768 examples and confusion matrices.</p></noscript>
{body}</main>
<footer class="frame"><a href="index.html">← Study guide</a><a href="reports.html#f310">F310 report ↗</a><a href="#top">Top ↑</a></footer>
<script id="data" type="application/json">{page['payload']}</script><script>{SCRIPT}</script>
</body></html>"""


def main(argv=None):
    cli = ArgumentParser(description=__doc__)
    roots = cli.add_mutually_exclusive_group()
    roots.add_argument('--data',type=Path,default=BASE,help='Published data root or llm-fundamentals directory')
    roots.add_argument('--batch',type=Path,help='Staging root with 310/001_breadth/')
    cli.add_argument('--pin',required=True,metavar='SHA256',help='Reviewed digest of F310 verified.json')
    cli.add_argument('-o','--out',type=Path,help='Output beside index.html, default stdout')
    args = cli.parse_args(argv)
    try:
        dest = args.out.expanduser() if args.out else None
        if dest:
            require(dest.suffix.lower() in ('.html','.htm') and dest.stem.lower() not in ('index','reports'),
                    'Use a companion name such as wide.html')
        body = html(collect(args.data,args.pin,args.batch))
        if dest:
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(body,encoding='utf8')
        else:
            sys.stdout.write(body)
    except (ValueError,TypeError,KeyError,OSError,IndexError) as exc:
        cli.error(str(exc))


if __name__=='__main__':
    main()
