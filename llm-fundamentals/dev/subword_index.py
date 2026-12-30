"""Readable offline index and reports. Values come from the published, verified results."""
from html import escape
import json
import re
from markdown_it import MarkdownIt

STYLE = """
*{box-sizing:border-box}
body{background:#f8f8f3;color:#17293c;margin:0;font:16px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main,header,footer{width:min(92%,1090px);margin:auto}
header{padding:26px 0 16px;border-bottom:1px solid #9baeb4;display:flex;gap:15px;flex-wrap:wrap;align-items:center;justify-content:space-between}
footer{padding:22px 0 48px;margin-top:40px;border-top:1px solid #9baeb4;color:#435a69}
a{color:#00675e;text-decoration-thickness:1px;text-underline-offset:.19em}
a:hover,a:focus-visible{color:#a24023}
nav{display:flex;flex-wrap:wrap;gap:10px 18px}
.kicker{color:#00675e;text-transform:uppercase;letter-spacing:.12em;font-size:.8rem;font-weight:750}
h1,h2,h3,p{margin:0 0 .8rem}
h1,h2{font:500 clamp(2rem,5vw,3.65rem)/1.09 Georgia,serif;letter-spacing:-.034em}
h2{font-size:clamp(1.65rem,3.3vw,2.5rem)}
h3{font-size:1.15rem}
.hero{padding:3.4rem 0 2rem}.hero p{max-width:820px;font-size:1.17rem;line-height:1.62}
h1{max-width:820px}
.featured{display:grid;grid-template-columns:minmax(0,1fr) minmax(310px,.72fr);align-items:center;gap:clamp(20px,4vw,56px)}
.featured p.note{font-size:.95rem;max-width:58ch}
.featured .kicker{font-size:.82rem}
.featured select{margin:0 0 .7rem .3rem}
#best .stat strong{font-size:1.5rem}
#best .readrow:first-child .fill{background:#b64e29}
#best .note{margin-top:1rem;font-size:.88rem}
#best .note:last-child{margin-bottom:0}
@media(max-width:880px){.featured{grid-template-columns:1fr}}
hr{border:none;border-top:1px solid #ccd2ce;margin:2rem 0}
small,.note{font-size:.9rem;color:#485e6e}
small a{color:inherit}
.card{border:1px solid #bdcccf;background:#fffefa;border-radius:10px;overflow:hidden;padding:clamp(14px,3vw,30px)}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}
.grid .card{display:flex;flex-direction:column}.grid .card p:last-of-type{margin-bottom:1.4rem}
.grid .card a:last-child{margin-top:auto;align-self:flex-start;font-weight:650}
.challenge{margin:2.7rem auto 1.25rem}
.linkbar{display:flex;gap:1rem 1.6rem;flex-wrap:wrap;margin-top:1.5rem;align-items:center}
.cta{padding:.63rem 1rem;background:#075f57;color:white;border-radius:6px;font-weight:650;text-decoration:none}
.cta:hover,.cta:focus-visible{background:#163e4d;color:white}
:focus-visible{outline:3px solid #ba6c16;outline-offset:4px}
figure{margin:0}
.controls{display:flex;gap:6px;flex-wrap:wrap;margin:1.2rem 0}
button,select,input{background:white;color:#17293c;border:1px solid #a1b0b6;font:inherit;padding:.48rem .75rem;border-radius:5px;max-width:100%}
button,select{cursor:pointer}
button[aria-pressed=true]{background:#18394b;color:white}
#exposure{margin-top:20px}#exposure select{margin:.65rem 0 1rem}#phrasebars .bar{margin:.3rem 0}#phrasebars .note{margin-bottom:.6rem}
#exposure,#compare{display:grid;grid-template-columns:1.25fr 1fr;align-items:center;gap:clamp(20px,5vw,70px)}
#exposure h2,#compare h2{font-size:1.77rem}
#compare p{max-width:49ch}
.stat{display:flex;justify-content:space-between;align-items:baseline;margin:.28rem 0;gap:1em;flex-wrap:wrap}
.stat strong{font:500 1.9rem Georgia,serif}
.bar{height:12px;border-radius:3px;background:#edf0ee;overflow:hidden;margin-bottom:.7rem}
.fill{height:100%;background:#00675e}.alt .fill{background:#b64e29}
#lines{min-height:3rem}
.list{list-style:none;padding:0;margin:14px 0}.list li{border-top:1px solid #ccd2ce;padding:.7rem 0}
.list li a{display:grid;grid-template-columns:4.2rem 1fr;gap:.25rem;text-decoration:none}
.list li a:hover{text-decoration:underline}
.list li b{font:600 .91rem/1.72 ui-monospace,monospace;color:#455d68}
.jump{display:flex;align-items:center;gap:14px;flex-wrap:wrap}
article{padding:2rem 0;border-top:1px solid #9baeb4;overflow-wrap:anywhere}
article h1{font-size:clamp(2rem,4vw,2.75rem)}
article h2{margin-top:2rem;font-size:1.65rem}
article h3{margin-top:1.5rem}
article p,article ul,article ol{max-width:83ch}
article .evidence{padding:.7rem 1rem;background:#e5efed;border-radius:6px;margin-bottom:1.5rem;font-size:.94rem}
article img{max-width:100%}
pre{padding:1rem;background:#e9efef;color:#142940;border-radius:5px;overflow:auto}
code{font: .94em/1.5 ui-monospace,monospace}
blockquote{border-left:4px solid #c8d1cf;padding-left:1.2rem;margin:1rem 0}
.tablewrap{overflow-x:auto;margin-bottom:1.4rem}
table{border-collapse:collapse;background:#fffefa;font-size:.91rem;white-space:nowrap}
th,td{text-align:right;border:1px solid #d4dddc;padding:.47rem .6rem}
th{background:#e5efed}th:first-child,td:first-child{text-align:left}
@media(max-width:740px){.grid,#exposure,#compare{grid-template-columns:1fr}.hero{padding:2.2rem 0 1.5rem}.list li a{grid-template-columns:3.3rem 1fr}.hero p{font-size:1.05rem}.stat strong{font-size:1.52rem}}
@media print{body{background:white}article[hidden]{display:block}nav,button,.controls{display:none}}
"""


def start(title):
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{escape(title)} · Summary trees</title><style>{STYLE}</style></head><body>
<header><strong class="kicker">TinyStories &nbsp; / &nbsp; Summary trees</strong>
<nav><a href="index.html">Study</a><a href="depth.html#tree">Explore a tree</a>
<a href="meaning.html#neighbors">Find neighbors</a><a href="index.html#studies">Reports</a></nav></header>'''


def title(row,files):
    heading = files[row['report']].decode().splitlines()[0]
    return heading.split('·',1)[-1].lstrip('# ')


def findings(source):
    """Keep the narrative, links to reports and portable examples in sync with the study."""
    intro,rest = source.split('[Explore the results]',1)
    _,body = rest.split('\n\n',1)
    body,refs = body.split('\n## Reproduce\n',1)
    refs = '\n'.join(re.findall(r'^\[F\d+\]: .*$',refs,re.M))
    md = MarkdownIt('commonmark',{'html':False}).enable('table')
    parsed = md.parse(intro+body+'\n\n'+refs)
    nav = []
    examples = {
        'What survived the descent?':('copy.html','Compare the four training schedules'),
        "Can the reader still understand yesterday's messages?":('archive.html','Inspect old and new recordings'),
        'Do near messages have related meanings?':('wide.html','Try the eight-way choices'),
        'Does this change the next word?':('names.html','Change the earlier name')
    }
    for i,tok in enumerate(parsed):
        if tok.type=='heading_open' and tok.tag=='h2':
            title = parsed[i+1].content
            key = 'part'+str(len(nav)+1)
            tok.attrSet('id',key)
            nav.append((key,title))
        for item in tok.children or ():
            if item.type!='link_open':
                continue
            path = item.attrGet('href')
            match = re.fullmatch(r'llm-fundamentals/(\d{5})-[\w-]+/README[.]md',path)
            if match:
                dest = f'reports.html#f{int(match[1])}'
            elif path.startswith('/home/user/data/research/2026-12-30-subword/'):
                dest = path.rsplit('/',1)[1]
            else:
                raise ValueError(f'unknown study link {path}')
            item.attrSet('href',dest)
    html = md.renderer.render(parsed,md.options,{})
    html = html.replace('<table>','<div class="tablewrap" tabindex="0"><table>')
    html = html.replace('</table>','</table></div>')
    links = []
    for j,(key,title) in enumerate(nav):
        links.append(f'<a href="#{key}">{escape(title)}</a>')
        if title in examples:
            file,label = examples[title]
            action = f'<p><a href="{file}">{label} →</a></p>'
            next_heading = f'<h2 id="{nav[j+1][0]}">'
            html = html.replace(next_heading,action+next_heading)
    menu = '<details><summary>Jump to a question</summary><ol>'+''.join(f'<li>{s}</li>' for s in links)+'</ol></details>'
    return (start('Study findings')+'<main><article>'+menu+html+
            '<nav><a href="index.html#studies">All 67 experiments →</a></nav></article></main>'
            '<footer><a href="index.html">← Study guide</a></footer></body></html>').encode()


def reports(studies,files):
    """Preserve prose, links to included studies and local evidence. Source paths are in the ZIP."""
    body = [start('Experiment reports'),'<main>']
    md = MarkdownIt('commonmark',{'html':False}).enable('table')
    for n,row in studies.items():
        source = files[row['report']].decode()
        # Link labels can wrap across lines. Inspect parsed Markdown so
        # literals in fenced shell snippets and raw text stay intact.
        tokens = md.parse(source)
        for paragraph in tokens:
            for item in paragraph.children or ():
                if item.type!='link_open':
                    continue
                path = item.attrGet('href')
                match = re.search(r'/(\d{5})-[^/#)]+(?:/README[.]md|/)(?:#.*)?$',path)
                item.attrs.clear()
                if match and int(match[1]) in studies:
                    item.attrSet('href',f'#f{int(match[1])}')
        text = md.renderer.render(tokens,md.options,{})
        text = text.replace('<table>','<div class="tablewrap" tabindex="0"><table>')
        text = text.replace('</table>','</table></div>')
        path = escape(row['path'])
        body.append(f'''<article id="f{n}"><div class="evidence"><nav>
<a href="index.html#studies">All experiments</a>
<a href="../{path}/verified.json">Verified result</a>
<a href="../{path}/setup.json">Setup</a>
<a href="../llm-fundamentals/exp_{n:05}/checks-F{n}/source.sha256">Source hashes</a>
<code>{row['commit'][:10]}</code></nav></div>{text}
<nav><a href="index.html#studies">← Index</a>''')
        if n-1 in studies:
            body.append(f'<a href="#f{n-1}">F{n-1}</a>')
        if n+1 in studies:
            body.append(f'<a href="#f{n+1}">F{n+1} →</a>')
        body.append('</nav></article>')
    body.append('''</main><footer>Original plans, implementation files and unmodified reports are in the portable archive. Data links in the Markdown refer to the lab machine.</footer>
<script>
function show(){
 const target=document.getElementById(location.hash.slice(1));
 const page=target?.matches('article')?target:document.querySelector('article');
 for(const a of document.querySelectorAll('article'))a.hidden=a!==page;
 document.title=page.querySelector('h1').textContent;
 window.scrollTo(0,0)
}
addEventListener('hashchange',show); show()
</script></body></html>''')
    return ''.join(body).encode()


def exposure(studies):
    if 311 not in studies:
        return ''
    rows = studies[311]['result']['phrases']
    data = {}
    for name in ('G1','G2','G4','Vector','Mean'):
        a = rows[name]
        for k in ['n','exact','tokens','correct']:
            if a['total'][k]!=sum(a[g][k] for g in ('absent','sampled','present_only')):
                raise ValueError('inconsistent phrase counts')
        data[name] = {k:[v['exact'],v['n']] for k,v in a.items()}
    return '''<figure class="card" id="exposure">
<div><p class="kicker">Phrase familiarity</p>
<h2>Has it seen this phrase before?</h2>
<p>Almost half the test phrases appeared in training stories.
Compare how often each reader restores all eight subwords exactly.</p>
<label for="split">Choose the test examples</label><br>
<select id="split">
<option value="absent">Absent from training</option>
<option value="total">All phrases</option>
<option value="sampled">Drawn during training</option>
<option value="present_only">In training text, never drawn</option>
</select>
<p class="note">The continuous and discrete readers saw different samples.
Common phrases may also be easier. This comparison came after the original tests.</p>
<nav><a href="reports.html#f311">See the recount</a>
<a href="rates.html#leaf">How the codes work</a></nav></div>
<div id="phrasebars" aria-live="polite"></div>
</figure>
<script>
(()=>{
const data='''+json.dumps(data)+''';
const split=document.querySelector('#split');
function update(){
 const area=document.getElementById('phrasebars');
 area.replaceChildren();
 for(const [name,bytes] of [['G1',3],['G2',6],['G4',12],['Vector',1024],['Mean',1024]]){
  const [hits,n]=data[name][split.value];
  const percent=100*hits/n;
  const row=document.createElement('div');
  row.className=bytes===1024?'alt':'';
  row.innerHTML='<div class="stat"><b>'+name+' · '+bytes.toLocaleString("en-US")+' B</b><span>'+percent.toFixed(2)+'%</span></div><div class="bar"><div class="fill"></div></div>';
  row.querySelector('.fill').style.width=percent+'%';
  const counts=document.createElement('div');
  counts.className='note';
  counts.textContent=hits.toLocaleString("en-US")+' of '+n.toLocaleString("en-US")+' exact';
  row.appendChild(counts);
  area.appendChild(row);
 }
}
split.addEventListener('change',update); update();
})();
</script>'''


def intro(studies):
    heading = f'''<p class="kicker">29–30 December 2026 &nbsp; · &nbsp; {len(studies)} experiments</p>
<h1>What fits in a story summary?</h1>'''
    mean = studies[263]['result']['arms']['Mean']['levels']
    if 314 not in studies:
        return f'''<div class="hero">{heading}
<p>A Transformer folded 64 subwords into two vectors. It could recover
<strong>{100*mean[-1]['clean']['acc']:.2f}% of the tokens</strong>, yet only
<strong>{100*mean[-1]['clean']['exact']:.2f}% of entire passages</strong>.
The two vectors cost 1,024 bytes. The original IDs cost 128 bytes, or 112 packed at 14 bits each.</p>
<div class="linkbar"><a class="cta" href="depth.html#tree">Unpack a story →</a>
<a href="rates.html#tree">Compare storage</a><a href="reports.html#f263">Read F263</a></div>
</div>'''
    doses = studies[314]['result']['arms']
    rows = [mean, studies[296]['result']['arms']['Uniform']['report']['levels'],
            doses['Four']['report']['levels'],doses['Eight']['report']['levels']]
    values = []
    for levels in rows:
        if len(levels)!=4:
            raise ValueError('wrong number of summary levels')
        values.append([round(level['clean']['exact']*(16384>>i)) for i,level in enumerate(levels)])
    if values[0][-1]!=1023 or values[-1][-1]!=1843:
        raise ValueError('inconsistent F263 and F314 passage totals')
    repeat = ''
    if 321 in studies:
        confirm = studies[321]['result']['arms']
        x,y = [100*confirm[name]['levels'][3]['clean']['exact'] for name in ('Plain','Random')]
        repeat = f'''<p class="note">A <a href="reports.html#f321">second paired run</a> on different
passages gave {x:.2f}% with zero replacements and {y:.2f}% with eight.</p>'''
    storage = ''
    if 319 in studies:
        tight = studies[319]['result']['arms']['Learned']
        storage = f'''<p class="note">A <a href="reports.html#f319">96-byte version</a>
restored {100*tight["acc"]:.2f}% of individual subwords but only {round(2048*tight["exact"])}
of the 2,048 complete passages.</p>'''
    bars = []
    for n,v in zip((0,1,4,8),values,strict=True):
        label = 'No replacements' if n==0 else ('1 replacement' if n==1 else f'{n} replacements')
        bars.append(f'''<div class="readrow"><div class="stat">{label}
<strong>{100*v[-1]/2048:.2f}%</strong></div>
<div class="bar"><div class="fill" style="width:{100*v[-1]/2048}%"></div></div></div>''')
    return f'''<div class="hero featured"><div>{heading}
<p>The same Transformer folded 64 subwords into two vectors and unfolded them again.
It recovered <strong>1,023 of 2,048</strong> passages perfectly. Teaching it to copy
eight unpredictable subwords per training passage raised that to <strong>1,843</strong>.</p>
<p class="note">At test time the passages were clean. Every summary used two 256-dimensional vectors
at half precision. That costs 1,024 bytes. The 64 original IDs cost 128 bytes, or 112 packed at 14 bits each.</p>{storage}
<div class="linkbar"><a class="cta" href="copy.html">Inspect the copies →</a>
<a href="depth.html#tree">Open the tree</a><a href="reports.html#f314">Read F314</a></div>
</div>
<figure class="card" id="best">
<p class="kicker">Exact reconstruction</p>
<label for="span-size">Subwords in one summary</label>
<select id="span-size">{''.join(f'<option value="{i}"'+(' selected' if i==3 else '')+f'>{8<<i}</option>' for i in range(4))}</select>
<div aria-live="polite" id="accuracy">{''.join(bars)}
<p class="note" id="n-blocks">2,048 blocks · 64 subwords each. Every ID must match.</p></div>
{repeat}</figure></div>''' + '''
<script>
(()=>{
const values='''+json.dumps(values)+''';
const select=document.getElementById('span-size');
function change(){
 const i=Number(select.value),n=16384>>i;
 [...document.querySelectorAll('#best .readrow')].forEach((row,k)=>{
   const w=100*values[k][i]/n;
   row.querySelector('.fill').style.width=w+'%';
   row.querySelector('strong').textContent=w.toFixed(2)+'%';
   row.title=values[k][i].toLocaleString('en-US')+' / '+n.toLocaleString('en-US');
 });
 document.getElementById('n-blocks').textContent=n.toLocaleString('en-US')+' blocks · '+(8<<i)+' subwords each. Every ID must match.';
}
select.addEventListener('change',change);change();
})();
</script>'''


def applications(studies):
    if 322 not in studies:
        return ''
    cross = studies[322]['result']['views']
    old = cross['Old']
    a = old['Dual']['absent']
    b = old['Old']['absent']
    c = cross['Dual']['Old']['absent']
    text = f'''<h2 class="challenge">Can the memory still be used?</h2>
<div class="grid">
<section class="card"><p class="kicker">After more training</p>
<h3>Open a message from an earlier model</h3>
<p>A frozen copy of the original writer encoded current training text.
The updated reader practiced both formats. It then read <strong>{a['exact']:,}
of {a['n']:,}</strong> old phrases absent verbatim from the training stream.
The original reader got {b['exact']:,} right. In the opposite direction,
the original reader got {c['exact']:,} of the new messages right.</p>
<a href="archive.html">Cross the writers and readers →</a></section>'''
    if 323 in studies:
        rows = studies[323]['result']['stats']
        text += f'''<section class="card"><p class="kicker">During prediction</p>
<h3>Change the name in a story</h3>
<p>After opening all eight passages, the improved copier helped a frozen
language model follow <strong>{int(rows['EightAll']['paired'])} of 512</strong>
name changes. With the original copier it followed {int(rows['MeanAll']['paired'])}.
Searching for just two passages gave {int(rows['EightBoth']['paired'])}.
Supplying the location of the clue gave {int(rows['EightLocated']['paired'])}.</p>
<a href="names.html">Inspect the name choices →</a></section>'''
    return text+'</div>'


def decisions(studies):
    if 318 not in studies:
        return ''
    wide = studies[310]['result']['views']
    short = studies[312]['result']['views']['Synopsis']
    cheap = studies[315]['result']['views']['Counts']
    split = studies[316]['result']['arms']
    def rate(v):
        return f"{100*v['estimate']:.2f}%"
    return f'''<h2 class="challenge">Three different tests of meaning</h2>
<div class="grid">
<section class="card"><p class="kicker">01 · Related words</p>
<h3>Can one word lead to another?</h3>
<p>Given eight choices, a key trained on neighboring text scored
<strong>{rate(wide['Adjacent']['intact'])}</strong>. Chance was 12.50%.
A simple table of word counts reached {rate(cheap['intact'])} on the same cases.
Both approaches picked up word associations.</p>
<a href="reports.html#f315">Compare the count baseline →</a></section>
<section class="card"><p class="kicker">02 · Short addresses</p>
<h3>Do identical IDs point to related stories?</h3>
<p>With 48 bytes per key, the synopsis model reached
<strong>{rate(short['Fit48']['intact'])}</strong>. Counting identical codes gave
{rate(short['Count48']['intact'])}. Measuring distances while ignoring identical codes
kept {rate(short['Different48']['intact'])}.</p>
<a href="reports.html#f312">Inspect the dictionary test →</a></section>
<section class="card"><p class="kicker">03 · Relationships</p>
<h3>Does the order of two names matter?</h3>
<p>Holding the words fixed and reversing a handoff tests direction.
With four random replacements during training, the supervised readout
got <strong>{rate(split['Four']['ordinary']['scores']['Expanded'])}</strong> correct.
The original readout scored {rate(split['Four']['legacy']['LegacyExpanded'])} on the changed model.</p>
<a href="reports.html#f316">Inspect the role test →</a></section>
<section class="card"><p class="kicker">Application · Next words</p>
<h3>Can the language model use its memory?</h3>
<p>Two learned reads followed 127 of 512 changes to an earlier name.
Keeping recent words alone tied that score. Telling the model where to
look raised it to 352. This test used earlier readers.</p>
<a href="reports.html#f301">Read the name test →</a></section>
</div>'''


def layout(studies,files):
    f300 = studies[300]['result']['scores']
    opening = {k:f300[k]['position'] for k in ('Expanded','Direct')}
    direct,expanded = (100*opening[k][1] for k in ('Direct','Expanded'))
    family = studies[290]['result']['views']['Next']['full']['intact']['estimate']
    top = start('What fits in a story summary?')
    if 323 in studies:
        top = top.replace('<nav>', '<nav><a href="findings.html">Read the findings</a>',1)
    pieces = [top,f'''
<main>{intro(studies)}
{applications(studies)}
<h2 class="challenge">Open a branch</h2>
<figure id="compare" class="card">
<div><p class="kicker">One sentence, four locations</p>
<h2>Who gave the gift to whom?</h2>
<p>The same handoff can appear in any quarter of a passage. Change its
location and compare two supervised readouts. The first trained on whole
passages with the handoff in positions 1 or 3. The second trained on isolated
events and reads four shorter summaries regenerated from the root.</p>
<div class="controls" role="group" aria-label="Location of handoff">
<button type="button" aria-pressed="false">1</button>
<button type="button" aria-pressed="true">2</button>
<button type="button" aria-pressed="false">3</button>
<button type="button" aria-pressed="false">4</button>
</div><div class="note" id="lines">Location 2 was absent during fitting of the full-passage readout.</div></div>
<div aria-live="polite">
<div><div class="stat">Whole summary <strong id="direct">{direct:.2f}%</strong></div>
<div class="bar"><div class="fill" style="width:{direct}%"></div></div></div>
<div class="alt"><div class="stat">After opening <strong id="expanded">{expanded:.2f}%</strong></div>
<div class="bar"><div class="fill" style="width:{expanded}%"></div></div></div>
<p class="note">Correct role choices across both directions. Chance is 50%.
Both readouts used F263. The actors here were held out. The readout training data and the way we open the tree both changed.</p>
<nav><a href="meaning.html#example">See the handoffs</a><a href="reports.html#f300">Read F300</a></nav></div>
</figure>
{decisions(studies)}
{exposure(studies)}
<h2 class="challenge">Explore the evidence</h2>
<div class="grid">''']
    cards = [
        ('01 · Vocabulary','Watch a dictionary collapse',
         'The first hard encoder gave every fragment the same pair of IDs. Compare actual bytes, slot replacements and recovery after changing the training objective.',
         'rates.html#leaf','Inspect the codes'),
        ('02 · Neighbors','Does a puppy find dogs?',
         f'A model trained on adjacent text in selected stories matched {100*family:.2f}% of related animal words in other stories. Chance was 25%. Inspect both false matches and successes.',
         'meaning.html#neighbors','Browse the nearest snippets'),
        ('03 · Search','Find a story and read it back',
         'Two stories can share the same main character and similar words. Follow a search result through the decoder and see what remains of the selected story.',
         'depth.html#lookup','Try the story search'),
        ('04 · Forgetting','Where did Kate go?',
         'A high token score can conceal the loss of an entire name. Look up individual words before and after training and try adding a learned edit to a message.',
         'edit.html#word','Inspect 10,000 vocabulary entries'),
        ('05 · Depth','Spend one more read',
         'A message for 256 subwords loses more detail. Compare reopening smaller parts, starting from two halves and keeping extra packets.',
         'reopen.html','Reopen a passage')]
    if 307 in studies:
        cards.insert(0, ('Inside a summary','Follow the puppy to the dog',
            'Four answers share one memory. Try each order and see when choosing a branch early loses the answer. Compare all four decoded snippets.',
            'branches.html','Explore the branches'))
    if 310 in studies:
        cards.insert(1, ('Eight groups','From cars to trains',
            'Can the model recognize different words in the same group across 768 stories? Compare the right answer to the story it actually retrieved and read back.',
            'wide.html','Explore the eight groups'))
    if 305 in studies:
        cards.append(('Repeated copies','Read, save and repeat',
            'Watch what happens over 16 generations. Check whether names and roles survive and whether a stable copy is still correct.',
            'rewrite.html','Follow a changing story'))
    for eyebrow,heading,body,url,action in cards:
        pieces.append(f'<section class="card"><p class="kicker">{eyebrow}</p><h3>{heading}</h3>'
                      f'<p>{body}</p><a href="{url}">{action} →</a></section>')
    pieces.append('''<aside class="card"><p class="kicker">Further reading</p><h3>What makes memory useful?</h3>
<p>Compare the new and old readers on the same packets. Check whether the language model can actually use the information to predict what follows.</p>
<nav><a href="depth.html#retention">Reader changes</a>
<a href="depth.html#storage">Compression</a><a href="reports.html#f293">Name recall</a></nav></aside></div>
<h2 class="challenge" id="studies">Experiment reports</h2>
<p>Each report gives the test, controls, observed limits and reproduction steps.
All results use open probes. The closed exam stayed sealed.</p>
<div class="jump"><label for="query">Find a study</label>
<input type="search" id="query" size="30" placeholder="Try roles, story or F263">
<span aria-live="polite" id="count"></span><a href="experiments.tsv">Study manifest</a></div>
<ol class="list">''')
    for n,row in studies.items():
        name = escape(title(row,files))
        pieces.append(f'<li><a href="reports.html#f{n}"><b>F{n}</b><span>{name}</span></a></li>')
    pieces.append('''</ol></main>
<footer>Offline study · TinyStories · F257 onward. The examples come from saved predictions. No model runs in this page.</footer>
<script>
const results = '''+json.dumps(opening)+''';
const buttons=[...document.querySelectorAll('#compare button')];
function select(index){
 buttons.forEach((b,i)=>b.setAttribute('aria-pressed',String(i===index)));
 const seen=index%2===0;
 document.getElementById('lines').textContent='Location '+(index+1)+' was '+(seen?'present':'absent')+' during fitting of the full-passage readout.';
 for(const [i,key] of ['Direct','Expanded'].entries()){
   const n=100*results[key][index];
   document.getElementById(key.toLowerCase()).textContent=n.toFixed(2)+'%';
   document.querySelectorAll('#compare .fill')[i].style.width=n+'%';
 }
}
buttons.forEach((b,i)=>b.onclick=()=>select(i));
const input=document.getElementById('query'),all=[...document.querySelectorAll('.list li')];
function filter(){
 const q=input.value.trim().toLowerCase();
 for(const li of all)li.hidden=!li.innerText.toLowerCase().includes(q)&&!li.textContent.toLowerCase().includes(q);
 document.getElementById('count').textContent=all.filter(x=>!x.hidden).length+' of '+all.length;
}
input.addEventListener('input',filter); filter();
</script></body></html>''')
    return ''.join(pieces).encode()
