"""Read the 512 paired name interventions directly from F293, F301 and F323 evidence."""
from hashlib import sha256
from io import BytesIO
import json

import numpy as np

ROUTES = dict(All='Full', Both='Both2Exact', Recent='Recent2Exact', Located='Located2Exact')
READERS = ('Exact','Mean','Eight','Dual')
LABELS = ('Open all eight','Search for two','Take the last two','Supply the correct location')


def check(ok):
    if not ok:
        raise ValueError('inconsistent name evidence')


def collect(root,studies):
    def signed(i,name,h):
        payload = (root/studies[i]['path']/name).read_bytes()
        check(sha256(payload).hexdigest()==h)
        return payload

    def read(i,name,*keys):
        z = signed(i,name+'.npz',studies[i]['result']['raw'][name])
        with np.load(BytesIO(z),allow_pickle=False) as a:
            return [a[k] for k in keys]

    for i in (257,293,301,323):
        setup = json.loads(signed(i,'setup.json',studies[i]['result']['setup']))
        if i==257:
            vocab = json.loads(signed(i,'pieces.json',setup['artifacts']['pieces.json']))
        elif i==323:
            check(all(setup[f'f{k}']==studies[k]['digest'] for k in (257,293,301)))
    pieces = [bytes.fromhex(s) for s in vocab]
    check(len(pieces)==10000)

    def text(ids):
        return b''.join(pieces[int(j)] for j in ids).decode('utf8','replace')

    x,cues,labels = read(293,'examples','context','cues','labels')
    check(x.shape==(512,2,544) and cues.shape==(512,) and labels.shape==(512,2,2))
    check(np.array_equal(x[:,0]!=x[:,1],np.arange(544)==cues[:,None]))
    check(cues.min()>=0 and cues.max()<512)
    check(np.array_equal(labels[:,0],labels[:,1]))
    addresses, = read(301,'orders','Both')
    check(addresses.shape==(1,3072,8) and (np.sort(addresses,axis=-1)==np.arange(8)).all())
    addresses = np.sort(addresses[0,-1024:,:2].reshape(512,2,2),axis=2)
    body = {'Exact':x[:,:,:512]}
    for k in READERS[1:]:
        ids, = read(323,k,'ids')
        check(ids.shape==(3072,8,64) and ids.max()<10000)
        body[k] = ids[-1024:].reshape(512,2,512)
    report = {}
    margins = {}
    for route,baseline in ROUTES.items():
        report[route],margins[route] = {},{}
        for k in READERS:
            i,name = (301,baseline) if k=='Exact' else (323,k+route)
            scores, = read(i,'results-'+name,'names')
            row = studies[i]['result']['stats'][name]
            check(scores.shape==(1,512,2,2) and np.isfinite(scores).all())
            # Both versions have the same candidate order. Positive supports the expected option.
            delta = (scores[0,:,:,0]-scores[0,:,:,1])*np.array([1,-1])
            count = int((delta>0).all(1).sum())
            check(count==row['paired'])
            report[route][k] = dict(count=count,bits=row.get('bits'))
            margins[route][k] = delta.tolist()
    cases = []
    for i,c in enumerate(cues):
        names = [text([v]).strip() for v in labels[i,0]]
        check(names==[text([v]).strip() for v in x[i,:,c]] and names[0]!=names[1])
        before = text(x[i,0,max(0,c-7):c])
        after = text(x[i,0,c+1:c+8])
        tail = text(x[i,0,-16:])
        copies = {k:[[text([v]),bool(v==x[i,j,c])] for j,v in enumerate(body[k][i,:,c])]
                  for k in READERS}
        cases.append(dict(block=int(c//64),names=names,before=before,after=after,tail=tail,
                          distance=int(543-c),copies=copies,selected=addresses[i].tolist()))
    return dict(report=report,cases=cases,margins=margins)


def page(header,data):
    rows = []
    for r,label in zip(ROUTES,LABELS,strict=True):
        values = data['report'][r]
        cells = ''.join(f'<td>{v["count"]} <small>{format(v["bits"],".4f") if v["bits"] else "—"}</small></td>'
                        for v in values.values())
        rows.append(f'<tr id="row-{r}"><td>{label}</td>{cells}</tr>')
    encoded = json.dumps(data,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    return (header+BODY.replace('<!--ROWS-->',''.join(rows))+SCRIPT.replace('DATA_HERE',encoded)).encode()


BODY = """
<main>
<style>
#table table{width:100%}#table tr.current td{background:#e9f2ee}
#table td small{display:block;font-size:.79rem}
.grid .card{min-width:0;overflow-wrap:anywhere}
#settings{display:flex;flex-wrap:wrap;gap:1.2rem;padding:1em 0}
#settings label{font-size:.89rem;font-weight:600;min-width:0;display:block}
#settings select{display:block;margin-top:6px;font-weight:400}
blockquote{font:1.35rem/1.55 Georgia,serif;margin:.65rem 0 1.45rem;white-space:pre-wrap;overflow-wrap:anywhere}
mark{background:#d4ebe0;color:#0b473e;font-weight:bold}
#cases{align-items:center;gap:10px}#cases input{width:5rem}
.blocks{display:grid;grid-template-columns:repeat(8,1fr);gap:3px;margin:12px 0 1.2em}
.blocks span{text-align:center;font-weight:600;font-size:.86rem;line-height:2.3;border:1px solid #bbc7c7;border-radius:4px}
.blocks .selected{background:#03665e;color:#fff;border-color:#03665e}
.blocks .source{outline:2px solid #ba4e22;outline-offset:2px}
.votes{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.votes strong{display:block;font:1.7rem/1.5 Georgia,serif}
.good{color:#00675e}.bad{color:#a13c14}#ending{margin-bottom:5px}
#interactive section>.card{margin-bottom:1rem}#change{font-size:1.14rem;margin-top:1.1rem}
.intro{max-width:760px}.hero{padding-bottom:.6rem}
</style>
<section class="hero">
<p class="kicker">F323 · The next word</p>
<h1>Which name comes next?</h1>
<p>Change just one earlier name. Can the same frozen language model change its answer both ways?
Try opening every message, then let the search choose just two.</p></section>
<div id="settings">
<label>Earlier passages<select id="route"><option value="All">Open all eight</option>
<option value="Both">Search for two</option><option value="Recent">Take the last two</option>
<option value="Located">Supply the location</option></select></label>
<label>Read from<select id="reader"><option value="Eight">Eight replacements</option>
<option value="Mean">Original model</option><option value="Dual">Dual reader</option>
<option value="Exact">Exact text</option></select></label>
<label>Show cases<select id="filter"><option value="all">All 512 pairs</option>
<option value="skip">Skipped the clue</option><option value="lost">Read the clue incorrectly</option>
<option value="miss">Right clue, missed a name</option><option value="hit">Both choices correct</option></select></label>
</div>
<div id="cases" class="controls"><button id="prev">← Back</button><button id="next">Next →</button>
<label>Pair <input type="number" id="number" min="1" max="512" value="1"></label>
<span id="position" class="note"></span></div>
<div id="interactive" hidden>
<section aria-live="polite" aria-atomic="true">
<div class="card">
<p class="kicker" id="gap"></p><blockquote id="clue"></blockquote>
<p class="kicker">The same final 16 subwords in both versions</p>
<blockquote id="ending"></blockquote></div>
<p class="note">Each numbered box represents 64 earlier subwords. The orange outline marks the clue.
Green boxes enter the language model, followed by the same 32 recent subwords.</p>
<div class="grid" id="panels"></div>
<p id="change"></p></section></div>
<noscript>Enable JavaScript for individual pairs. The totals are below.</noscript>
<h2 class="challenge">All 512 pairs</h2>
<p class="intro">The top number counts pairs where the model preferred each name over the alternative
in the matching version. These are two-choice predictions. A smaller number below gives
bits per next token on 2,048 separate story passages. Lower is better for that number.</p>
<div class="tablewrap" id="table" tabindex="0"><table><thead>
<tr><th>Earlier passages</th><th>Exact text</th><th>Original model</th><th>Eight replacements</th><th>Dual reader</th></tr>
</thead><tbody><!--ROWS--></tbody></table></div>
<p class="intro">The search uses a synopsis-trained model and the last 16 tokens to rank earlier passages.
It may choose different passages when a name changes. Providing the location uses the known clue
and the latest other block. That option only exists on the name test. All 512 examples come
from an open panel used in earlier work. The original 64 IDs can be stored in 112 bytes,
compared with 1,024 per summary plus a separate search key where used.</p>
<a href="reports.html#f323">Read the experiment →</a>
</main><footer><a href="index.html">Back to the study</a> ·
<a href="reports.html#f301">Original search experiment</a></footer>
"""


SCRIPT = """
<script>
(()=>{
const data=DATA_HERE;
const $=id=>document.getElementById(id);
const route=$('route'),reader=$('reader'),filter=$('filter'),number=$('number');
const all=Array.from({length:8},(_,i)=>i);
const make=(tag,style,t)=>{
 const node=document.createElement(tag);
 node.className=style;
 if(t!==undefined) node.textContent=t;
 return node;
};
function selected(row,j){
 switch(route.value){
  case 'All': return all;
  case 'Both': return row.selected[j];
  case 'Recent': return [6,7];
  case 'Located': return row.block===7?[6,7]:[row.block,7];
 }
}
function category(i){
 const row=data.cases[i],answers=data.margins[route.value][reader.value][i];
 const copies=row.copies[reader.value];
 if(filter.value==='hit')return answers.every(x=>x>0);
 if([0,1].some(j=>!selected(row,j).includes(row.block)))return filter.value==='skip';
 if(copies.some(z=>!z[1]))return filter.value==='lost';
 return filter.value==='miss'&&answers.some(x=>x<=0);
}
function renderPair(i){
 const row=data.cases[i],names=row.names;
 const pair=data.margins[route.value][reader.value][i];
 const copies=row.copies[reader.value];
 const main=$('panels');main.replaceChildren();
 $('gap').textContent=row.distance+' subwords between the clue and the prediction';
 $('clue').replaceChildren('…'+row.before,make('mark','',' '+names.join(' / ')),row.after+'…');
 $('ending').textContent='…'+row.tail+' ____';
 for(let j=0;j<2;j++){
  const active=selected(row,j),copied=active.includes(row.block),won=pair[j]>0;
  const panel=make('section','card');
  panel.append(make('h3','','Earlier name · '+names[j]));
  const blocks=make('div','blocks');
  for(const k of all){
   const src=k===row.block,read=active.includes(k);
   const cell=make('span',(src?'source ':'')+(read?'selected':''),k+1);
   cell.setAttribute('aria-label','Block '+(k+1)+(src?' with clue':'')+(read?' read':' skipped'));
   blocks.append(cell);
  }
  const name=won?names[j]:pair[j]===0?'Tie':names[1-j];
  const votes=make('div','votes');
  const a=make('div','note','At clue position');
  a.append(make('strong',copied&&copies[j][1]?'good':'bad',copied?copies[j][0].trim()||'Space':'Skipped'));
  const b=make('div','note','Preferred name');
  b.append(make('strong',won?'good':'bad',name));votes.append(a,b);
  let lead=Math.abs(pair[j]);
  const detail=lead?(lead<.005?'Less than 0.005':lead.toFixed(2))+' bits in favor of '+name:'Equal scores';
  panel.append(blocks,votes,make('small','',detail+'.'));main.append(panel);
 }
 const n=pair.filter(x=>x>0).length;
 const statement=['Neither choice was right.','Only one choice was right.','Both choices were right.'][n];
 const count=data.report[route.value][reader.value].count;
 $('change').textContent=statement+' This setting got '+count+' of 512 pairs right.';
}
let ids=[],pos=0;
function draw(){
 $('interactive').hidden=!ids.length;
 for(const k of ['prev','next'])$(k).disabled=ids.length<2;
 document.querySelectorAll('#table tr').forEach(el=>el.classList.toggle('current',el.id==='row-'+route.value));
 $('position').textContent=ids.length?(pos+1)+' of '+ids.length+' shown':'No matches. Try a different setting.';
 if(ids.length){number.value=ids[pos]+1;renderPair(ids[pos]);}
}
function update(){
 const prior=+number.value-1;
 ids=data.cases.map((_,i)=>i).filter(i=>filter.value==='all'||category(i));
 pos=Math.max(0,ids.indexOf(prior));draw();
}
for(const item of [route,reader,filter])item.addEventListener('change',update);
$('next').onclick=()=>{pos=(pos+1)%ids.length;draw()};
$('prev').onclick=()=>{pos=(pos+ids.length-1)%ids.length;draw()};
number.onchange=()=>{
 if(!number.value||!number.checkValidity())number.value=1;
 filter.value='all';update();
};
update();
})();
</script></body></html>"""
