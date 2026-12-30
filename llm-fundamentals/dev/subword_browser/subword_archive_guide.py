"""Build an offline comparison of the nine saved F322 writer and reader pairs.

python -B subword_archive_guide.py --data DATA --pin F322_SHA -o archive.html
Use --batch DIR for locally staged numbered folders. Requires NumPy.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np


MODELS = ('Old','Eight','Dual')
FOLDERS = {257:'corpus',259:'slots',311:'recheck',314:'dose',320:'tworeaders',322:'backread'}
N, K, VOCAB = 16384, 8, 10000
FEATURED = 457                  # One-based F259 row, chosen for a visible within-word error.
LIMIT = 1_750_000


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def folder(data,batch,n):
    if batch is not None:
        parent = Path(batch).expanduser()/str(n)
    else:
        base = Path(data).expanduser()
        if base.name!='llm-fundamentals' and not (base/'exp_00257').is_dir():
            base /= 'llm-fundamentals'
        parent = base/f'exp_{n:05}'
    return parent/('001_'+FOLDERS[n])


def checked(path,pin):
    require(isinstance(pin,str) and re.fullmatch('[0-9a-fA-F]{64}',pin),'Expected a SHA-256 for '+path.name)
    h = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):
            h.update(chunk)
    require(h.hexdigest()==pin.lower(),'Hash mismatch for '+str(path))
    return path


def report(path,pin):
    raw = checked(path/'verified.json',pin).read_bytes()
    require(raw==(path/'scores.json').read_bytes(),'Unverified scores in '+str(path))
    result = json.loads(raw)
    return result,json.loads(checked(path/'setup.json',result['setup']).read_bytes())


def sources(paths,pin):
    results,settings = {},{}
    results[322],cfg = report(paths[322],pin)
    settings[322] = cfg
    require(cfg['replayed'] is True and cfg['cross']==dict(Eight=1.,Dual=1.),'Changed replay checks')
    require(set(results[322]['raw'])==set(MODELS),'Unexpected writer files')
    for n in FOLDERS:
        if n==322:
            continue
        results[n],settings[n] = report(paths[n],cfg[f'f{n}'])
        for k in FOLDERS:
            ref = f'f{k}'
            if ref in settings[n]:
                require(settings[n][ref]==cfg[ref],f'F{n} does not match F{k}')
        if n!=259:  # F259 missed its own decision threshold. Its intact recordings are the input.
            require(results[n]['decision']=='success',f'Unverified F{n} input')
    require(cfg['device']==settings[259]['device'],'Old device changed')
    return results,settings


def valid_ids(a,shape):
    require(a.shape==shape and a.dtype==np.uint16 and a.max()<VOCAB,'Unexpected subword IDs')
    return a


def panel(paths,results,settings):
    vocab = json.loads(checked(paths[257]/'pieces.json',settings[257]['artifacts']['pieces.json']).read_bytes())
    words = [bytes.fromhex(h) for h in vocab]
    require(len(words)==len(set(words))==VOCAB and all(words),'Invalid subword table')
    stream = results[257]['splits']['report']
    text = np.fromfile(checked(paths[257]/'report.bin',stream['sha']),dtype='<u2')
    valid_ids(text,(stream['tokens'],))
    truth = text[120*np.arange(N)[:,None]+np.arange(K)]
    with np.load(checked(paths[259]/'Mean.npz',results[259]['updates']['Mean']['raw']),
                 allow_pickle=False) as f:
        require(f['ids'].dtype==np.int64 and np.array_equal(f['ids'],truth),'F259 text differs from report')
        wire = f['wire']
        original = valid_ids(f['pred'][:2],(2,N,K))
    with np.load(checked(paths[311]/'membership.npz',results[311]['raw']['membership']),
                 allow_pickle=False) as f:
        seen = f['windows']
        sampled = f['sampled259']
    require(seen.shape==sampled.shape==(N,) and seen.dtype==sampled.dtype==bool and
            seen.sum()==7637 and sampled.sum()==2626 and not (sampled&~seen).any(),'Invalid F311 partition')
    require(b''.join(words[i] for i in truth[FEATURED-1])==b' The slide went "whoosh"'
            and not seen[FEATURED-1],'Unexpected featured window')
    for key,mask in [('absent',~seen),('sampled',sampled),('present_only',seen&~sampled),
                     ('total',np.ones(N,bool))]:
        ok = (truth==original[0])[mask]
        score = dict(n=len(ok),tokens=ok.size,correct=int(ok.sum()),exact=int(ok.all(1).sum()))
        require(results[311]['phrases']['Mean'][key]==score,'F311 membership mismatch for '+key)
    return vocab,truth,wire,original,seen


def pack(a,fmt):
    return b64encode(np.ascontiguousarray(a,dtype=fmt).tobytes()).decode('ascii')


def encode(a,reference=None):
    """Use sparse corrections for near-perfect pairs. Otherwise give the 216
    most frequent IDs one byte each. A 216–255 prefix supplies the high byte
    for every other ID, keeping the page small without a decompression API.
    """
    flat = a.ravel()
    require(flat.dtype==np.uint16 and flat.max()<VOCAB,'Invalid ID stream')
    if reference is not None:
        require(a.shape==reference.shape,'Unaligned readings')
        delta = np.flatnonzero(flat!=reference.ravel())
        if len(delta)*6<len(flat):
            return dict(at=pack(delta,'<u4'),ids=pack(flat[delta],'<u2'))
    freq = np.bincount(flat,minlength=VOCAB)
    order = np.argsort(-freq,kind='stable')[:216]
    lookup = np.full(VOCAB,-1,dtype=int)
    lookup[order] = np.arange(len(order))
    rank = lookup[flat]
    rare = rank<0
    offsets = np.arange(len(flat))+np.cumsum(rare)-rare
    result = np.empty(int(len(flat)+rare.sum()),np.uint8)
    result[offsets] = np.where(rare,216+(flat>>8),rank)
    result[offsets[rare]+1] = flat[rare]&255
    return dict(table=pack(order,'<u2'),stream=pack(result,'u1'))


def scores(truth,reference,answer,donor,seen):
    require(np.array_equal(np.roll(answer,len(answer)//2,axis=0),donor),'Invalid donor readings')
    before = (truth==reference).all(1)
    hits = truth==answer
    after = hits.all(1)
    def tally(mask):
        return dict(n=int(mask.sum()),tokens=int(hits[mask].sum()),exact=int(after[mask].sum()),
                    donor=int((truth[mask]==donor[mask]).sum()),
                    agreement=int((reference[mask]==answer[mask]).sum()),
                    fixed=int((~before&after&mask).sum()),damaged=int((before&~after&mask).sum()))
    return dict(absent=tally(~seen),present=tally(seen),all=tally(np.ones_like(seen)))


def read_writer(path,writer,truth,wire,original,seen,result):
    encoded,counts = {},{}
    with np.load(checked(path/(writer+'.npz'),result['raw'][writer]),allow_pickle=False) as f:
        raw = f['wire']
        require(raw.shape==(N,1024) and raw.dtype==np.uint8,'Unexpected wire')
        vectors = np.ascontiguousarray(raw).view('<f2').reshape(-1,256).astype(float)
        require(np.all(np.abs((vectors*vectors).sum(1)-1)<=.002),'Invalid vectors')
        if writer=='Old':
            require(np.array_equal(wire,raw) and np.array_equal(f['Old'],original[0]) and
                    np.array_equal(f['Old_donor'],original[1]),'Old bytes or original predictions differ')
        # Repeated bytes must produce identical greedy choices.
        _,first,index = np.unique(np.ascontiguousarray(raw).view('V1024').reshape(-1),
                                  return_index=True,return_inverse=True)
        for reader in MODELS:
            answer = valid_ids(f[reader],truth.shape)
            donor = valid_ids(f[reader+'_donor'],truth.shape)
            require(np.array_equal(answer,answer[first[index]]),'Inconsistent duplicate readings')
            counts[reader] = scores(truth,original[0],answer,donor,seen)
            require(counts[reader]==result['views'][writer][reader],writer+' to '+reader+' totals differ')
            encoded[reader] = encode(answer,truth)
    return encoded,counts


def collect(data,pin,batch=None):
    paths = {n:folder(data,batch,n) for n in FOLDERS}
    reports,settings = sources(paths,pin)
    vocab,truth,wire,original,seen = panel(paths,reports,settings)
    result = reports[322]
    readings,counts = {},{}
    for writer in MODELS:
        readings[writer],counts[writer] = read_writer(paths[322],writer,truth,wire,original,seen,result)
    require(counts==result['views'],'Unrecognized results')
    primary = counts['Old']['Dual']['absent']
    require(primary['exact']==8733 and primary['fixed']==258 and primary['damaged']==2 and
            counts['Dual']['Old']['absent']['exact']==0 and result['decision']=='success',
            'Unexpected F322 headline')
    return dict(pieces=vocab,truth=encode(truth),present=pack(np.packbits(seen,bitorder='little'),'u1'),
                models=list(MODELS),readings=readings,views=counts,featured=FEATURED,pin=pin.lower())


PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Who can read the archive? · Subword studies</title>
<style>__CSS__</style>
<noscript><style>.interactive{display:none!important}#matrix button{pointer-events:none}</style></noscript>
</head>
<body>
<header><div class="frame">
<nav><a class="brand" href="index.html"><i aria-hidden="true"></i>Subword studies</a>
<div><a href="#test">How it works</a> &nbsp; <a href="reports.html#f322">Read F322 ↗</a></div></nav>
<div class="intro">
<div class="kicker">F322 · Eight subwords per message</div>
<h1>Who can read the archive?</h1>
<p>Dual recovered <b>8,733 of 8,747</b> old messages whose complete phrases were absent from the original
training stream. In reverse, the old reader recovered <b>none</b> of Dual’s messages on those same phrases.</p>
</div>
</div></header>
<main class="frame">
<noscript>Enable JavaScript for the examples. The table below shows exact readings on absent phrases.</noscript>
<div class="pair">
<section id="choose">
<div class="kicker">01 · Choose a direction</div>
<h2>Writer → reader</h2>
<p>Choose a cell to see how many phrases the reader copied perfectly. One wrong subword costs the entire phrase.</p>
<label class="interactive" for="group">Original training stream</label>
<select class="interactive" id="group">
<option value="absent">Absent · 8,747 phrases</option>
<option value="present">Present · 7,637 phrases</option>
<option value="all">All · 16,384 phrases</option>
</select>
<table id="matrix">
<caption>__CAPTION__</caption>
<thead><tr><th scope="col">Reader ↓</th><th scope="col">Old</th><th scope="col">Eight</th><th scope="col">Dual</th></tr></thead>
<tbody>__MATRIX__</tbody>
</table>
<div class="interactive" id="choice">
<div class="line"><strong id="path"></strong><button id="reverse">⇄ Reverse</button></div>
<p id="tally" aria-live="polite"></p>
</div>
<p class="small"><b>Old</b> is the original F259 model. <b>Eight</b> practiced copying text with
eight random replacements per 64 training IDs. <b>Dual</b> also practiced reading messages made by Old.</p>
</section>
<section id="examples" class="interactive">
<div class="kicker">02 · Inspect a phrase</div>
<h2>Read the same words</h2>
<p>“Repaired” means Old missed a phrase from its own archive and the selected pair got it right.
“Damaged” means the opposite.</p>
<label for="result">Compared with Old → Old</label>
<div class="query">
<select id="result"></select>
<input id="search" aria-label="Search original phrases" type="search" placeholder="Text or #457" autocomplete="off" maxlength="96">
</div>
<div class="line steps"><button id="prev" aria-label="Previous phrase">←</button>
<span id="counter" role="status"></span>
<button id="next" aria-label="Next phrase">→</button></div>
<p id="empty" hidden>No matches. Clear the search or choose another group.</p>
<article id="phrase">
<div class="line"><strong id="where"></strong><span id="status"></span></div>
<div id="readings"></div>
<p class="key"><span class="wrong">Underlined</span> pieces are wrong. <span class="fixed">Green</span>
marks a correct replacement for Old’s error.</p>
<details id="tokens"><summary>Compare all eight subword IDs</summary>
<table id="diff"><thead></thead><tbody></tbody></table>
<p class="small">Numbers identify the subwords. A dot (·) marks a space, ↵ a line break, ␉ a tab.
Isolated bytes that do not form text appear in hexadecimal.</p></details>
<details id="donor"><summary>What if the message came from another row?</summary>
<p class="small" id="damage"></p>
<div id="other"></div></details>
</article>
<div class="shortcuts"><button id="repair">See a repair</button><button id="loss">See a loss</button></div>
</section>
</div>
<section id="test">
<div class="kicker">What this checks</div>
<h2>One direction at a time</h2>
<div class="pair notes">
<div><h3>How much changed?</h3>
<p>On the 8,747 absent phrases, Old read 8,477 of its own messages perfectly. Dual repaired 258
of Old’s misses and damaged two. Eight recovered zero from those same old bytes, even though it read
8,746 of its own messages. Every reader was frozen during this comparison.</p>
<p>The earlier <a href="reports.html#f320">marker test</a> scored one position per vocabulary ID.
Here an error at any position costs the entire phrase. Frequent words get more chances to appear.</p></div>
<div><h3>What does “absent” mean?</h3>
<p><a href="reports.html#f311">F311</a> searched the original training stream for each exact sequence
of eight consecutive IDs. A row marked absent had no match. Shorter fragments can recur and random
replacements during training can create new sequences.</p>
<p>The 16,384 rows are fixed windows from open text. We keep repeated rows and use the same targets
in both directions. Each reader gets two half-precision vectors totaling 1,024 bytes, without
the text or a writer label.</p></div>
</div>
<details><summary>Sources and scope</summary>
<p>The page displays saved predictions from <a href="reports.html#f322">F322</a>.
The builder checks the original bytes against <a href="reports.html#f259">F259 Mean</a>, uses
<a href="reports.html#f257">F257</a> for text and <a href="reports.html#f311">F311</a> for membership,
and compares <a href="reports.html#f314">Eight</a> and <a href="reports.html#f320">Dual</a>.
Rows and token positions count from one. The builder recounts all nine pairs and their unrelated-message controls.</p>
<p>This result concerns one family of readers and one archive of eight-ID messages.
It leaves compatibility after multiple revisions and at greater message lengths untested.</p>
<p class="small">F322 verified.json SHA-256<br><code>__HASH__</code></p></details>
</section>
<footer><a href="index.html">← All studies</a><a href="#choose">Back to the comparison ↑</a></footer>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>__SCRIPT__</script>
</body>
</html>'''


CSS = r'''
:root{
 color-scheme:light;--ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
 --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--rust:#9c371f;--sand:#f9e8dc;--lemon:#f8e77d;
 --sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;
 --mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:1rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.52 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin-inline:auto}
a{color:var(--sea);text-underline-offset:.23em;text-decoration-thickness:1px}
a:hover{color:var(--rust)}
:focus-visible{outline:3px solid #4876cf;outline-offset:3px}
header{background:var(--deep);color:#fbfcfa}
nav,footer,.line,.brand,.shortcuts{display:flex;gap:.5rem 1rem;align-items:center;flex-wrap:wrap;justify-content:space-between}
nav{padding:1.25rem 0;border-bottom:1px solid #405366;font-size:.88rem}
header a{color:inherit}header a:hover{color:var(--lemon)}
.brand{font-size:1.06rem;font-weight:750;text-decoration:none;gap:.7rem}
.brand i{width:1.4rem;height:1.3rem;transform:skewX(-12deg);border-left:.56rem solid #93e5c7;border-right:.56rem solid var(--lemon)}
.intro{padding:clamp(1.6rem,3.5vw,2.7rem) 0}
.kicker{font-size:.77rem;color:var(--sea);font-weight:770;letter-spacing:.105em;text-transform:uppercase}
.intro .kicker{color:#94e5c7}
h1,h2{font-family:var(--serif);font-weight:500;line-height:1.045;letter-spacing:-.033em}
h1{margin:.7rem 0 1rem;font-size:clamp(2.45rem,6vw,4.65rem)}
h2{font-size:clamp(2rem,3.7vw,2.75rem);margin:.6rem 0 1rem}
h3{font-size:1.08rem;line-height:1.25;margin:.7rem 0 .4rem;font-weight:690}
p{max-width:75ch;margin:.65rem 0 1.1rem}
.intro p{max-width:72ch;font-size:clamp(1.04rem,2vw,1.19rem);color:#dce9f1;margin:.85rem 0 0}
.intro b{color:#fff}
main{padding-top:clamp(1.6rem,3vw,2.7rem)}
.pair{display:grid;grid-template-columns:45fr 55fr;gap:clamp(1.3rem,3vw,2.6rem);align-items:start}
#examples{padding:clamp(1rem,2vw,1.55rem);background:var(--paper);border-radius:.85rem;border:1px solid var(--line)}
#choose{padding-top:clamp(1rem,2vw,1.55rem)}
#test{margin-top:2.3rem;padding:2.4rem 0;border-block:1px solid var(--line)}
#examples p,#choose p{font-size:.93rem}
.small,#examples .small,#choose .small,#examples .key{color:var(--sub);font-size:.85rem}
button,input,select{border:1px solid #a0b2bd;background:var(--paper);color:var(--ink);font:inherit;
 font-size:.9rem;font-weight:620;padding:.46rem .68rem;border-radius:.4rem;max-width:100%;min-height:2.55rem}
input{font-weight:500}
select,input{width:100%}
button,select,summary{cursor:pointer}
button:hover:enabled{border-color:var(--sea);background:var(--mist)}
button:disabled{opacity:.48;cursor:default}
label,summary{font-size:.93rem;font-weight:710}
label{display:block;margin-bottom:.25rem}
details{margin-top:.8rem}
summary{color:var(--sea)}
table{width:100%;table-layout:fixed;border-spacing:.34rem;border-collapse:separate;text-align:center;overflow-wrap:anywhere}
caption{text-align:right;margin:1rem 0 .25rem;color:var(--sub);font-size:.84rem;font-weight:650}
th,td{padding:0}
th{font-size:.88rem}
th:first-child{text-align:left}
#matrix{margin-top:.2rem}
#matrix th:first-child{width:20%}
#matrix button{padding:.65rem .05rem;width:100%;border:1px solid var(--line);line-height:1.25;font-weight:500}
#matrix b{display:block;font-size:clamp(1rem,2.05vw,1.35rem);letter-spacing:-.025em}
#matrix small{display:block;font-size:.8rem}
.meter{display:block;margin:.55rem .5rem 0;height:.31rem;background:#dbe5ea;border-radius:.14rem;overflow:hidden}
.meter i{height:100%;display:block;background:var(--sea)}
#matrix button[aria-pressed=true]{background:var(--sea);color:white;border-color:var(--sea)}
[aria-pressed=true] .meter{background:#175453}
[aria-pressed=true] .meter i{background:#9ae9cc}
#choice{margin-top:1rem;padding:.85rem 1rem;border-radius:.6rem;background:var(--mist);color:#06413e}
#choice p{margin:.45rem 0 .15rem}
#path{font-size:1.07rem}
.query{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:.4rem}
.steps{margin:.72rem 0;font-size:.88rem;gap:.3rem}
.steps button{font-size:1rem}
article>.line{border-block:1px solid var(--line);padding:.55rem 0;font-size:.88rem}
#status{font-weight:650}
#readings .line,#other .line{margin:.8rem 0 .18rem;font-size:.84rem;color:var(--sub)}
.sample{font:1.39rem/1.36 var(--serif);white-space:pre-wrap;overflow-wrap:anywhere}
.wrong{color:var(--rust);background:var(--sand);text-decoration:underline 2px;text-underline-offset:.14em}
.fixed{color:var(--sea);background:var(--mist);font-weight:650}
#diff{margin-top:.4rem;font-size:.86rem;text-align:right;border-collapse:collapse}
#diff td,#diff th{padding:.35rem .2rem;vertical-align:top;border-bottom:1px solid var(--line)}
#diff th:first-child{width:9%}
#diff small{display:block;color:var(--sub)}
#diff td.ok{background:var(--mist)}
#diff td.bad{background:var(--sand);color:var(--rust)}
code{font-family:var(--mono);overflow-wrap:anywhere}
.shortcuts{margin-top:1rem;justify-content:start;gap:.5rem}
.shortcuts button{background:#edf2f4}
footer{padding:1.7rem 0 3rem;font-size:.91rem}
@media(max-width:830px){
 .pair{grid-template-columns:1fr}
 #choose{padding-top:0}
 #matrix button{padding:.45rem .05rem}
 #matrix b{font-size:1.24rem}
 .notes{gap:.3rem}
}
@media(max-width:480px){
 .frame{width:calc(100% - 1.5rem)}
 #examples{padding:.8rem}
 .query{grid-template-columns:1fr}
 #matrix b{font-size:1rem}
 #matrix small,th{font-size:.78rem}
 #diff,#diff th{font-size:.74rem}
 #diff td,#diff th{padding:.26rem .09rem}
 #diff th:first-child{width:6%}
 .sample{font-size:1.2rem}
 .line,.shortcuts{gap:.3rem}
 .shortcuts button{font-size:.82rem}
}
'''


SCRIPT = r'''
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('payload').textContent);
const names=data.models;
const N=16384, K=8;
const fmt=n=>n.toLocaleString('en-US');
const pct=(x,y)=>(100*x/y).toFixed(2)+'%';
const bytes=s=>Uint8Array.from(atob(s),ch=>ch.charCodeAt(0));
function unpack(s,size){
  const view=new DataView(bytes(s).buffer);
  const out=size===2?new Uint16Array(view.byteLength/2):new Uint32Array(view.byteLength/4);
  for(let i=0;i<out.length;i++) out[i]=size===2?view.getUint16(i*2,true):view.getUint32(i*4,true);
  return out;
}
function decode(block,source){
  if(block.at!==undefined){
    const dest=source.slice(),index=unpack(block.at,4),values=unpack(block.ids,2);
    index.forEach((pos,i)=>dest[pos]=values[i]);
    return dest;
  }
  const table=unpack(block.table,2),stream=bytes(block.stream);
  const out=new Uint16Array(N*K);
  let j=0;
  for(let i=0;i<out.length;i++){
    const tag=stream[j++];
    out[i]=tag<216?table[tag]:(tag-216)*256+stream[j++];
  }
  if(j!==stream.length) throw Error('Incomplete archive');
  return out;
}
function element(parent,tag,text,style){
  const node=document.createElement(tag);
  if(text!==undefined) node.textContent=text;
  if(style) node.className=style;
  parent.appendChild(node);
  return node;
}
const decoder=new TextDecoder('utf-8',{fatal:true,ignoreBOM:true});
const asHex=n=>'\\x'+n.toString(16).padStart(2,'0');
const words=data.pieces.map(hex=>{
  const raw=Uint8Array.from(hex.match(/../g),s=>parseInt(s,16));
  try{
    return decoder.decode(raw).replace(/[\x00-\x08\x0b-\x1f\x7f]/g,ch=>asHex(ch.charCodeAt(0)));
  }catch{return Array.from(raw,asHex).join('')}
});
function visible(id){
  return words[id].replaceAll(' ','·').replaceAll('\n','↵').replaceAll('\t','␉');
}
const membership=bytes(data.present);
const present=i=>(membership[i>>3]&(1<<(i&7)))!==0;
const truth=decode(data.truth);
const line=(ids,i)=>ids.subarray(K*i,K*(i+1));
const original=Array.from({length:N},(_,i)=>Array.from(line(truth,i),id=>words[id]).join('').toLowerCase());
const pairs={};
for(const w of names){
  pairs[w]={};
  for(const r of names){
    const ids=decode(data.readings[w][r],truth);
    const hits=new Uint8Array(N);
    for(let i=0;i<ids.length;i++) if(ids[i]===truth[i]) hits[i>>3]++;
    pairs[w][r]={ids,hits};
  }
}
const labels={all:'All phrases',fixed:'Repaired',damaged:'Damaged',right:'Both exact',miss:'Both missed'};
const old=pairs.Old.Old;
let writer='Old',reader='Dual',row=data.featured-1,scope='fixed',matches=[];
const current=()=>pairs[writer][reader];
const eligible=i=>$('group').value==='all'||present(i)===($('group').value==='present');
const title=(w,r)=>w+' → '+r;
function category(i){
  const before=old.hits[i]===K,after=current().hits[i]===K;
  return before?(after?'right':'damaged'):(after?'fixed':'miss');
}
function selectPair(w,r){
  if(w!==writer||r!==reader) scope='all';
  writer=w;reader=r;
  refresh();
}
function refresh(){
  const group=$('group').value;
  const stats=data.views[writer][reader][group];
  $('matrix').caption.textContent='Writers across columns · Exact out of '+fmt(stats.n);
  for(const btn of document.querySelectorAll('#matrix button')){
    const {writer:w,reader:r}=btn.dataset;
    const s=data.views[w][r][group];
    btn.setAttribute('aria-pressed',String(w===writer&&r===reader));
    btn.setAttribute('aria-label',w+' writes, '+r+' reads, '+fmt(s.exact)+' of '+fmt(s.n)+' exact');
    btn.querySelector('b').textContent=fmt(s.exact);
    btn.querySelector('small').textContent=pct(s.exact,s.n);
    btn.querySelector('i').style.width=pct(s.exact,s.n);
  }
  $('path').textContent=title(writer,reader);
  $('reverse').disabled=writer===reader;
  $('tally').textContent=fmt(stats.exact)+' of '+fmt(stats.n)+' whole phrases correct. Across individual positions, '+
    pct(stats.tokens,stats.n*K)+' correct with the real message and '+pct(stats.donor,stats.n*K)+' with an unrelated one.';
  const counts={all:0,fixed:0,damaged:0,right:0,miss:0};
  for(let i=0;i<N;i++) if(eligible(i)){counts.all++;counts[category(i)]++}
  if(!counts[scope]) scope='all';
  $('result').replaceChildren();
  for(const [key,label] of Object.entries(labels)){
    const option=element($('result'),'option',label+' · '+fmt(counts[key]));
    option.value=key;
    option.disabled=!counts[key];
  }
  $('result').value=scope;
  filter();
}
function filter(){
  const q=$('search').value.toLowerCase();
  const wanted=/^#\d+$/.test(q)?Number(q.slice(1))-1:null;
  matches=[];
  for(let i=0;i<N;i++){
    if(!eligible(i)||(scope!=='all'&&category(i)!==scope)) continue;
    if(wanted===null?original[i].includes(q):i===wanted) matches.push(i);
  }
  if(!matches.includes(row)) row=matches[0]??-1;
  render();
}
function sample(parent,name,ids,source,mark=false){
  const header=element(parent,'div',undefined,'line');
  element(header,'b',name);
  const text=element(parent,'div',undefined,'sample');
  let hits=0;
  for(let j=0;j<K;j++){
    const id=ids[j],target=truth[row*K+j],ok=id===target;
    if(ok) hits++;
    const style=source?'':!ok?'wrong':mark&&old.ids[row*K+j]!==target?'fixed':'';
    const piece=element(text,'span',words[id],style);
    piece.title='Position '+(j+1)+' · '+visible(id)+' #'+id;
  }
  if(!source) element(header,'span',hits+' / 8');
}
function render(){
  const n=matches.length;
  $('prev').disabled=$('next').disabled=n<2;
  $('counter').textContent=n?fmt(matches.indexOf(row)+1)+' of '+fmt(n):'0 matches';
  $('empty').hidden=!!n;
  $('phrase').hidden=!n;
  if(!n) return;
  $('where').textContent='Row '+fmt(row+1)+' · '+(present(row)?'Present':'Absent');
  $('status').textContent=labels[category(row)];
  const target=line(truth,row);
  const routes=[['Old','Old'],[writer,reader],[reader,writer]];
  const selected=[];
  for(const [w,r] of routes){
    const name=title(w,r);
    if(!selected.some(v=>v.name===name))
      selected.push({name,ids:line(pairs[w][r].ids,row),active:w===writer&&r===reader});
  }
  const columns=[{name:'Original',ids:target},...selected];
  const container=$('readings');
  container.replaceChildren();
  for(const [i,c] of columns.entries()){
    sample(container,c.name+(c.active?' · Selected':''),c.ids,i===0,i>0);
  }
  const table=$('diff');
  table.tHead.replaceChildren();
  const header=element(table.tHead,'tr');
  element(header,'th','#');
  for(const c of columns) element(header,'th',c.name);
  const body=table.tBodies[0];
  body.replaceChildren();
  for(let j=0;j<K;j++){
    const tr=element(body,'tr');
    element(tr,'th',j+1);
    for(const [i,c] of columns.entries()){
      const id=c.ids[j];
      const cell=element(tr,'td',undefined,!i?'':id===target[j]?'ok':'bad');
      element(cell,'code',visible(id));
      element(cell,'small','#'+id);
    }
  }
  const other=(row+N/2)%N;
  $('damage').textContent='Shift every recording by 8,192 rows. The reader now receives row '+fmt(other+1)+
    '. We still score against the original phrase in row '+fmt(row+1)+'.';
  $('other').replaceChildren();
  sample($('other'),'Other source',line(truth,other),true);
  sample($('other'),title(writer,reader),line(current().ids,other),false);
}
function move(step){
  if(!matches.length) return;
  row=matches[(matches.indexOf(row)+step+matches.length)%matches.length];
  render();
}
function example(key){
  writer='Old';reader='Dual';scope=key;
  $('group').value='absent';
  $('search').value='';
  row=key==='fixed'?data.featured-1:-1;
  refresh();
  $('examples').scrollIntoView();
}
for(const btn of document.querySelectorAll('#matrix button'))
  btn.onclick=()=>selectPair(btn.dataset.writer,btn.dataset.reader);
$('reverse').onclick=()=>selectPair(reader,writer);
$('group').onchange=()=>{$('search').value='';refresh()};
$('result').onchange=()=>{scope=$('result').value;$('search').value='';filter()};
$('search').oninput=()=>{
  if(/^#\d+$/.test($('search').value)){
    $('group').value='all';scope='all';refresh();
  }else filter();
};
$('prev').onclick=()=>move(-1);
$('next').onclick=()=>move(1);
$('repair').onclick=()=>example('fixed');
$('loss').onclick=()=>example('damaged');
refresh();
'''


def matrix(views):
    rows = []
    for reader in MODELS:
        cols = []
        for writer in MODELS:
            stat = views[writer][reader]['absent']
            selected = str(writer=='Old' and reader=='Dual').lower()
            percent = f'{stat["exact"]/stat["n"]:.2%}'
            cols.append(f'''<td><button data-writer="{writer}" data-reader="{reader}" aria-pressed="{selected}">
            <b>{stat['exact']:,}</b><small>{percent}</small>
            <span class="meter"><i style="width:{percent}"></i></span></button></td>''')
        rows.append(f'<tr><th scope="row">{reader}</th>'+''.join(cols)+'</tr>')
    return ''.join(rows)


def html(data):
    require(re.fullmatch('[0-9a-f]{64}',data['pin']),'Invalid result digest')
    blocks = dict(CSS=CSS,SCRIPT=SCRIPT,HASH=data['pin'],MATRIX=matrix(data['views']),
                  CAPTION='Writers across columns · Exact out of 8,747',
                  DATA=json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<',r'\u003c'))
    page = re.sub(r'__([A-Z]+)__',lambda m:blocks[m[1]],PAGE)
    require(len(page.encode('utf-8'))<=LIMIT,'Archive page exceeds size limit')
    return page


def main(argv=None):
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data',type=Path,help='archived research directory')
    source.add_argument('--batch',type=Path,help='locally staged numbered folders')
    parser.add_argument('--pin',required=True,help='F322 verified.json SHA-256')
    parser.add_argument('-o','--output',type=Path,required=True,help='write the archive guide to this HTML file')
    args = parser.parse_args(argv)
    out = args.output
    if out.suffix.lower()!='.html' or out.name.lower() in {'index.html','reports.html','copy.html'} or out.is_symlink():
        parser.error('Choose a separate HTML page for the archive comparison')
    try:
        page = html(collect(args.data,args.pin,args.batch)).encode('utf-8')
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(page)
        print(f'{out} · {len(page):,} bytes · 9 pairs · {N:,} phrases · SHA-256 {sha256(page).hexdigest()}')
    except (OSError,ValueError,TypeError,KeyError,IndexError,EOFError,BadZipFile) as error:
        parser.error(str(error))


if __name__=='__main__':
    main()
