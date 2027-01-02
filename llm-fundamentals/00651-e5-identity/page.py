"""Render F651 from audited F650 and F651 artifacts. No reader or network needed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ORACLE = "6f06d13f82e08d3c4859a83f483527132fefb8d0e442a0088c26e41b18e5333d"
TOKENIZER = "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
CELLS = {"names":"New names · old verbs", "verbs":"Old names · new verbs",
         "old":"Old names · old verbs", "new":"New names · new verbs"}


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def audit(folder):
    doc = load(folder/"audit.json")
    for name, pin in doc["files"].items():
        check(digest(folder/name)==pin, name)
    return doc


def collect(cell, old, new, before, after, banks, words, tok):
    ref = old["cells"][cell]
    run = new["cells"][cell]
    arms = ("Open","Actors","RawPool","RawSoft")
    scores = [a["scores"][m] for a,m in zip((ref,ref,run,run),arms)]
    prior = run["scores"]["RawPrior"]
    check(all(prior[k]==scores[0][k] for k in ("rows","panels","role","distinct_complete"))
          and run["successful_panels"]["RawPrior"]==ref["successful_panels"]["Open"],"baseline")
    text, original, oracle = [banks[cell+"_"+m] for m in ("Text","Open","Actors")]
    learned = words[cell+"_RawPool"]
    keep = [1,2,3,4,5,7]
    check(all(np.array_equal(v[:,keep],original[:,keep]) for v in (oracle,learned))
          and np.array_equal(oracle[:,[0,6]],text[:,[0,6]]),"actor intervention")
    summary = []
    for m,v,score in zip(arms,(original,oracle,learned,None),scores):
        correct = None
        if v is not None:
            correct = int((v[:,[0,6]]==text[:,[0,6]]).all(1).sum())
            check(correct==(ref if m in arms[:2] else run)["words"][m]["actors"],"ordered names")
        summary.append(dict(names=correct,**{k:score[k] for k in ("role","rows","panels","distinct_complete")}))
    events = {}
    counts = np.zeros((4,128,2),dtype=int)
    for a,b in zip(before,after,strict=True):
        check(all(a[k]==b[k] for k in ("event","gold","suffix","address","role","panel")),"pairing")
        p,i,r = a["panel"],a["address"]["Soft"],a["role"]
        preds = [source["pred"][m] for source,m in zip((a,a,b,b),arms)]
        counts[:,p,r] += np.array([v==a["gold"] for v in preds])
        if i not in events:
            def decode(arr):
                return tok.decode(arr[i].tolist(),skip_special_tokens=False).rstrip()
            check(decode(text)==a["event"],"source string")
            events[i] = dict(id=i,event=a["event"],panel=p,
                             inputs=[decode(v) for v in (original,oracle,learned)] +
                                    ["[vector]"+tok.decode(learned[i,1:6].tolist())+" [vector]."],
                             hit=[bool(np.array_equal(v[i,[0,6]],text[i,[0,6]])) for v in (original,learned)],
                             answers=[None,None])
        record = events[i]
        answer = [a["gold"],*preds]
        check(record["answers"][r] in (None,answer),"repeat")
        record["answers"][r] = answer
    check(len(events)==384 and len(before)==1024,"coverage")
    for index,score in enumerate(scores):
        check(counts[index].sum(0).tolist()==score["role"] and
              int((counts[index].sum(1)==8).sum())==score["panels"],"answers")
    for row in events.values():
        row["solved"] = counts[:,row["panel"],:].sum(1).tolist()
    return dict(title=CELLS[cell],metrics=summary,examples=[events[i] for i in range(384)],
                comparisons=run["extra"]["RawPool"],
                questions=[next(a["suffix"] for a in before if a["role"]==r) for r in range(2)])


def render(oracle,out,qwen):
    check(digest(oracle/"audit.json")==load(out/"qualification.json")["oracle_sha256"]==ORACLE,"oracle pin")
    check(digest(qwen/"tokenizer.json")==TOKENIZER,"tokenizer pin")
    tok = Tokenizer.from_file(str(qwen/"tokenizer.json"))
    old,new = audit(oracle),audit(out)
    before,after = [load(d/"test.json")["cells"] for d in (oracle,out)]
    data = {}
    with np.load(oracle/"banks.npz") as banks,np.load(out/"words.npz") as words:
        for c in CELLS:
            data[c] = collect(c,old,new,before[c]["rows"],after[c]["rows"],banks,words,tok)
    doc = dict(cells=data,passed=new["passed"],audit=digest(out/"audit.json"),oracle=ORACLE)
    return HTML.replace("@DATA@",json.dumps(doc,separators=(",",":")).replace("<","\\u003c"))


HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F651 · Who had the box?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f4ef;color:#182f34;font:16px/1.45 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:34px 18px}
h1,h2,p{margin:0 0 12px}h1{font:normal clamp(36px,6vw,64px)/1.1 Georgia,serif}
h2{font-size:22px;margin-top:22px}p{max-width:85ch}
small,.note{font-size:14px;color:#475f61}.tag{letter-spacing:.12em;font-weight:bold;font-size:12px;color:#05675c;margin-bottom:12px}
select,button{font:inherit;max-width:100%;color:inherit;border:1px solid #bacac7;border-radius:7px;background:white;padding:8px;cursor:pointer}
button:hover{background:#e4f2ed}button:disabled{opacity:.4}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:14px 0}
article{--ink:#436083;background:white;padding:16px;border-radius:10px;border-top:4px solid var(--ink);min-width:0}
article:nth-child(2){--ink:#835494}article:nth-child(3){--ink:#007666;background:#e0f3eb}
article:nth-child(4){--ink:#9c5515}h3{font-size:17px;color:var(--ink);margin:0 0 6px}
label{font-size:14px;font-weight:bold}nav{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.row{display:flex;justify-content:space-between;gap:5px;font-size:14px;flex-wrap:wrap}
b,output{font-variant-numeric:tabular-nums}progress{display:block;width:100%;height:10px;accent-color:var(--ink);margin:2px 0 10px}
#delta,#source{padding:14px 16px;border-left:4px solid #007666;background:#fff}
.yes{color:#006352}.no{color:#a43124}hr{border:0;border-top:1px solid #ccd5d1;margin:22px 0}
code{overflow-wrap:anywhere}summary{cursor:pointer}#answers p{min-height:48px}
@media(max-width:880px){.grid{grid-template-columns:repeat(2,1fr);gap:7px}article{padding:11px}}
@media(max-width:530px){main{padding:18px 10px}.row,h3{font-size:13px}.row{gap:1px}article{padding:9px}#filter{width:100%}#answers p{min-height:85px;font-size:14px}small{font-size:12px}}
</style>
<main>
<div class="tag">F651 &nbsp; / &nbsp; FROZEN QWEN · OWNERSHIP</div>
<h1>Who had the box?</h1>
<p>How much can a reader recover by fixing just the names? Compare the original reconstruction with true names, learned words and continuous name vectors. The other six tokens stay fixed, even when the verb is wrong.</p>
<nav><label for="cell">Vocabulary</label><select id="cell"></select><small id="status"></small></nav>
<div id="metrics" class="grid"></div>
<p class="note">Both names must appear in the correct order on each of 384 events. A panel requires all eight answers across two orders, two verbs and two questions. The 128 scheduled panels include 96 distinct panels.</p>
<div id="delta"></div>
<hr>
<h2>Inspect a transfer</h2>
<p class="note">Filter by changes from the original to learned words. Each event appears once per filter, with its first scheduled panel. A name recovery means both names now match. A loss means at least one of two previously correct names is wrong.</p>
<nav><select aria-label="Event filter" id="filter"></select><button id="prev">← Back</button><output id="count"></output><button id="next">Next →</button></nav>
<p></p><div id="source"></div>
<div id="answers" class="grid"></div>
<p class="note">✓ matches the expected answer. A tie counts as incorrect. The oracle inserts both true names but leaves the reconstructed verb and preposition intact. Each [vector] marks a continuous name input. The reader receives its learned vector directly.</p>
<details><summary>How to read this comparison</summary>
<p>F650 provides the original F647 projection and the oracle intervention. F651 gives the name readout direct access to the E5 vector, alongside the frozen hidden layer. Learned words use the closest token among 81 training tokens. The reader stays frozen. All views here use raw vectors at supplied addresses.</p>
<p>The paired interval uses 20,000 bootstrap draws over 24 original name pairs. This is a repeated test with fixed sentence templates. Performance on unseen vocabularies or retrieval from unknown addresses remains open.</p>
<div id="hash"></div></details></main>
<script>
const D=@DATA@, $=id=>document.getElementById(id)
const esc=v=>String(v??'Tie').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
const labels=['Original','Oracle names','Learned words','Continuous']
const row=(a,b)=>'<div class="row"><span>'+a+'</span><b>'+b+'</b></div>'
const bar=(label,n,d)=>row(label,n===null?'No tokens':n+'/'+d)+'<progress value="'+(n??0)+'" max="'+d+'" aria-label="'+label+'" '+(n===null?'style="visibility:hidden"':'')+'></progress>'
const grid=fn=>labels.map((m,i)=>'<article><h3>'+m+'</h3>'+fn(i)+'</article>').join('')
let c,list,j
function eventView(){
 const e=list[j]
 $('count').textContent=(j+1)+' / '+list.length
 $('prev').disabled=$('next').disabled=list.length<2
 $('source').innerHTML='<small>Address '+e.id+' · Panel '+e.panel+'</small><h2 style="margin:4px 0 8px">'+esc(e.event)+'</h2>'+e.answers.map((a,k)=>'<div>'+esc(c.questions[k].split('?')[0])+'? <b>'+esc(a[0])+'</b></div>').join('')
 $('answers').innerHTML=grid(i=>'<p>'+esc(e.inputs[i])+'</p>'+e.answers.map((a,k)=>{
  const ok=a[0]===a[i+1]
  return row(k?'After':'Before','<span class="'+(ok?'yes':'no')+'">'+esc(a[i+1])+(ok?' ✓':' ×')+'</span>')
 }).join('')+row('Panel',e.solved[i]+'/8'))
}
function update(){
 c=D.cells[$('cell').value]
 $('status').textContent=$('cell').value==='names'?'Primary test · '+(D.passed?'passed':'failed'):'Secondary comparison'
 $('metrics').innerHTML=grid(i=>{
 const x=c.metrics[i]
 return bar('Both names',x.names,384)+bar('Answers',x.rows,1024)+bar('Panels',x.panels,128)+row('Before',x.role[0]+'/512')+row('After',x.role[1]+'/512')+row('Distinct panels',x.distinct_complete+'/96')
 })
 const gained=c.examples.filter(e=>!e.hit[0]&&e.hit[1]).length
 const lost=c.examples.filter(e=>e.hit[0]&&!e.hit[1]).length
 const p=c.comparisons.prior,ci=p.diff.ci95.map(x=>(100*x).toFixed(1))
 $('delta').innerHTML='<b>Learned words vs original</b> · '+gained+' name pairs recovered, '+lost+' lost.<br>'+p.gained+' panels gained, '+p.lost+' lost and '+p.retained+' kept.<br><small>Change in complete panels '+(100*p.diff.point).toFixed(1)+' percentage points · 95% paired interval ['+ci.join(', ')+']</small>'
 const groups={'Names recovered':e=>!e.hit[0]&&e.hit[1],'Names lost':e=>e.hit[0]&&!e.hit[1],'Still a name error':e=>!e.hit[0]&&!e.hit[1],'Answer recovered':e=>e.answers.some(a=>a[0]!==a[1]&&a[0]===a[3]),'Answer lost':e=>e.answers.some(a=>a[0]===a[1]&&a[0]!==a[3]),'All events':()=>true}
 const sets=Object.entries(groups).map(([k,f])=>[k,c.examples.filter(f)]).filter(([k,s])=>s.length)
 $('filter').replaceChildren(...sets.map(([k,s],i)=>new Option(k+' ('+s.length+')',i)))
 $('filter').onchange=()=>{list=sets[$('filter').value][1];j=0;eventView()}
 $('filter').onchange()
}
$('next').onclick=()=>{j=(j+1)%list.length;eventView()}
$('prev').onclick=()=>{j=(j+list.length-1)%list.length;eventView()}
$('hash').innerHTML='F650 audit <code>'+D.oracle+'</code><br>F651 audit <code>'+D.audit+'</code>'
for(const [k,v] of Object.entries(D.cells))$('cell').add(new Option(v.title,k))
$('cell').onchange=update
update()
</script></html>"""


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("html",type=Path,nargs="?")
    parser.add_argument("--qwen",type=Path,default=Path("/tmp/frozen590/Qwen2.5-3B-Instruct"))
    args = parser.parse_args()
    (args.html or args.out/"index.html").write_text(render(args.oracle,args.out,args.qwen),encoding="utf-8")
