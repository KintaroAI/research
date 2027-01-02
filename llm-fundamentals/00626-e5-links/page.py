"""F626. Offline inspection of frozen rankings, questions and paragraph titles."""
from hashlib import sha256
import json
from pathlib import Path
import sys


ARMS = ("Flat", "Question", "Link", "Shift")
SOURCE = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"


def check(ok, name):
    if not ok:
        raise ValueError(name)


def payload(sources, out):
    def load(name):
        return json.loads((out/name).read_text())

    def lines(path):
        with path.open() as f:
            yield from map(json.loads, f)

    source = sources/"musique/musique_ans_v1.0_dev.jsonl"
    ranks = out/"ranks.jsonl"
    audit, summary, work = map(load, ("audit.json","summary.json","work.json"))
    hashes = audit["sha256"]
    check(sha256(source.read_bytes()).hexdigest() == hashes["musique"] == SOURCE and
          sha256(ranks.read_bytes()).hexdigest() == hashes["ranks"] == summary["ranks_sha256"]
          == work["ranks_sha256"] and
          sha256((out/"summary.json").read_bytes()).hexdigest() == hashes["summary"], "inputs")
    rows = []
    for raw,r,s in zip(lines(source), lines(ranks), lines(out/"scores.jsonl"), strict=True):
        key, rank = r["case"], r["ranking"]
        check(key == raw["id"] == s["case"] and rank == s["ranking"], (key, "alignment"))
        titles = [p["title"] for p in raw["paragraphs"]]
        gold = [i for i,p in enumerate(raw["paragraphs"], 1) if p["is_supporting"]]
        check(gold == sorted(s["gold"]) and 2 <= len(gold) <= 4, (key, "evidence"))
        order = r["order"]
        check(sorted(order) == list(range(1,len(titles)+1)) and order[:4] == rank["Flat"],
              (key,"original positions"))
        win = {}
        for a in ARMS:
            ids = rank[a]
            win[a] = set(gold) <= set(ids)
            check(len(set(ids)) == len(ids) == 4 and ids[0] == order[0] and set(ids) <= set(order)
                  and win[a] == s["scores"][a]["all"], (key, a, "selection"))
        removed = sorted(set(gold) & (set(rank["Flat"])-set(rank["Link"])))
        entered = sorted(set(rank["Link"])-set(rank["Flat"]))
        forward = [j for i,j in s["links"] if i == order[0] and j in entered]
        reverse = [i for i,j in s["links"] if j == order[0] and i in entered]
        repeated = [j for j in rank["Link"] if any(titles[j-1] == titles[i-1] for i in removed)]
        change = int(win["Link"])-int(win["Flat"])
        check(set(entered) <= set(r["linked"]) and all(i in gold and j in gold for i,j in s["links"])
              and s["changes"]["forward_gain"] == (change > 0 and bool(forward)), (key,"links"))
        # Whitelist text fields. The IDs are one-based positions in this question's pool.
        needed = set(gold).union(*rank.values(), r["linked"], r["asked"])
        rows.append(dict(id=key, question=raw["question"], gold=gold, rank=rank, change=change,
                         titles={i:titles[i-1] for i in needed}, original={i:order.index(i)+1 for i in needed},
                         linked=r["linked"], asked=r["asked"], forward=forward, reverse=reverse,
                         removed=removed, entered=entered, repeated=repeated, win=win))
    check(len(rows) == len({r["id"] for r in rows}) == audit["cases"] == 2417, "coverage")
    for k,n in ((2,1252),(3,760),(4,405),(0,2417)):
        cohort = [r for r in rows if not k or len(r["gold"]) == k]
        check(len(cohort) == n, (k,"cohort"))
        for a in ARMS:
            total = (summary["strata"][str(k)] if k else summary["totals"])[a]
            check(sum(r["win"][a] for r in cohort) == total["all"] and
                  sum(bool(set(r["gold"]) & set(r["rank"][a])) for r in cohort) == total["any"],
                  (a,k,"counts"))
    for a,pair in summary["paired"].items():
        for arm,ref,field in (("Link",a,"gained"),(a,"Link","lost")):
            check(sum(r["win"][arm] and not r["win"][ref] for r in rows) ==
                  pair[field] == audit["paired"][a][field], (a,field))
    losses = [r for r in rows if r["change"] < 0]
    gains = [r for r in rows if r["change"] > 0]
    check((len(gains), len(losses), sum(bool(r["forward"]) for r in gains),
           sum(len(r["gold"]) == 4 and r["win"]["Link"] for r in rows)) ==
          (209,7,197,9), "gain or four-hop counts")
    check(all(len(r["entered"]) == len(r["removed"]) == 1 and
              r["entered"][0] not in r["gold"] for r in losses) and
          sum(bool(r["repeated"]) for r in losses) == 4 and
          sum(r["original"][r["removed"][0]] == 4 for r in losses) == 6 and
          sum(r["rank"]["Flat"][0] in r["gold"] for r in losses) == 3, "loss audit")
    check(summary["passed"] and all(p["ci95_pp"][0] > 0 for p in summary["paired"].values()),
          "paired comparison")
    return dict(rows=rows, report=summary, cost=work["summary"], reads=audit["reads"])


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F626 · Following names through memory</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f5ef;color:#183341;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,92%);margin:auto;padding:2.1rem 0 3rem}
h1,h2,h3{line-height:1.17;letter-spacing:-.032em}
h1{font-size:clamp(2rem,4.4vw,3.1rem);margin:.38em 0}
h2{font-size:clamp(1.4rem,3vw,1.85rem);margin:1.32em 0 .5em}
h3{font-size:1.08rem;margin:.4em 0;letter-spacing:-.01em}
p{max-width:93ch;margin:.55em 0 .95em}
.tag{font-size:.77rem;color:#06675c;letter-spacing:.14em;text-transform:uppercase;font-weight:770}
.note,small,footer{font-size:.91rem;color:#475e6b}
button,select{font:inherit;color:inherit;max-width:100%;min-width:0;border:1px solid #9ab2b3;
 background:white;cursor:pointer;padding:.54rem .67rem;border-radius:.5rem}
button:disabled{opacity:.55;cursor:default}
button:hover:enabled{border-color:#00645b}
:focus-visible{outline:3px solid #b55222;outline-offset:3px}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:1rem 0}
#cards button{padding:1rem;text-align:left;border:1px solid #d2dfdc;line-height:1.38}
#cards [aria-pressed=true]{box-shadow:0 0 0 2px #087566}
#cards strong{font-size:2rem;color:#006559}
#cards button:nth-child(2) strong{color:#963913}
#cards small{display:block;margin-top:.22rem}
.controls,nav{display:flex;gap:.65rem;flex-wrap:wrap;align-items:end}
.controls{margin:.9rem 0}
label,nav,summary{font-size:.91rem;font-weight:670}
label{display:grid;gap:.28rem;min-width:0;max-width:100%}
#example{background:#e5ede9;padding:1.1rem;border-radius:.86rem;overflow-wrap:anywhere}
#question{font-size:1.32rem;line-height:1.32}
#decision{border-left:4px solid #12665d;padding-left:.72rem}
#gold{display:flex;flex-wrap:wrap;gap:.35rem;margin:.65rem 0;align-items:baseline}
#gold span{background:white;border:1px solid #3c8373;border-radius:.45em;padding:.18rem .5rem;font-size:.92rem}
#lists{grid-template-columns:1fr 1fr}
article{background:white;border-radius:.68rem;padding:.86rem}
article h3{display:flex;gap:.45em;justify-content:space-between;flex-wrap:wrap;margin:0 0 .65em}
article h3 small{font-size:.87rem}
ol{padding:0;margin:0;list-style:none}
li{display:flex;align-items:baseline;gap:.5rem;margin:.26rem 0;padding:.32rem .43rem;
 border-radius:.36rem;font-size:.93rem;background:#f6f7f7}
li b{white-space:nowrap;font-size:.82rem}
li span{flex:1}
li em{font-size:.75rem;font-style:normal;font-weight:680}
.hit{background:#d4f1e4;color:#064e40}
.enter{box-shadow:inset 3px 0 #00705e}
.lose{color:#893315;background:#ffe1d5}
article p{margin:.63rem 0 .1rem;font-size:.9rem}
#ranks{display:grid;grid-template-columns:1fr 1fr;gap:.6rem}
#ranks article{font-size:.91rem}
#ranks p{margin:.2rem 0}
#ranks b{display:block}
.panel{background:white;border:1px solid #dce3e0;border-radius:.72rem;overflow:auto;margin:.8rem 0}
table{border-collapse:collapse;width:100%;white-space:nowrap;text-align:right;font-size:.92rem}
th,td{padding:.64em .84em;border-bottom:1px solid #e1e8e5}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#e3ede9}
tbody tr:last-child>*{border-bottom:0}
tr.Link>*,tr.Link th:first-child{background:#d9f0e6;color:#004d41}
summary,a{color:#006355;cursor:pointer}
summary{padding:.6em 0}
details{border-top:1px solid #cddcd7;margin:1rem 0}
footer{border-top:1px solid #cddcd7;margin-top:2rem;padding-top:1rem}
@media(max-width:760px){
 main{padding-top:1.4rem}
 .grid,#lists,#ranks{grid-template-columns:1fr;gap:.55rem}
 #cards button,#example,article{padding:.76rem}
 #cards strong{font-size:1.58rem}
 #question{font-size:1.14rem}
 label{flex:1 1 14rem}
 td,th{padding:.53em;font-size:.88rem}
}
</style>
<main>
<div class="tag">F626 &nbsp; / &nbsp; MuSiQue evidence retrieval</div>
<h1>Can the first paragraph lead to the next?</h1>
<p><b>Following names raised complete retrieval from 633 to 835 of 2,417 questions.</b>
We kept the first E5 result and promoted titles mentioned in its body but absent from the question.
All methods had the same candidate paragraphs and returned four.</p>
<div id="cards" class="grid">
<button><strong>+209</strong> gains<small>197 followed a labeled dependency from the first paragraph.</small></button>
<button><strong>−7</strong> losses<small>Every loss displaced one required paragraph with a non-gold result.</small></button>
<button><strong>9 / 405</strong> four-hop hits<small>Link found at least one source in 379 cases, but rarely found all four.</small></button>
</div>
<p class="note">Select a group above to inspect its questions. The net gain was 202 complete returns,
or 8.36 percentage points. Evidence labels score retrieval only. No reader answered the questions.</p>

<h2>Inspect a return</h2>
<div class="controls">
<label>Group<select id="group"></select></label>
<label>Question ID<select id="choice"></select></label>
<nav aria-label="Browse questions"><button id="back">← Previous</button><button id="next">Next →</button></nav>
</div>
<section id="example" aria-live="polite">
<div id="caption" class="note"></div>
<h3 id="question"></h3>
<div id="gold"><b>Gold paragraphs</b></div>
<p id="decision"></p>
<div class="grid" id="lists"></div>
<div id="ranks"></div>
</section>
<p class="note">Numbers identify paragraphs in the question’s pool. Lists run from highest to lowest rank.
Gold marks required evidence. Identical titles can point to different paragraphs.
We checked dependency directions against the dataset annotations only after freezing all rankings.</p>

<h2>Why did seven complete returns disappear?</h2>
<p>Six lost the fourth E5 result. One lost the third. Four kept a different paragraph with
exactly the same title as the one they lost. Three losses began with a gold paragraph and
four began with a different one. <button id="losses">Inspect all seven →</button></p>
<h2>How often did all the evidence fit?</h2>
<div id="totals" class="panel"></div>
<p>Flat found at least one required paragraph on 2,273 questions. Link did so on 2,272.
The gain came from completing more sets of evidence. With four required paragraphs,
an incorrect first result leaves too little room for the full set.</p>
<div class="controls"><label>Break down results<select id="stratum">
<option value="all">All questions</option><option value="2">Two required</option>
<option value="3">Three required</option><option value="4">Four required</option>
<option value="yes">First paragraph is gold</option><option value="no">First paragraph is outside gold</option>
</select></label></div>
<div id="detail" class="panel"></div>
<p class="note">All requires every gold paragraph in the first four. Any needs one. First counts a gold
paragraph at rank one. The first paragraph stays fixed in every comparison.</p>

<h2>Does the particular name matter?</h2>
<p><b>Flat</b> keeps the original E5 ranking. <b>Question</b> promotes titles mentioned in the question.
<b>Shift</b> keeps Link’s original selections from Flat in the same slots and replaces only
new arrivals with other eligible titles. It makes the same number of promotions.</p>
<div id="paired" class="panel"></div>
<p class="note">Each comparison measures Link minus the other method. Every lower bound exceeds zero.
Intervals use 20,000 paired resamples of 2,410 normalized question clusters.
This is one open panel with all candidates already scored.</p>
<details><summary>Search work and cached CPU times</summary>
<p id="work"></p>
<div id="cost" class="panel"></div>
<p class="note">Timings are in microseconds with E5 embeddings cached. The combined pass orders
all candidates and computes the title-based alternatives together. It excludes title preparation.
The unmodified Flat lookup was timed separately.</p></details>
<footer>Frozen E5-base-v2 · MuSiQue-Ans development split · No answer scoring</footer>
</main>
<script>
const {rows,report,cost,reads}=PAYLOAD
const $=id=>document.getElementById(id)
const num=v=>v.toLocaleString('en-US')
const methods=['Flat','Question','Link','Shift']
const html=(data,fn)=>data.map(fn).join('')
const escapeText=txt=>{const el=document.createElement('span');el.textContent=txt;return el.innerHTML}
const name=(r,i)=>'#'+i+' '+(r.titles[i]||'Untitled')
const names=(r,ids)=>ids.map(i=>name(r,i)).join(', ')
const groupings=[
 ['Gains over Flat',r=>r.change===1],
 ['Losses against Flat',r=>r.change===-1],
 ['Four-hop successes',r=>r.gold.length===4&&r.win.Link],
 ['Four-hop misses',r=>r.gold.length===4&&!r.win.Link],
 ['Gains with a forward link',r=>r.change===1&&r.forward.length],
 ['Gains without a forward link',r=>r.change===1&&!r.forward.length],
 ['Losses with a repeated title',r=>r.change===-1&&r.repeated.length],
 ['Gold added, still incomplete',r=>!r.win.Link&&r.entered.some(i=>r.gold.includes(i))],
 ['All two-hop questions',r=>r.gold.length===2],
 ['All three-hop questions',r=>r.gold.length===3],
 ['All four-hop questions',r=>r.gold.length===4],
 ['All questions',()=>true]
].map(([label,test])=>[label,rows.filter(test)])
let cases=[],position=0
function explain(r){
 const first=r.rank.Flat[0], added=r.entered.filter(i=>r.gold.includes(i))
 const intro='The first result (#'+first+') '+(r.gold.includes(first)?'is in':'is outside')+' the gold set. '
 const action=added.length?'Following its references recovered '+names(r,added)+'. ':
  r.entered.length?'Link brought in '+names(r,r.entered)+', outside the gold set. ':'No new paragraph entered the first four. '
 const lost=r.removed.length?'Link displaced '+names(r,r.removed)+'. ':''
 const extra=r.repeated.length?'Another paragraph with the same title remained at '+r.repeated.map(i=>'#'+i).join(' and ')+'. ':
   r.forward.length?'The move from #'+first+' to #'+r.forward.join(', #')+' follows a labeled dependency. ':
   r.reverse.length?'The move reverses a labeled dependency. ':''
 return intro+action+lost+extra
}
function show(i){
 position=i
 const r=cases[i]
 $('choice').selectedIndex=i
 $('back').disabled=i===0
 $('next').disabled=i===cases.length-1
 $('caption').textContent=(i+1)+' of '+num(cases.length)+' · '+r.id+' · '+r.gold.length+' required'
 $('question').textContent=r.question
 $('gold').innerHTML='<b>Gold paragraphs</b>'+html(r.gold,k=>'<span>'+escapeText(name(r,k))+'</span>')
 $('decision').textContent=explain(r)
 $('lists').innerHTML=html(['Flat','Link'],a=>{
   const missing=r.gold.filter(k=>!r.rank[a].includes(k))
   const items=html(r.rank[a],(k,j)=>{
     const gold=r.gold.includes(k),lost=a==='Flat'&&r.removed.includes(k),enter=a==='Link'&&r.entered.includes(k)
     const tag=[gold?'Gold':'',lost?'Dropped':'',enter?'From rank '+r.original[k]:'',j===0?'First':''].filter(Boolean).join(' · ')
     return '<li class="'+(lost?'lose':gold?'hit':'')+(enter?' enter':'')+'"><b>#'+k+'</b><span>'+
       escapeText(r.titles[k]||'Untitled')+'</span><em>'+tag+'</em></li>'
   })
   return '<article><h3>'+a+' · selected<small>'+(r.gold.length-missing.length)+' / '+r.gold.length+
    ' gold</small></h3><ol>'+items+'</ol><p><b>'+(missing.length?'Missing #'+missing.join(', #'):'Complete')+'</b></p></article>'
 })
 $('ranks').innerHTML=html(['Question','Shift'],a=>'<article><b>'+a+' · '+(r.win[a]?'complete':'incomplete')+
   '</b><p>Selected '+r.rank[a].map(k=>'#'+k).join(', ')+'</p><p>'+escapeText(
    a==='Question'?(r.asked.length?'Titles in the question include '+names(r,r.asked):'No eligible title in the question'):
      (r.entered.length?'Substituted '+names(r,r.rank.Shift.filter(k=>!r.rank.Flat.includes(k))):'No promotion to replace'))+'</p></article>')
}
function group(i){
 $('group').selectedIndex=i
 cases=groupings[i][1]
 $('choice').replaceChildren()
 cases.forEach((r,j)=>$('choice').add(new Option((j+1)+' · '+r.id,j)))
 Array.from($('cards').children).forEach((el,k)=>el.setAttribute('aria-pressed',String(k===i)))
 show(0)
}
function table(id,caption,head,data){
 $(id).innerHTML='<table aria-label="'+caption+'"><thead><tr>'+html(head,h=>'<th scope="col">'+h+'</th>')+
  '</tr></thead><tbody>'+html(data,([a,...cells])=>'<tr class="'+(a==='Link'?'Link':'')+'"><th scope="row">'+a+'</th>'+
    html(cells,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function detail(){
 const b=$('stratum').value
 const t=b==='all'?report.totals:report.strata[b]||report.by_anchor[b==='yes'?'1':'0']
 table('detail','Evidence by question group',['Method','Questions','All','Any','First','Complete rate'],
   methods.map(a=>[a,num(t[a].n),num(t[a].all),num(t[a].any),num(t[a].first),(100*t[a].all/t[a].n).toFixed(1)+'%']))
}
function summary(){
 table('totals','Complete retrieval by number required',['Method','All /2,417','Two /1,252','Three /760','Four /405'],
   methods.map(a=>[a,report.totals[a].all,...[2,3,4].map(k=>report.strata[k][a].all)]))
 table('paired','Link against each control',['Link vs','Gained','Lost','Net questions','Net points','95% interval in points'],
   Object.entries(report.paired).map(([a,p])=>[a,p.gained,p.lost,'+'+p.net,'+'+(100*p.net/rows.length).toFixed(2),
    p.ci95_pp.map(x=>'+'+x.toFixed(2)).join(' to ')]))
 $('work').textContent=num(reads)+' window comparisons covered '+num(cost.sums.addresses)+' addresses. The extra pass checked '+
  num(cost.sums.checks)+' candidate addresses and read '+num(cost.sums.anchor_bytes)+' bytes in first paragraphs.'
 const labels={flat:'Flat lookup',titles:'Title preparation',full_order:'Full ranking',follow:'Title matches and controls',combined:'Full ranking and alternatives'}
 table('cost','Cached lookup times',['Work','p50 µs','p95 µs'],Object.entries(labels).map(([k,v])=>[v,...cost.us[k].map(t=>t.toFixed(2))]))
}
groupings.forEach(([label,items],i)=>$('group').add(new Option(label+' ('+num(items.length)+')',i)))
Array.from($('cards').children).forEach((el,i)=>el.onclick=()=>group(i))
$('group').onchange=()=>group($('group').selectedIndex)
$('choice').onchange=()=>show($('choice').selectedIndex)
$('losses').onclick=()=>{group(1);$('group').focus()}
$('next').onclick=()=>show(position+1)
$('back').onclick=()=>show(position-1)
$('stratum').onchange=detail
summary()
detail()
group(0)
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python page.py SOURCES OUT")
    sources, out = map(Path, sys.argv[1:])
    raw = json.dumps(payload(sources,out), separators=(",",":"),allow_nan=False)
    (out/"index.html").write_text(HTML.replace("PAYLOAD",raw.replace("<",r"\u003c")), encoding="utf-8")
