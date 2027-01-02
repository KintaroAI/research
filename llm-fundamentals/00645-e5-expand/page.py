"""F645. Inspect frozen evidence and title changes locally after scoring."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ARMS = ("Link","Follow","Parallel","FollowShift","FollowRank","ParallelShift","ParallelRank")
READS = ("Follow","Parallel")
SOURCE = "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b"


def check(ok,where):
    if not ok:
        raise ValueError(where)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def lines(path):
    with path.open() as stream:
        yield from map(json.loads,stream)


def payload(sources,out):
    raw = sources/"musique/musique_ans_v1.0_dev.jsonl"
    audit,summary,work = [json.loads((out/name).read_text())
                          for name in ("audit.json","summary.json","work.json")]
    check(digest(raw)==SOURCE,"official source")
    for name in ("summary.json","ranks.jsonl","scores.jsonl","work.json"):
        check(digest(out/name)==audit["files"][name],name)
    for name in ("ranks","scores","work"):
        filename = name+(".json" if name=="work" else ".jsonl")
        check(summary[name+"_sha256"]==audit["files"][filename],name)
    check(work["ranks_sha256"]==summary["ranks_sha256"],"ranking")
    rows = []
    for case,r,s in zip(lines(raw),lines(out/"ranks.jsonl"),lines(out/"scores.jsonl"),strict=True):
        key,rank = case["id"],r["ranking"]
        check(key==r["case"]==s["case"] and rank==s["ranking"] and rank.keys()==set(ARMS),
              (key,"alignment"))
        titles = [p["title"] for p in case["paragraphs"]]
        gold = [i for i,p in enumerate(case["paragraphs"],1) if p["is_supporting"]]
        check(gold==sorted(s["gold"]) and 2<=len(gold)<=4 and
              sorted(r["order"])==list(range(1,len(titles)+1)),(key,"addresses"))
        win = {}
        for arm,hits in rank.items():
            win[arm] = set(gold)<=set(hits)
            check(len(set(hits))==len(hits)==4 and hits[0]==r["order"][0] and
                  set(hits)<=set(r["order"]) and win[arm]==s["scores"][arm]["all"],(key,arm))
        edges = s["links"]
        witness = win["Follow"] and not win["Parallel"] and (
            [r["order"][0],r["entrant"]] in edges and [r["entrant"],r["Follow"]["pick"]] in edges)
        check(witness==s["flags"]["chain"] and all(set(e)<=set(gold) for e in edges),
              (key,"dependency"))
        # Only the question and relevant titles are copied from the source text.
        trace = {arm:{k:r[arm][k] for k in ("source","matches","pick")} for arm in READS}
        needed = set(gold).union(*rank.values(),*(x["matches"] for x in trace.values()),
                                 (x["source"] for x in trace.values()))
        rows.append(dict(id=key,question=case["question"],gold=gold,rank=rank,win=win,trace=trace,
                         titles={i:titles[i-1] for i in needed},edges=edges,chain=witness,
                         victim=r["victim"],pool=len(r["pool"]),entrant=r["entrant"]))
    check(len(rows)==len({r["id"] for r in rows})==2417,"coverage")
    groups = {}
    for key,n in (("all",2417),("primary",1165),("2",1252),("3",760),("4",405)):
        group = summary["groups"][key]
        cohort = [r for r in rows if key=="all" or key==str(len(r["gold"])) or
                  (key=="primary" and len(r["gold"])>=3)]
        check(len(cohort)==group["n"]==n and
              sum(r["chain"] for r in cohort)==group["flags"]["chain"],(key,"cohort"))
        for arm in ARMS:
            check(sum(r["win"][arm] for r in cohort)==group["totals"][arm]["all"],(key,arm))
        for arm,refs in group["paired"].items():
            for ref,p in refs.items():
                for a,b,field in ((arm,ref,"gained"),(ref,arm,"lost")):
                    check(sum(r["win"][a] and not r["win"][b] for r in cohort)==p[field],
                          (key,a,b,field))
        groups[key] = {k:group[k] for k in ("totals","paired","clusters","n")}
    return dict(rows=rows,groups=groups,arms=ARMS,decision=summary["decision"],
                cost={k:work["summary"][k] for k in READS})


HTML = r"""<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F645 · Reading a second paragraph</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#183440;background:#f6f6ef;font:16px/1.48 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1190px;width:93%;margin:auto;padding:32px 0}
h1,h2,h3{line-height:1.2;letter-spacing:-.035em;margin:.55em 0}
h1{font-size:clamp(2rem,4.1vw,3.25rem)}
h2{font-size:1.62rem;margin-top:1.4em}
h3{font-size:1.13rem}
p{margin:.6em 0;max-width:93ch}
.tag{color:#006551;letter-spacing:.15em;font-size:.79rem;font-weight:750}
small,.hint,footer{color:#486171;font-size:.9rem}
button,input,select{border:1px solid #9db5b7;border-radius:.55rem;font:inherit;color:inherit;background:white;
padding:.54em .65em;min-width:0;max-width:100%}
button,select,summary{cursor:pointer}
button:disabled{opacity:.5;cursor:auto}
button:enabled:hover,button[aria-pressed=true]{border-color:#007361;box-shadow:0 0 0 1px #007361}
:focus-visible{outline:3px solid #a44716;outline-offset:3px}
.grid{display:grid;gap:.7rem;grid-template-columns:repeat(3,minmax(0,1fr))}
#cards{grid-template-columns:repeat(4,minmax(0,1fr));margin:1rem 0}
#cards button{padding:.8rem;text-align:left}
#cards strong{display:block;font-size:1.9rem;color:#006653}
#cards button:nth-child(2) strong,.bad{color:#963a17}
#filters,nav{display:flex;flex-wrap:wrap;gap:.7rem;align-items:end;margin:.85rem 0}
label{font-size:.91rem;font-weight:650;display:grid;gap:.2rem;min-width:0}
#searchLabel{flex:1 1 15rem}
#example{border-radius:1rem;background:#e3ede8;padding:1rem;overflow-wrap:anywhere}
#question{font-size:1.35rem;line-height:1.33}
#evidence{display:flex;flex-wrap:wrap;gap:.45rem;margin:1rem 0;align-items:baseline}
#evidence span{padding:.2rem .55rem;border-radius:.5rem;background:white;border:1px solid #5d9e89;font-size:.92rem}
article{background:white;padding:.85rem;border-radius:.7rem;min-width:0}
article h3{display:flex;flex-wrap:wrap;gap:.4rem;justify-content:space-between;margin-top:0}
article p{font-size:.89rem}
ol{margin:0;padding:0;list-style:none}
li{padding:.38rem .5rem;background:#f2f5f5;font-size:.91rem;margin:.25rem 0;border-radius:.4rem}
.hit{color:#074d3f;background:#d7f1e5}
.enter{box-shadow:inset 3px 0 #087465}
.lost{box-shadow:inset 3px 0 #b25326}
#controls{grid-template-columns:repeat(2,minmax(0,1fr))}
summary{padding:.8rem 0;color:#00644d;font-weight:650}
#caption{font-weight:650}
#notice{padding:1rem;background:#fff3dc;border-radius:.6rem}
#chooseLabel{flex:1 1 19rem}
table{width:100%;border-collapse:collapse;text-align:right;font-size:.92rem;white-space:nowrap}
.panel{overflow:auto;border-radius:.7rem;background:white;margin:.8rem 0}
th,td{padding:.6rem .8rem;border-bottom:1px solid #dae3df}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#e3ede8}
tr.focus>*{background:#d7f1e5!important}
footer{border-top:1px solid #c9dad5;margin-top:1.5rem;padding:1rem 0}
@media(max-width:820px){
.grid,#controls{grid-template-columns:1fr}
#cards{grid-template-columns:repeat(2,minmax(0,1fr))}
#example{padding:.75rem}
label{flex:1 1 10rem}
h2{font-size:1.35rem}
#question{font-size:1.16rem}
td,th{font-size:.85rem;padding:.48rem}
}
</style>
<main>
<header class="tag">F645 &nbsp; / &nbsp; MUSIQUE EVIDENCE RETRIEVAL</header>
<h1>Which paragraph should lead to the next?</h1>
<p id="lead"></p>
<p><b>Link</b> follows a name in the first E5 result and fills four slots. <b>Follow</b> reads the
highest-ranked newcomer. <b>Parallel</b> reads the original runner-up. Without a newcomer both
read the runner-up. Each can replace one unprotected fallback with a newly mentioned title.</p>
<h2 id="browse">Inspect questions</h2>
<div id="filters">
<label>Comparison<select id="pair"></select></label>
<label>Required sources<select id="scope"><option value="primary">Three or four · primary</option>
<option value="all">All questions</option><option value="2">Two</option>
<option value="3">Three</option><option value="4">Four</option></select></label>
<label>Outcome<select id="filter"><option value="switch">Different returns</option>
<option value="gain">Gains</option><option value="loss">Losses</option>
<option value="chain">Verified Follow chains</option><option value="drop">Required source dropped</option>
<option value="both">Both complete</option><option value="miss">Both incomplete</option>
<option value="all">All outcomes</option></select></label>
<label id="searchLabel">Find a question<input type="search" id="search" placeholder="Question text or ID"></label>
</div>
<div class="grid" id="cards"></div>
<p class="hint">Counts apply to this comparison, source count and search. Verified chains are Follow gains over Parallel
with both links confirmed by the dataset. Select that card to switch to Follow against Parallel.</p>
<nav aria-label="Browse questions">
<label id="chooseLabel">Jump to question<select id="choice"></select></label>
<button id="back">← Previous</button><button id="next">Next →</button><button id="reset">Reset</button></nav>
<p id="notice" hidden>No matching questions. Try a different outcome or reset the filters.</p>
<section id="example" aria-live="polite">
<div id="caption" class="hint"></div>
<h3 id="question"></h3><div id="evidence"></div><p id="path"></p>
<div class="grid" id="lists"></div>
<details id="compare"><summary>Inspect both controls for each read</summary><div class="grid" id="controls"></div></details>
</section>
<p class="hint">Numbers identify distinct paragraphs, including ones with the same title. Green rows are required evidence.
The vertical marker identifies an entrant or a displaced source. Only the question and titles are shown.
The ranker never saw the required addresses or dependency labels.</p>
<h2>How often did all required paragraphs fit?</h2>
<div id="totals" class="panel"></div>
<p><b>Shift</b> rotates the proposed destination halfway through the eligible titles. <b>Rank</b> chooses
the best E5 candidate in that pool. Both controls use exactly the same trigger and replacement slot as their source policy.</p>
<h2>Three- and four-source comparisons</h2>
<div id="contrasts" class="panel"></div>
<p class="hint" id="limits"></p>
<details><summary>Read budgets and selection</summary><p id="cost"></p></details>
<footer>Frozen E5-base-v2 · MuSiQue-Ans development split · Four returned paragraphs · Evidence only</footer>
</main>
<script>
const {rows,groups,arms,decision,cost}=PAYLOAD
const $=id=>document.getElementById(id)
const num=v=>v.toLocaleString('en-US')
const pretty=a=>a.replace(/(Shift|Rank)$/,' · $1')
const point=v=>(v>0?'+':'')+v.toFixed(2)
const title=(r,i)=>'#'+i+' '+(r.titles[i]||'Untitled')
const label=(a,b)=>pretty(a)+' vs '+pretty(b)
const pairs=Object.entries(groups.primary.paired).flatMap(([a,data])=>
 Object.entries(data).map(([b,p])=>[a,b,p]))
const names=(r,ids)=>ids.map(i=>title(r,i)).join(', ')
const items=(parent,tag,text,cls='')=>{
 const el=document.createElement(tag)
 el.textContent=text
 el.className=cls
 parent.append(el)
 return el
}
function table(id,head,data){
 const t=items($(id),'table','')
 const tr=t.createTHead().insertRow()
 head.forEach(k=>items(tr,'th',k).scope='col')
 const body=t.createTBody()
 for(const [key,...values] of data){
  const r=body.insertRow()
  if(key==='Follow'||key==='Follow vs Parallel')r.className='focus'
  items(r,'th',key).scope='row'
  for(const v of values)items(r,'td',v)
 }
}
const main=groups.primary
const p=main.paired.Follow.Parallel
const verdict=decision.inconclusive?'There were no distinct choices.':decision.passed?
 (decision.chain_specific?'Follow met both the retrieval and dependency criteria.':'Follow met only the retrieval criterion.'):
 'Follow missed the primary retrieval criterion.'
$('lead').textContent='On '+num(main.n)+' three- and four-source questions, Follow completed '+main.totals.Follow.all+
 ' evidence sets and Parallel completed '+main.totals.Parallel.all+'. Follow gained '+p.gained+' and lost '+p.lost+
 ' against Parallel. '+verdict
const strata=['primary','2','3','4','all']
table('totals',['Method',...strata.map((k,j)=>['Three or four','Two','Three','Four','Overall'][j]+' / '+num(groups[k].n))],
 arms.map(a=>[pretty(a),...strata.map(k=>num(groups[k].totals[a].all))]))
table('contrasts',['Comparison','Gained','Lost','Net','Both complete','95% interval, points'],
 pairs.map(([a,b,p])=>[label(a,b),p.gained,p.lost,p.net,p.common,p.ci95_pp.map(point).join(' to ')]))
$('limits').textContent='Intervals use 20,000 paired resamples of '+num(main.clusters)+
 ' normalized question clusters. Follow needed positive lower bounds against all four comparators and at least 835 completions overall. A chain claim also required more verified gains than losses to Parallel.'
$('cost').textContent='Per policy, '+num(cost.Follow.windows)+' E5 window scores, '+num(cost.Follow.second_reads)+
 ' additional body reads and '+num(cost.Follow.second_checks)+' additional title checks. Follow read '+
 num(cost.Follow.second_bytes)+' extra bytes and replaced '+cost.Follow.trigger+' paragraphs. Parallel read '+
 num(cost.Parallel.second_bytes)+' extra bytes and replaced '+cost.Parallel.trigger+
 ' paragraphs. A single replacement can rescue a miss only if all other evidence survives.'
for(const [a,b] of pairs)$('pair').add(new Option(label(a,b),a+'-'+b))
let cases=[],cursor=0
function show(index){
 const r=cases[index]
 $('notice').hidden=!!r
 $('example').hidden=!r
 $('choice').disabled=!r
 $('back').disabled=!r||index<=0
 $('next').disabled=!r||index>=cases.length-1
 if(!r)return
 cursor=index
 $('choice').selectedIndex=index
 const [a,b]=$('pair').value.split('-')
 const dropped=r.rank[b].filter(k=>!r.rank[a].includes(k))
 const added=r.rank[a].filter(k=>!r.rank[b].includes(k))
 const action=r.win[a]===r.win[b]?(r.win[a]?'Both complete':'Both incomplete'):r.win[a]?'Gain':'Loss'
 $('caption').textContent=(index+1)+' of '+num(cases.length)+' · '+r.id+' · '+r.gold.length+' required · '+action
 $('question').textContent=r.question
 const gold=$('evidence')
 gold.replaceChildren()
 items(gold,'b','Required')
 r.gold.forEach(i=>items(gold,'span',title(r,i)))
 const detail=added.length?'Added '+names(r,added)+'. Displaced '+names(r,dropped)+'. ':'Same four paragraphs. '
 $('path').textContent=label(a,b)+'. '+detail+(r.chain?'Verified Follow chain. ':'')+
 'Annotated dependencies run '+r.edges.map(([u,v])=>'#'+u+' → #'+v).join(', ')+'.'
 $('lists').replaceChildren()
 $('controls').replaceChildren()
 for(const arm of arms){
  const card=items($(arm==='Follow'||arm==='Link'||arm==='Parallel'?'lists':'controls'),'article','')
  const h=items(card,'h3',pretty(arm))
  const missing=r.gold.filter(i=>!r.rank[arm].includes(i))
  items(h,'small',missing.length?'Missing #'+missing.join(', #'):'Complete',missing.length?'bad':'')
  const list=items(card,'ol','')
  for(const i of r.rank[arm]){
   const entered=arm===a&&added.includes(i)
   const lost=arm===b&&dropped.includes(i)
   const tags=[r.gold.includes(i)?'required':'',entered?'added':'',lost?'dropped':''].filter(Boolean)
   items(list,'li',title(r,i)+(tags.length?' · '+tags.join(' · '):''),
      (r.gold.includes(i)?'hit ':'')+(entered?'enter':lost?'lost':''))
  }
  if(arm==='Link'){
   items(card,'p',r.entrant?'First newcomer '+title(r,r.entrant)+'.':'No new entrant. Both policies read the runner-up.')
   items(card,'p',r.victim?'Available slot #'+r.victim+' · '+r.pool+' candidates':'All four slots are protected.')
  }else if(r.trace[arm]){
   const t=r.trace[arm]
   items(card,'p','Read '+title(r,t.source)+'.')
   items(card,'p',t.matches.length?'Eligible mentions include '+names(r,t.matches)+'.':'No eligible mentions.')
   items(card,'p',t.pick?'Replaced #'+r.victim+' with #'+t.pick+'.':'Kept Link unchanged.')
  }
 }
 if(/Shift|Rank/.test(b))$('compare').open=true
}
function filter(){
 const key=$('filter').value,scope=$('scope').value
 const [a,b]=$('pair').value.split('-')
 const q=$('search').value.trim().toLowerCase()
 const base=rows.filter(r=>(scope==='all'||scope===String(r.gold.length)||scope==='primary'&&r.gold.length>=3)
                         &&(r.id+' '+r.question).toLowerCase().includes(q))
 const pred={
  gain:r=>r.win[a]&&!r.win[b], loss:r=>r.win[b]&&!r.win[a], chain:r=>r.chain,
  switch:r=>r.rank[a].some(i=>!r.rank[b].includes(i)),
  drop:r=>r.gold.some(i=>r.rank[b].includes(i)&&!r.rank[a].includes(i)),
  both:r=>r.win[a]&&r.win[b], miss:r=>!r.win[a]&&!r.win[b],all:()=>true
 }
 $('cards').replaceChildren()
 for(const [k,txt] of [['gain','Gains'],['loss','Losses'],['switch','Different returns'],['chain','Verified chains']]){
  const button=items($('cards'),'button','')
  button.id=k
  button.setAttribute('aria-pressed',String(k===key))
  items(button,'strong',num(base.filter(pred[k]).length))
  items(button,'span',txt)
  button.onclick=()=>{ $('filter').value=k; apply(); $(k).focus() }
 }
 cases=base.filter(pred[key])
 $('choice').replaceChildren(...cases.map((r,i)=>new Option((i+1)+' · '+r.id+' · '+r.question.slice(0,52),i)))
 show(0)
}
function apply(){
 if($('filter').value==='chain')$('pair').value='Follow-Parallel'
 filter()
}
function reset(){
 $('search').value=''
 $('scope').value='primary'
 $('pair').value='Follow-Parallel'
 $('filter').value=decision.opportunities?'switch':'all'
 $('compare').open=false
 filter()
}
$('choice').onchange=()=>show($('choice').selectedIndex)
$('pair').onchange=()=>{ if($('filter').value==='chain')$('filter').value='gain'; filter() }
$('filter').onchange=apply
$('scope').onchange=filter
$('search').oninput=filter
$('next').onclick=()=>show(cursor+1)
$('back').onclick=()=>show(cursor-1)
$('reset').onclick=reset
reset()
</script>
</html>"""


def render(data):
    raw = json.dumps(data, separators=(",",":"), allow_nan=False).replace("<",r"\u003c")
    return HTML.replace("PAYLOAD",raw)


if __name__=="__main__":
    if len(sys.argv)!=3:
        sys.exit("usage: python page.py SOURCES OUT")
    sources,out = map(Path,sys.argv[1:])
    (out/"index.html").write_text(render(payload(sources,out)), encoding="utf-8")
