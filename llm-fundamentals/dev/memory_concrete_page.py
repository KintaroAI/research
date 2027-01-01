"""Browse F607's saved questions, model decisions and journal reads offline."""
import json
from pathlib import Path
import sys

from memory_concrete_audit import lines, requests, templates
from memory_concrete_text import CONDITIONS, OWNERS, WORDS, question
from memory_program_text import OUTPUTS, TARGETS, policy


def build(out, path):
    run = out / "run"
    rows = lines(run / "rows.jsonl")
    scores = json.loads((run / "scores.json").read_text())
    paths = {}
    for r in lines(run / "paths.jsonl"):
        day = paths.setdefault(r["item"], {}).setdefault(r["activity"], {})
        assert r["condition"] not in day and set(r["paths"]) == set(TARGETS)
        assert all(t <= r["at"] for p in r["paths"].values() for t in p["proof"])
        day[r["condition"]] = [r["at"], r["paths"]]
    items = sorted(paths)
    assert len(items) == 16 and sum(map(len, paths.values())) == 512
    assert all(set(day) == {"valid", "missing", "conflict"}
               for days in paths.values() for day in days.values())
    assert set(scores) == {r["bank"] for r in rows} == {"fresh", "seen"}
    banks = {}
    for bank in scores:
        subset = [r for r in rows if r["bank"] == bank]
        templates(bank, subset, items)
        counts, _, _ = requests(subset, items)
        assert counts == scores[bank]["language"]
        banks[bank] = subset
    # Use the experiment's own formatters. The placeholders stand for the
    # variable parts of the user message, excluding the chat wrapper.
    prompts = [question("{text}", "{item}", i, rev) for i, rev in CONDITIONS]
    prompts.extend(policy("{text}", axis, True, rev) for rev in (False, True) for axis in (0, 1))
    data = dict(banks=banks, scores=scores, paths=paths, items=items, targets=TARGETS,
                owners=OWNERS, prompts=prompts, words=[WORDS, *map(list, OUTPUTS)])
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HTML.replace("%%DATA%%", payload.replace("<", r"\u003c")), encoding="utf-8")
    print(path, path.stat().st_size, "bytes,", len(rows), "questions")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Two stories, one question · F606 and F607</title>
<style>
:root{--ink:#162e3b;--green:#086656;--muted:#52656e;--rule:#d5dfdc;--paper:#f5f6f1}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
main{width:min(1100px,94%);margin:auto;padding:30px 0}h1,h2,h3,p{margin:0}
h1,#question{font:clamp(34px,4vw,48px)/1.12 Georgia,serif;letter-spacing:-.025em;margin:.22em 0}
h2{font-size:20px}h3{font-size:16px}p{max-width:86ch}small,.hint{color:var(--muted);font-size:13px}
.k,label{font:600 12px/1.4 ui-monospace,monospace;letter-spacing:.055em;text-transform:uppercase;color:var(--green)}
.flex,nav{display:flex;align-items:center;flex-wrap:wrap;gap:10px}.between{justify-content:space-between}
a{color:var(--green)}nav{font-size:14px;gap:16px}section{background:white;border:1px solid var(--rule);border-radius:14px;padding:20px;margin-top:16px}
.controls,.pair,.results,.owners{display:grid;gap:12px;grid-template-columns:1fr 1fr}
.controls{grid-template-columns:1.15fr 1.3fr 2.7fr .9fr}
label{display:grid;gap:4px;min-width:0}button,select{font:550 14px system-ui;color:var(--ink);background:white;padding:9px;
border:1px solid #a7bcb9;border-radius:7px;min-height:40px;min-width:0;cursor:pointer;max-width:100%;text-overflow:ellipsis}
select{width:100%}button:hover,select:hover{background:#edf7f4}
:focus-visible{outline:3px solid #cc6317;outline-offset:2px}button:disabled{opacity:.5;cursor:default}
#question{font-size:clamp(25px,3vw,34px);margin:21px 0;min-height:2.24em;display:flex;align-items:center}
.results{grid-template-columns:repeat(4,1fr);gap:8px}.result,.owner,article,.box{border-radius:8px;padding:12px}
.result span::before{content:" · "}.result{background:var(--ink);color:white}.result b,.owner b{display:block;font-size:16px;margin-top:2px}
.good{background:#e1f3ec;color:#075a47}.bad{background:#ffebe3;color:#a23e17}.ask{background:#f1ecfa;color:#614392}
#jumps{margin-top:15px;gap:7px}#jumps button{font-size:13px;min-height:36px;padding:6px 10px;border-radius:18px}
#jumps button:first-of-type{background:var(--ink);color:white;border-color:var(--ink)}
.pair{margin-top:12px}.pair>*{min-width:0}article{border:1px solid var(--rule)}
.owners{grid-template-columns:repeat(3,1fr);gap:6px;margin:9px 0 12px}
.owner{background:#f1f5f3;text-align:center;padding:7px 0}.owner b{font-family:Georgia,serif;font-size:19px}
.vote{display:grid;grid-template-columns:1fr .85fr 1.35fr;align-items:center;gap:6px;border-top:1px solid var(--rule);padding:6px 0}
.vote:last-child{padding-bottom:0}.vote strong{font-size:14px;padding:5px 7px;border-radius:6px;text-align:center}
.note{margin:12px 0 0;font-size:14px}details{border-top:1px solid var(--rule);margin-top:13px;padding-top:12px}
summary{font-weight:600;color:var(--green);cursor:pointer}.box,pre{background:var(--paper)}.box h3{margin-bottom:6px}
pre{font:14px/1.5 ui-monospace,monospace;white-space:pre-wrap;overflow-wrap:anywhere;padding:13px;border-radius:8px;margin:0}
#call{width:min(360px,100%);margin-top:10px}#logits{margin:10px 0}.score{display:flex;justify-content:space-between;
font-variant-numeric:tabular-nums;border-bottom:1px solid var(--rule);padding:3px 6px}
.metric{display:grid;grid-template-columns:1.1fr repeat(3,1fr);gap:8px;font-size:14px;margin-top:6px;align-items:center}
.metric>*{text-align:center}.metric>:first-child{text-align:left}.count{padding:4px 0;background:#f1f5f3;font-variant-numeric:tabular-nums}
#history label{flex:1;min-width:130px}#history{margin-top:12px}ol{padding-left:22px;margin:6px 0}footer{margin-top:16px}
@media(max-width:780px){
main{padding:18px 0}section{padding:13px}.controls,.results{grid-template-columns:1fr 1fr;gap:8px}
.controls label:nth-child(3){grid-row:3;grid-column:1/-1}.controls label:nth-child(4){grid-row:1;grid-column:2}
.controls label:nth-child(2){grid-row:2;grid-column:1/-1}.pair{grid-template-columns:100%}
.result{font-size:13px;padding:9px}.result b{font-size:14px}.result span{display:block}.result span::before{content:""}article{padding:9px}.owner{font-size:14px}
.metric{grid-template-columns:1.1fr repeat(3,1fr);font-size:12px;gap:4px}
.vote{font-size:13px}.vote strong{font-size:13px}.k{font-size:11px}#question{margin:16px 0}
}
</style>
<main>
<header class="flex between"><div class=k>F606 + F607 &nbsp; / &nbsp; Continuous memory</div>
<nav><a href="#results">Results</a><a href="display.html">Evidence</a><a href="transfers.html">Journal</a></nav></header>
<h1>Two stories, one question</h1>
<p>An item changes hands twice. Can Qwen work out which owner to look up and whether you want their name or their current city?</p>
<section>
<div class=controls>
<label>Questions<select id=bank><option value=fresh>New wordings</option><option value=seen>F606 wordings</option></select></label>
<label>Intended request<select id=target></select></label>
<label>Wording<select id=wording></select></label>
<label>Item<select id=item></select></label>
</div>
<div aria-live=polite><h2 id=question></h2><div class=results id=decisions></div></div>
<div class=flex id=jumps><button id=next>Next wording →</button></div>
</section>
<section>
<h2>Four votes from two invented stories</h2>
<p>Qwen reads each story twice, once in each order. Its highest scoring word points to a field in that story. All four votes must identify the same field. A tie or a split triggers a request for clarification.</p>
<div class=pair id=stories></div>
<p class=note id=caption></p>
<details id=inspect><summary>Inspect the prompts and word scores</summary>
<label id=call>Model call<select id=prompt></select></label>
<div class=pair><pre id=text></pre><div><h3 id=winner></h3><div id=logits></div>
<p class=hint id=raw></p><p class=hint>Scores are first-token logits. Highlighted words share the highest score among the allowed choices. The prompt shows the user message.</p></div></div>
</details>
<details><summary>How the four examples and the keyword rule work</summary>
<div class=pair>
<div class=box><h3>Four examples · F606</h3><p>With four sample questions about a parcel, Qwen chooses the owner and the field in separate calls. Then we reverse the options. Both pairs must agree without ties.</p>
<p id=axes class=note></p></div>
<div class=box><h3>Keyword rule · F606</h3>
<p>Check for the middle owner first, using cues such as “between” or “then gave”. Next, check for the first owner using cues such as “original” or “first”. Otherwise choose the last.</p>
<p class=note>Ask for the city if the question contains “where”, “city”, “location”, “town” or “visiting”. Otherwise ask for the name.</p></div>
</div></details>
</section>
<section>
<h2>What reaches the journal?</h2>
<p>The request tells the program which records to open. The invented words stay behind. Compare the selected path with the path for the intended request on the same day.</p>
<div class=flex id=history>
<label>Method<select id=method></select></label><label>Day with this item<select id=day></select></label>
<label>Reports<select id=condition></select></label>
</div>
<div class=pair id=traces></div>
<p class="note hint">Numbers identify the source records in lookup order. Even the intended request can encounter a record error. Only first-owner questions test conflicts. Only last-owner questions test a missing handover.</p>
</section>
<section id=results>
<h2 id=title></h2>
<p>Each question set has 48 wordings with 16 items each. The bars show how often each method chose the intended request. Wrong choices and requests for clarification both count as failures.</p>
<div class=metric><b>Request</b><b>Stories</b><b>Examples</b><b>Keywords</b></div>
<div id=counts></div>
<p class="note hint" id=coverage></p>
<details><summary>How much does the wording matter?</summary>
<p class=note>We compared the story method with each alternative on the same questions. Differences are in percentage points. The 95% intervals come from 5,000 resamples of whole wordings within each request type.</p>
<div class=pair id=intervals></div>
<p class="hint note">The interval against the keyword rule includes zero. With just eight wordings per request type, the comparison with that rule remains uncertain.</p>
</details>
<details><summary>Check the answers and evidence</summary>
<p class=note>Each item appears in several histories. Each success requires the intended request, the correct records and the right answer or exact reason to decline.</p>
<div class=metric><b>Reports</b><b>Stories</b><b>Examples</b><b>Keywords</b></div>
<div id=answers></div>
</details></section>
<footer class=hint>Open probes · Frozen Qwen2.5-3B-Instruct · Saved outputs from F607, including a rerun of the F606 methods. All interactions run offline.</footer>
</main>
<script id=data type="application/json">%%DATA%%</script>
<script>
const el = id => document.getElementById(id)
const {banks, scores, paths, items, targets, owners, prompts, words} = JSON.parse(el("data").textContent)
const names = ["First · name","First · city","Middle · name","Middle · city","Last · name","Last · city"]
const methods = {concrete:"Two stories",examples:"Four examples",literal:"Keyword rule"}
const reports = {valid:"Complete",missing:"Second handover hidden",conflict:"First handover disputed"}
const request = p => p ? names[targets.indexOf(p)] : "Clarify"
const verdict = (p,t) => !p ? "ask" : p===t ? "good" : "bad"
function decision(row,method) {
  const v = row.decisions[method]
  return v.every(p => p===v[0]) ? v[0] : null
}
function add(parent,tag,text,cls="") {
  const node = document.createElement(tag)
  node.className = cls
  node.textContent = text
  parent.append(node)
  return node
}
function options(id, values, selected=el(id).value) {
  const select = el(id)
  select.replaceChildren(...values.map(([k,v]) => new Option(v,k)))
  if(values.some(([k]) => String(k)===String(selected))) select.value = selected
}
options("target",targets.map((t,i) => [t,names[i]]))
options("item",items.map(x => [x,x]))
options("method",Object.entries(methods))
options("prompt",[
  "Story A · first to last","Story A · last to first","Story B · first to last","Story B · last to first",
  "Examples · owner","Examples · field","Examples · owner, reversed","Examples · field, reversed"
].map((x,i) => [i,x]))
let active
function render(row) {
  const previous = active
  active = row
  const {bank,target,item,wording,text,decisions,model} = row
  el("bank").value = bank
  el("target").value = target
  el("item").value = item
  const choices = banks[bank].filter(r => r.target===target && r.item===item)
  options("wording",choices.map(r => [r.wording,r.wording+1+". "+r.text]),wording)
  el("question").textContent = text
  el("decisions").replaceChildren()
  const intended = add(el("decisions"),"div","Intended","result")
  add(intended,"span","request")
  add(intended,"b",request(target))
  for(const [key,title] of Object.entries(methods)) {
    const p = decision(row,key)
    const status = !p ? "uncertain" : p===target ? "correct" : "wrong"
    const card = add(el("decisions"),"div",title,"result "+verdict(p,target))
    add(card,"span",status)
    add(card,"b",request(p))
  }
  el("stories").replaceChildren()
  owners.forEach((story,i) => {
    const article = add(el("stories"),"article","")
    add(article,"h3","Story "+["A","B"][i],"k")
    const list = add(article,"div","","owners")
    story.forEach(([name,city],j) => {
      const person = add(list,"div","","owner")
      add(person,"small",["First","Middle","Last"][j]+" owner")
      add(person,"b",name)
      add(person,"span",city)
    })
    for(const rev of [0,1]) {
      const position = 2*i+rev
      const vote = decisions.concrete[position]
      const line = add(article,"div","","vote")
      add(line,"span",rev ? "Last to first" : "First to last","hint")
      add(line,"b",model.concrete[position].word || "Tie")
      add(line,"strong",vote ? "→ "+request(vote) : "No vote",verdict(vote,target))
    }
  })
  const p = decision(row,"concrete")
  el("caption").textContent = p===target ? "All four votes point to the intended request." :
    p ? "All four votes agree on the wrong request. The program will still run it." :
    decisions.concrete.includes(null) ? "At least two words tied for first place on one or more calls. The program asks for clarification." :
    "The votes disagree. Even a three-to-one split leaves the journal closed."
  el("axes").textContent = [0,1].map(i => (i ? "Reversed" : "Original")+" order → "+
    model.examples.slice(2*i,2*i+2).map(x => x.word || "tie").join(" + ")).join(". ")+"."
  showPrompt()
  options("day",Object.keys(paths[item]).map(d => [d,d.replace("day-","Day ")]))
  const eligible = target.startsWith("initial") ? "conflict" : target.startsWith("current") ? "missing" : null
  options("condition",Object.entries(reports).filter(([key]) => key==="valid" || key===eligible))
  showTrace()
  if(previous?.bank!==bank) showResults(bank)
}
function showPrompt() {
  const i = +el("prompt").value
  const log = active.model[i<4 ? "concrete" : "examples"][i%4]
  const labels = words[i<4 ? 0 : 1+i%2]
  el("text").textContent = prompts[i].replace("{item}",active.item).replace("{text}",active.text)
  el("winner").textContent = log.word ? "Chosen word → "+log.word : "Tie for first place"
  el("logits").replaceChildren()
  log.scores.forEach((x,j) => {
    const top = x===Math.max(...log.scores)
    const line = add(el("logits"),"div",labels[j],top ? "score good" : "score")
    add(line,"b",x)
  })
  el("raw").textContent = "Unrestricted first token → "+(log.raw || "tie")+" · "+log.width+" input tokens."
}
function showTrace() {
  const method = el("method").value
  const [at,pathsForDay] = paths[active.item][el("day").value][el("condition").value]
  const status = {"missing-transfer":"Missing handover","conflict-transfer":"Conflicting reports",
                  "unreadable-role":"Unreadable name",disagreement:"Middle owners disagree"}
  el("traces").replaceChildren()
  for(const key of [method,"oracle"]) {
    const p = decision(active,key)
    const card = add(el("traces"),"div","","box")
    add(card,"h3",(methods[key] || "Intended request")+" · "+request(p))
    if(!p) {
      add(card,"p","Ask for clarification. No records opened.")
      continue
    }
    const path = pathsForDay[p]
    add(card,"b",path.answer || status[path.status])
    const list = add(card,"ol","")
    for(const [[kind,value,round],state] of path.steps) {
      const label = kind==="transfer" ? "Handover "+round+" of the "+value+" box" :
                    kind==="contains" ? "Box holding the "+value : "Latest city of "+value
      add(list,"li",label+(state==="ok" ? "" : " · "+state))
    }
    add(card,"small","Records "+path.proof.join(", ")+" · cutoff "+at+" · "+path.visits+" index nodes visited")
  }
}
function showResults(bank) {
  const {language,cells,delta} = scores[bank]
  el("title").textContent = "Correct requests · "+el("bank").selectedOptions[0].textContent
  function bar(container,label,measure) {
    const row = add(el(container),"div","","metric")
    add(row,"b",label)
    for(const m of Object.keys(methods)) {
      const [x,n] = measure(m)
      const fill = 100*x/n
      const cell = add(row,"span",x+" / "+n,"count")
      cell.style.background = "linear-gradient(to right,#d5eee6 "+fill+"%,#f1f5f3 "+fill+"%)"
    }
  }
  el("counts").replaceChildren()
  el("answers").replaceChildren()
  for(const t of [...targets,null]) {
    bar("counts",t ? request(t) : "All",m => {
      const c = language[t ? m+"-"+t : m]
      return [c.robust,c.n]
    })
  }
  bar("counts","Perfect wordings",m => [language[m].perfect,language[m].templates])
  const c = language.concrete
  el("coverage").textContent = "The story method chose a request "+c.covered+" times, including "+c.wrong+
    " wrong choices. It asked for clarification "+(c.n-c.covered)+" times. A perfect wording worked for every item."
  el("intervals").replaceChildren()
  const points = x => (x>0 ? "+" : "")+(x*100).toFixed(2)
  for(const [method,[difference,low,high]] of Object.entries(delta)) {
    const card = add(el("intervals"),"div","","box")
    add(card,"h3","Stories vs. "+methods[method].toLowerCase())
    add(card,"p",points(difference)+" points · 95% interval "+points(low)+" to "+points(high))
  }
  for(const [key,label] of Object.entries({valid:"Complete",missing:"Missing",conflict:"Conflict"})) {
    bar("answers",label,m => [cells[m+"-"+key].strict,cells[m+"-"+key].n])
  }
  for(const [button,test] of jumps) button.disabled = !banks[bank].some(test)
}
function selected() {
  return banks[el("bank").value].find(r => r.target===el("target").value &&
    r.item===el("item").value && r.wording===+el("wording").value)
}
for(const id of ["bank","item","wording","target"]) el(id).onchange = () => render(selected())
el("prompt").onchange = showPrompt
for(const id of ["day","condition","method"]) el(id).onchange = showTrace
el("next").onclick = () => {
  const select = el("wording")
  select.selectedIndex = (select.selectedIndex+1)%select.length
  render(selected())
}
const beatsKeywords = r => decision(r,"concrete")===r.target && decision(r,"literal")!==r.target
const jumps = [
  ["Order matters",r => {
    const [a,b,c,d] = r.decisions.concrete
    return (a && b && a!==b) || (c && d && c!==d)
  }],
  ["Story matters",r => {
    const [a,b,c,d] = r.decisions.concrete
    return a && c && a===b && c===d && a!==c
  }],
  ["Tied words",r => r.decisions.concrete.includes(null)],
  ["All four wrong",r => decision(r,"concrete") && decision(r,"concrete")!==r.target],
  ["Stories beat keywords",beatsKeywords],
  ["Keywords beat stories",r => decision(r,"literal")===r.target && decision(r,"concrete")!==r.target]
].map(([label,test]) => {
  const button = add(el("jumps"),"button",label)
  button.onclick = () => {
    const rows = banks[active.bank].filter(test)
    const index = rows.findIndex(r => r.target===active.target && r.wording===active.wording)
    const after = [...rows.slice(index+1),...rows.slice(0,index+1)]
    const different = r => r.target!==active.target || r.wording!==active.wording
    render(after.find(r => different(r) && r.item===active.item) || after.find(different) ||
           rows[(rows.indexOf(active)+1)%rows.length])
  }
  return [button,test]
})
render(banks.fresh.find(r => r.target.endsWith("city") && beatsKeywords(r)) || banks.fresh[0])
</script></html>"""


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
