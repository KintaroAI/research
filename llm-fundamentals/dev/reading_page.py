"""Build the F608 offline viewer from a completed open split. No model needed."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import json
from pathlib import Path

from reading_cases import ARMS, Requests, fingerprint, make_reads, prompt, resolve
from reading_index import MAX_POST, terms
from reading_panel import NAMES
from reading_scores import metrics


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def selected_words(route, postings, source):
    """Show how far back the bounded search looked for each word at this cutoff."""
    trace = route["trace"]
    words, visited = [], set()
    for word in trace["keys"]:
        stamps = postings[word]
        n = bisect_right(stamps, route["at"])
        assert n == trace["frequencies"][word]
        newest = stamps[max(0, n - MAX_POST):n][::-1]
        visited.update(newest)
        k = bisect_right(stamps, source)
        newer = n - k if k and stamps[k - 1] == source else None
        words.append([word, n, newest, newer])
    assert sorted(visited) == trace["candidates"]
    assert sum(len(w[2]) for w in words) == trace["reads"]
    assert any(w[3] is not None for w in words) == route["selected"]
    return words


def payload(folder, pilot):
    if not __debug__:
        raise RuntimeError("Use assertions for F608 data checks")
    docs, questions, routes, reads, logs = (
        lines(folder / (file + ".jsonl")) for file in ("docs", "queries", "routes", "reads", "logits")
    )
    assert (len(docs), len(questions)) == ((512, 24) if pilot else (16384, 192))
    cuts = [len(docs) // 4, len(docs) // 2, len(docs)]
    scores = json.loads((folder / "scores.json").read_text())
    assert metrics(questions, routes, reads, logs) == scores

    # Resolve the actual anonymous prompts before including any predictions.
    requests = Requests()
    methods = defaultdict(dict)
    used = set()
    for read, expected in zip(reads, make_reads(docs, questions, routes, requests), strict=True):
        assert resolve(expected, logs) == read
        ids = read["ids"]
        used.update(ids)
        answers = [logs[j]["answer"] for j in read["probes"]]
        methods[read["i"], read["at"]][read["arm"]] = dict(ids=ids, answers=answers, copy=read["copy"])
    for log, text in zip(logs, requests.prompts, strict=True):
        assert log["sha"] == fingerprint(text)

    postings = defaultdict(list)
    ignored = {name.casefold() for name in NAMES}
    for s, doc in enumerate(docs, 1):
        assert doc["stamp"] == s
        for word in terms(doc["body"], ignored):
            postings[word].append(s)
    lookup = {(r["i"], r["at"]): r for r in routes}
    stories = []
    for q in questions:
        views = []
        for at in cuts:
            key = q["i"], at
            r = lookup[key]
            trace = r["trace"]
            assert set(methods[key]) == set(ARMS)
            views.append(dict(
                at=at, methods=methods[key], terms=selected_words(r, postings, q["stamp"]),
                hits=trace["hits"], hint=r["hint"]["hits"], exhaustive=r["exhaustive"],
                lookups=trace["lookups"], candidates=len(trace["candidates"]), reads=trace["reads"],
                shared=r["shared"], selected=r["selected"],
            ))
        stories.append(dict(q, alt=docs[q["stamp"] - 1]["alt"], views=views))

    # Only ship passages actually shown in a prompt. Other postings need just an address.
    bodies = {s: docs[s - 1]["body"] for s in sorted(used)}
    groups = {k: scores["groups"][k] for k in (f"{t}-{a}" for t in cuts for a in ARMS)}
    templates = [prompt(["{p%d}" % i for i in range(n)], "{cue}", ["{a}", "{b}"]) for n in range(5)]
    return dict(pilot=pilot, cuts=cuts, stories=stories, docs=bodies, groups=groups,
                routing=scores["routing"], delta=scores["delta"], templates=templates)


def build(out, path, pilot=False):
    data = payload(out / ("pilot" if pilot else "run"), pilot)
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HTML.replace("%%DATA%%", packed.replace("<", r"\u003c")), encoding="utf-8")
    print(path, path.stat().st_size, "bytes,", len(data["stories"]), "stories,", len(data["docs"]), "passages")


HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Returning to a story · F608</title>
<style>
:root{--ink:#192f3a;--teal:#086358;--soft:#e2f1e9;--paper:#f6f5ef;--line:#d5ded9;--dim:#51646c;
--rust:#94411b;--peach:#ffebdc;--gold:#f8db8f}
*{box-sizing:border-box;min-width:0}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.47 system-ui,sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1152px;margin:auto;padding:18px 28px}
h1,h2,h3,p,pre{margin:0}
h1,h2,.passage{font:normal 18px/1.43 Georgia,serif}
h1{font-size:clamp(32px,4vw,48px);letter-spacing:-.035em;line-height:1.16;margin:10px 0 4px}
h2{font-size:28px;letter-spacing:-.02em}h3{font-size:16px}
small,.note{font-size:13px;color:var(--dim)}
.row,header,nav,.brand,.addresses{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,.between{justify-content:space-between}
header{padding-bottom:10px;border-bottom:1px solid #bfcdc6}
nav{font-size:14px;gap:19px}
a,summary{color:var(--teal);text-underline-offset:3px;font-weight:600}
.k,label,.brand{font:650 11.5px/1.4 ui-monospace,monospace;color:var(--teal);
letter-spacing:.075em;text-transform:uppercase}
.brand{gap:11px}label{display:grid;gap:6px}
button,select,summary{cursor:pointer}
select,button{min-height:40px;padding:7px 11px;border-radius:8px;border:1px solid #adbfba;
color:var(--ink);background:white;font:600 14px/1.25 system-ui;max-width:100%}
select{width:100%;text-overflow:ellipsis}
button:hover,select:hover{background:#e9f4ee}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
:focus-visible{outline:3px solid #c85b12;outline-offset:2px}
.controls{display:grid;grid-template-columns:1.2fr 1.1fr 1.3fr 1.15fr;gap:14px;align-items:end;margin:15px 0 12px}
#jump{color:var(--teal)}
.segment{display:flex}.segment>*{border-radius:0;flex:1}
.segment>:first-child{border-radius:8px 0 0 8px}
.segment>:last-child{border-radius:0 8px 8px 0}
.segment>:not(:first-child){margin-left:-1px}
.segment>:is(:hover,:focus-visible,[aria-pressed=true]){position:relative}
#cuts button{padding:7px 3px}
#prev,#next{font-size:19px;flex:0 0 39px;padding:5px}
.sheet,section{background:white;border:1px solid var(--line);border-radius:15px}
.sheet{display:grid;grid-template-columns:1fr 1fr}
article,section{padding:19px}
#book{background:#fffcf6;border-radius:15px 0 0 15px;border-right:1px solid var(--line)}
#names button{min-width:70px;min-height:36px}
#names button[aria-pressed=true]{color:var(--ink);background:var(--gold);border-color:#dca645}
.passage{margin-top:10px;white-space:pre-wrap}
mark{background:var(--gold);color:#352b15;border-radius:3px;padding:0 3px;font-weight:bold}
#divider{display:flex;align-items:center;gap:10px;margin:19px 0 14px;color:var(--dim);font-size:13px}
#divider:after,#divider:before{content:"";flex:1;border-top:1px dashed #adb7b2}
#cue{color:#28454d}
#explain{font-size:14px;margin:6px 0 10px}
.addresses{gap:6px}
.address{font:600 13px/1.4 ui-monospace,monospace;background:#edf1ef;border-radius:5px;padding:3px 6px}
.address.true{background:var(--soft);color:var(--teal);box-shadow:inset 0 0 0 1px #68a996}
.outcome{margin:12px 0 8px;padding:10px 12px;border-radius:9px;background:var(--peach);color:var(--rust);font-size:14px}
.good{background:var(--soft);color:var(--teal)}
.outcome p{margin-top:4px}
table{width:100%;table-layout:fixed;border-collapse:collapse;text-align:center;font-size:14px}
th,td{padding:8px 4px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
thead th{font-size:12px;color:var(--dim);font-weight:600;vertical-align:bottom}
#answers thead th:first-child{width:40%}
#answers tbody th{font-weight:500}
#answers .current{box-shadow:inset 2px 0 #d5a22b,inset -2px 0 #d5a22b}
#answers thead .current{color:var(--ink);background:#ffedba;box-shadow:inset 2px 2px #d5a22b,inset -2px 0 #d5a22b}
#answers tr:last-child .current{box-shadow:inset 2px -2px #d5a22b,inset -2px 0 #d5a22b}
#answers td{font-weight:650}
.wrong{color:var(--rust)}.right{color:var(--teal)}
#answerNote{margin-top:11px}
details{margin-top:13px;border-top:1px solid var(--line);padding-top:12px}
summary{font-size:14px}
details p,details label{margin-top:9px}
pre{margin-top:10px;padding:12px;background:var(--paper);border-radius:8px;white-space:pre-wrap;max-height:22rem;overflow:auto;
font:13px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
#compare{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:8px 0 20px}
#compare button{display:grid;text-align:left;gap:4px;padding:9px 13px}
#compare span{font-weight:500;font-size:13px}
#compare button[aria-pressed=true] span{color:white}
section{margin-top:16px}
section>p{max-width:86ch;margin-top:5px}
section>table,.search{margin-top:15px}
.search{display:grid;grid-template-columns:1fr 1fr;gap:24px}
.block{background:#f4f7f5;border-radius:10px;padding:15px}
.block p,.block h3{margin-top:8px}
#history th:first-child{width:19%}
#history th:nth-child(2){width:26%}
#history th:nth-child(3){width:55%}
#history .addresses{justify-content:center}
#history button{min-height:34px;padding:4px 10px}
#postings{margin:12px 0}
#ranks{margin-top:8px}
#ranks div{padding:7px 0;border-bottom:1px solid var(--line);display:grid;
grid-template-columns:auto 1fr auto;align-items:baseline;gap:8px;font-size:14px}
#totals th:first-child{width:24%}
#totals td{padding:9px 4px}
#totals tr.selected{background:#f4f7f5}
.count{display:block;background:linear-gradient(to right,#d0eadf var(--fill),#f2f5f3 var(--fill));padding:4px 0}
footer{margin:22px 0}
@media(max-width:900px){
main{padding:18px}.controls{grid-template-columns:1fr 1fr;gap:10px}
article,section{padding:16px}.passage{font-size:17px}
.sheet,.search{grid-template-columns:100%}
#book{border-radius:15px 15px 0 0;border-right:0;border-bottom:1px solid var(--line)}
#compare{grid-template-columns:1fr 1fr;gap:7px}
#explain{min-height:0}
}
@media(max-width:560px){
body{font-size:14px}main{padding:14px 10px}
header{gap:12px;padding-bottom:10px}.brand{gap:6px}.brand,.k,label{font-size:10.5px}
nav{font-size:13px;gap:13px}article,section{padding:13px}
h2{font-size:24px}
.controls{gap:10px 7px;margin:16px 0 12px;grid-template-columns:1fr 1fr}
.controls>:first-child,.controls>:nth-child(3){grid-column:1/-1}
.controls>:nth-child(2){grid-row:3;grid-column:2}
select,button{font-size:13px;padding:7px}
#names button{min-width:49px}
#compare button{padding:9px}
#answers thead th:first-child{width:36%}
#answers tbody th{font-size:12px}
#answers th,#answers td{padding:7px 2px}
table,#compare span,.note{font-size:12px}
#ranks div,.address{font-size:12px}
#history th:first-child{width:23%}
#history th:nth-child(2){width:26%}
#history th:nth-child(3){width:51%}
#history button{padding:5px}
#history .address{font-size:11px;padding:3px}
#history .addresses{gap:4px}
#totals td,#totals th{padding:8px 1px}
#totals td{font-size:clamp(10px,3.2vw,12px)}
#totals th:first-child{width:25%}
#totals thead th{font-size:11px}
#totals tbody th{padding-right:5px}
}
</style></head>
<body><main>
<header>
<div class=brand><svg width="29" height="24" viewBox="0 0 29 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true">
<path d="M2 4Q9 2 14.5 6Q20 2 27 4V21Q20 19 14.5 22Q9 19 2 21Z M14.5 6V22"/>
<path d="M19 2H23V12L21 10L19 12Z" fill="#e7a53d" stroke="none"/></svg>
<span id=brand>Continuous memory · F608</span></div>
<nav><a href="#search">Trace the search</a><a href="#results">All stories</a></nav>
</header>
<h1 id=reader>Returning to a story</h1>
<p>Can a few new lines lead back to the right passage? Change one name in the past and check whether the reader follows it.</p>
<div class=controls>
<div><label for=story>Story</label><div class=segment style="margin-top:6px">
<button id=prev aria-label="Previous story">‹</button><select id=story></select><button id=next aria-label="Next story">›</button></div></div>
<label>Jump to an example<select id=jump><option value="">Choose a case…</option></select></label>
<div><div class=k id=cutLabel>Passages in memory</div><div class=segment id=cuts role=group aria-labelledby=cutLabel style="margin-top:6px"></div></div>
<label>What to read<select id=method></select></label>
</div>
<div class=sheet>
<article id=book>
<div class="row between">
<h3 id=source></h3>
<div id=names class=segment role=group aria-label="Name in the earlier passage"><button></button><button></button></div>
</div>
<p id=earlier class=passage></p>
<div id=divider></div>
<div class=k>New lines · unchanged</div>
<p id=cue class=passage></p>
</article>
<article>
<div class="row between"><h3 id=policy></h3><span class=note id=rate></span></div>
<p id=explain></p>
<div class=row><span class=k>Sent to Qwen</span><div id=sent class=addresses></div></div>
<div id=outcome class=outcome aria-live=polite>
<div class="row between"><h3 id=verdict></h3><b id=correct></b></div>
<p id=reason></p></div>
<table id=answers aria-label="Reader answers for each earlier name in both option orders"></table>
<p class=note id=answerNote></p>
<details id=inspect><summary>Read the exact prompt and first answer</summary>
<label>Choice order<select id=order></select></label>
<pre id=prompt></pre><p id=token></p>
<p class=note>The model sees anonymous passages. Archive numbers and highlights appear only in this replay. Only a clear first choice of A or B can score.</p>
</details>
</article>
</div>
<div class=k style="margin-top:13px">Compare on this story</div>
<div id=compare></div>
<section id=search>
<div class="row between"><h2 id=lookup></h2><a href="#reader">Back to story ↑</a></div>
<p>The search takes up to 12 rare words from the new lines. For each word, only its 16 newest matches can earn points. The 16 possible names never count.</p>
<table id=history aria-label="Search at each point in time">
<thead><tr><th>Cutoff</th><th>Source</th><th>Best four, in order</th></tr></thead>
<tbody></tbody></table>
<div class=search>
<div class=block><label>Inspect a search word<select id=word></select></label>
<p id=window></p>
<div class=addresses id=postings></div>
<p id=position></p></div>
<div><h3 id=rankTitle></h3>
<p class=note id=work></p><div id=ranks></div>
<p id=unbounded class=note></p>
<p id=activity class=note></p></div>
</div>
<details><summary>Why an address can disappear</summary>
<p>Numbers follow the order in which passages arrived. An older passage stays in memory, even when newer matches push it out of the search. The rankings above always show the search across the whole archive, without the activity hint.</p>
<p>We skip common words and the possible names, simplify some plurals and consider up to 96 distinct words. We choose the rarest ones present in memory. Rare matches earn more points, a larger vocabulary costs points and the newer passage wins a tie.</p>
<p>With an activity hint, the search checks the three passages in a supplied group directly. It still chooses and weights words using the whole visible archive. The reader never sees the group label.</p>
</details>
</section>
<section id=results>
<div class="row between"><h2 id=totalsTitle></h2><a href="#reader">Back to story ↑</a></div>
<p>One story passes when the reader gets its source and answers correctly for both names in both orders. A correct guess can raise the single-answer score even when the search missed the source.</p>
<table id=totals aria-label="Results across all stories">
<thead><tr><th>Method</th><th>Source sent</th><th>Stories passed</th><th>Single answers right</th><th>Name count wins</th></tr></thead>
<tbody></tbody></table>
<p id=baseline></p><p class=note id=delta></p>
</section>
<footer class=note id=footer></footer>
</main>
<script id=data type="application/json">%%DATA%%</script>
<script>
"use strict"
const el = id => document.getElementById(id)
const {pilot,cuts,stories,docs,groups,delta,templates} = JSON.parse(el("data").textContent)
const policies = {
  one: ["Best match","Use words from the new lines to find one earlier passage."],
  four: ["Top four","Send up to four matches in score order. The reader must decide which story fits."],
  hint: ["Activity hint","Search a supplied group containing the source and two other stories. Send the best match, if any."],
  source: ["Given source","Skip search and supply the true passage. This tests whether the reader can use it."],
  group: ["Whole group","Send all three passages in the supplied group, newest first. Counting names gives away the answer."],
  latest: ["Most recent","Send the last passage saved. By design it belongs to another story."],
  off: ["No memory","Give only the new lines and the two choices. Neither name appears in the new lines."],
  rotate: ["Wrong cue","Search with the next story’s lines. The reader still gets the lines shown here."]
}
const number = n => n.toLocaleString("en-US")
const address = s => "#"+s
const list = ids => ids.length ? ids.map(address).join(", ") : "none"
const options = (q,rev) => rev ? [...q.pair].reverse() : q.pair
const hit = (q,m) => m.ids.includes(q.stamp)
const count = m => m.answers.filter((a,i) => a==="ABBA"[i]).length
const passed = (q,m) => hit(q,m) && count(m)===4
const seen = (q,v) => v.terms.some(t => t[2].includes(q.stamp))
const last = q => q.views.at(-1)
const best = q => last(q).methods.one
function add(parent,tag,text,cls="") {
  const child = document.createElement(tag)
  child.textContent = text
  child.className = cls
  parent.append(child)
  return child
}
function button(parent,label,handler) {
  const b = add(parent,"button",label)
  b.onclick = handler
  return b
}
function press(b,active) {
  b.setAttribute("aria-pressed",String(active))
}
function stamps(parent,ids,q) {
  parent.replaceChildren()
  for(const s of ids) add(parent,"span",address(s),"address"+(s===q.stamp ? " true" : ""))
  if(!ids.length) add(parent,"span","No passages","note")
}
let story, view, version, arm="one", cut=cuts.length-1
function body(stamp) {
  return stamp===story.stamp && version!==story.base ? story.alt : docs[stamp]
}
function selectStory(index) {
  story = stories[index]
  el("story").selectedIndex = index
  version = story.base
  el("earlier").replaceChildren()
  el("source").textContent = "Earlier passage "+address(story.stamp)
  el("cue").textContent = story.cue
  el("order").replaceChildren(...[0,1].map(r => {
    const [a,b] = options(story,r)
    return new Option("A · "+a+"   /   B · "+b,r)
  }))
  el("word").replaceChildren()
  selectCut(cut)
}
function selectCut(index) {
  cut = index
  view = story.views[cut]
  el("divider").textContent = number(view.at-story.stamp)+" more passages stored"
  cutButtons.forEach((b,i) => press(b,i===cut))
  showSearch()
  selectMethod(arm)
}
function selectMethod(key) {
  arm = key
  el("method").value = arm
  const m = view.methods[arm]
  const found = hit(story,m)
  const good = passed(story,m)
  const score = groups[view.at+"-"+arm]
  el("policy").textContent = policies[arm][0]
  el("rate").textContent = score.strict+" of "+score.n+" stories passed"
  el("explain").textContent = policies[arm][1]
  stamps(el("sent"),m.ids,story)
  el("outcome").classList.toggle("good",good)
  el("verdict").textContent = good ? "Followed the name" : found ? "Reader error" :
    arm==="off" ? "No evidence" : "Source missed"
  el("correct").textContent = count(m)+" of 4 right"
  el("reason").textContent = good ? "Qwen followed the edit in both choice orders." :
    found ? "Qwen saw the source but missed at least one answer." :
    missReason()
  el("answerNote").textContent = "Gold marks the selected name. A tick means a correct answer. "+
    (m.answers.includes("") ? "Tied top scores count as errors. " : "")+
    (m.answers.some(a => a && a!=="A" && a!=="B") ? "Other words also count as errors." : "")
  for(const [k,b] of compare) {
    const x = view.methods[k]
    press(b,k===arm)
    b.lastChild.textContent = (hit(story,x) ? "Source found" : "Source missed")+" · "+count(x)+"/4"
    b.lastChild.className = passed(story,x) ? "right" : "wrong"
  }
  selectName(version)
  showTotals()
}
function missReason() {
  const same = "Qwen saw the same text for both names."
  if(arm!=="one" && arm!=="four") return same
  const reason = !view.shared ? "The two fragments share no indexed words." :
    !view.selected ? "No shared word made the search list." :
    !seen(story,view) ? "Newer matches pushed the source past the limit of 16." :
    "Other passages ranked higher."
  return reason+" "+same
}
function selectName(i) {
  version = i
  nameButtons.forEach((b,j) => {
    press(b,j===i)
    b.textContent = story.pair[j]
  })
  const name = story.pair[i]
  const text = body(story.stamp)
  const start = text.search(new RegExp("\\b"+name+"\\b"))
  el("earlier").replaceChildren(text.slice(0,start))
  add(el("earlier"),"mark",name)
  el("earlier").append(text.slice(start+name.length))
  const table = el("answers")
  table.replaceChildren()
  const header = table.createTHead().insertRow()
  add(header,"th","Choices shown")
  story.pair.forEach((n,j) => add(header,"th","Earlier · "+n,j===i?"current":""))
  const rows = table.createTBody()
  for(const rev of [0,1]) {
    const row = rows.insertRow()
    const choices = options(story,rev)
    add(row,"th","A "+choices[0]+" · B "+choices[1])
    for(const j of [0,1]) {
      const k = 2*j+rev
      const a = view.methods[arm].answers[k]
      const win = a==="ABBA"[k]
      const answer = a==="A" || a==="B" ? a+" "+choices[a==="B"?1:0] : (a ? "“"+a+"”" : "Tie")
      const cell = add(row,"td",answer+(win ? " ✓" : " ×"),(win?"right":"wrong")+(j===i?" current":""))
      cell.setAttribute("aria-label",answer+(win ? " correct" : " incorrect"))
    }
  }
  showPrompt()
}
function showPrompt() {
  const m = view.methods[arm]
  const rev = +el("order").value
  const [a,b] = options(story,rev)
  const vars = {a,b,cue:story.cue}
  m.ids.forEach((s,j) => {vars["p"+j] = body(s)})
  el("prompt").textContent = templates[m.ids.length].replace(/\{(cue|a|b|p\d)\}/g,(_,key) => vars[key])
  const answer = m.answers[2*version+rev]
  el("token").textContent = answer ? "First answer · "+JSON.stringify(answer) : "Tied top scores · no answer"
}
function status(q,v) {
  const pos = v.hits.findIndex(h => h.stamp===q.stamp)
  if(pos!==-1) return "Rank "+(pos+1)
  if(seen(q,v)) return "Below top four"
  if(v.selected) return "Older than 16"
  if(v.shared) return "Words skipped"
  return "No shared words"
}
function showSearch() {
  el("lookup").textContent = "Where did "+address(story.stamp)+" rank?"
  story.views.forEach((v,i) => {
    const cells = historyRows[i].cells
    press(cells[0].firstChild,i===cut)
    cells[1].textContent = status(story,v)
    stamps(cells[2].firstChild,v.methods.four.ids,story)
  })
  const word = el("word").value
  const terms = view.terms
  el("word").replaceChildren(...terms.map(([w,n,ids,newer]) =>
    new Option(w+" · "+number(n)+(newer===null ? "" : ids.includes(story.stamp) ? " · source seen" : " · source too old"),w)))
  const chosen = terms.find(t => t[0]===word) || terms.find(t => t[3]!==null) || terms[0]
  el("word").disabled = !chosen
  if(chosen) el("word").value = chosen[0]
  showWord()
  el("rankTitle").textContent = "Best matches at "+number(view.at)+" passages"
  el("work").textContent = view.lookups+" words checked · "+terms.length+" used · "+view.reads+
    " addresses read · "+view.candidates+" distinct passages"
  el("ranks").replaceChildren()
  for(const h of view.hits) {
    const row = add(el("ranks"),"div","")
    add(row,"span",address(h.stamp),"address"+(h.stamp===story.stamp ? " true" : ""))
    add(row,"span",h.matched.join(", "))
    add(row,"b",h.score.toFixed(2)+" pts")
  }
  el("unbounded").textContent = "Searching every match for every indexed cue word instead gives "+list(view.exhaustive)+"."
  el("activity").textContent = "Activity group · "+list(view.methods.group.ids)+". Best match with the hint · "+list(view.methods.hint.ids)+"."
}
function showWord() {
  const t = view.terms[el("word").selectedIndex]
  el("postings").replaceChildren()
  el("position").textContent = ""
  if(!t) {
    el("window").textContent = "No indexed word matches the new lines."
    return
  }
  const [word,n,ids,newer] = t
  el("window").textContent = "Newest first · "+ids.length+" of "+number(n)+" for “"+word+"”"
  stamps(el("postings"),ids,story)
  el("position").textContent = newer===null ? "The source has no entry for this word." :
    "Counting from newest to oldest, the source is number "+number(newer+1)+". "+
    (ids.includes(story.stamp) ? "It earns points here." : "It falls outside the newest 16.")
}
function showTotals() {
  el("totalsTitle").textContent = stories.length+" stories · "+number(view.at)+" passages"
  const rows = el("totals").tBodies[0]
  rows.replaceChildren()
  for(const [key,[title]] of Object.entries(policies)) {
    const row = rows.insertRow()
    if(arm===key) row.className = "selected"
    const x = groups[view.at+"-"+key]
    add(row,"th",title)
    for(const k of ["hit","strict","correct_calls","copy"]) {
      const cell = row.insertCell()
      const n = k==="correct_calls" ? x.calls : x.n
      const bar = add(cell,"span",x[k]+"/"+n,"count")
      bar.style.setProperty("--fill",(100*x[k]/n)+"%")
    }
  }
  el("baseline").textContent = "The name count rule picks whichever name appears more often, for both edits. "+
    "In the whole group, each other story has one of the two names. The source always breaks the tie."
}
const cutButtons = cuts.map((t,i) => button(el("cuts"),number(t),() => selectCut(i)))
const historyRows = cuts.map((t,i) => {
  const row = el("history").tBodies[0].insertRow()
  button(row.insertCell(),number(t),() => selectCut(i))
  row.insertCell()
  add(row.insertCell(),"div","","addresses")
  return row
})
const nameButtons = Array.from(el("names").children)
nameButtons.forEach((b,i) => {b.onclick = () => selectName(i)})
const compare = Object.keys(policies).slice(0,4).map(key => {
  const b = button(el("compare"),policies[key][0],() => selectMethod(key))
  add(b,"span","")
  return [key,b]
})
for(const [key,[title]] of Object.entries(policies)) el("method").add(new Option(title,key))
stories.forEach((q,i) => {
  const terms = last(q).terms
  const t = terms.find(t => t[3]!==null) || terms[0]
  el("story").add(new Option((i+1)+" · "+(t ? t[0] : address(q.stamp)),q.i))
})
const examples = [
  ["Follows the name","one",q => passed(q,best(q))],
  ["Lost over time","one",q => passed(q,q.views[0].methods.one) && !hit(q,best(q))],
  ["Older than 16","one",q => last(q).selected && !seen(q,last(q))],
  ["Top four help","four",q => !hit(q,best(q)) && passed(q,last(q).methods.four)],
  ["Reader slips","four",q => hit(q,last(q).methods.four) && !passed(q,last(q).methods.four)],
  ["Hint helps","hint",q => !hit(q,last(q).methods.four) && passed(q,last(q).methods.hint)],
  ["Lucky guess","one",q => !hit(q,best(q)) && count(best(q))===2],
  ["No shared words","one",q => !last(q).shared]
].map(([label,key,test]) => [label,key,stories.filter(test)])
examples.forEach(([label,key,rows],j) => {
  if(rows.length) el("jump").add(new Option(label,j))
})
el("jump").onchange = () => {
  if(!el("jump").value) return
  const [,key,rows] = examples[+el("jump").value]
  const index = (rows.indexOf(story)+1)%rows.length
  arm = key
  cut = cuts.length-1
  el("jump").value = ""
  selectStory(stories.indexOf(rows[index]))
}
el("story").onchange = () => selectStory(el("story").selectedIndex)
el("method").onchange = () => selectMethod(el("method").value)
el("word").onchange = showWord
el("order").onchange = showPrompt
el("prev").onclick = () => selectStory((el("story").selectedIndex+stories.length-1)%stories.length)
el("next").onclick = () => selectStory((el("story").selectedIndex+1)%stories.length)
if(pilot) el("brand").textContent += " · Pilot"
const [gain,low,high] = delta.map(x => (100*x).toFixed(1))
el("delta").textContent = "At "+number(cuts.at(-1))+" passages, best match minus wrong cue was "+gain+
  " percentage points. The 95% interval was "+low+" to "+high+" across 5,000 resamples of whole stories within the three original gap groups. Only one archive order was tested."
el("footer").textContent = (pilot ? "Pilot only" : "Main comparison")+
  " · Open TinyStories passages · Frozen Qwen2.5-3B-Instruct · Recorded answers replayed offline. No model runs here."
// Begin on a source that drops just beyond the search limit, if available.
const start = stories.find(q => passed(q,q.views[0].methods.one) && !seen(q,last(q)) &&
  last(q).terms.some(t => t[3]===16) && passed(q,last(q).methods.hint) && docs[q.stamp].length<310) ||
  stories.find(q => passed(q,best(q)) && docs[q.stamp].length<310) || stories[0]
selectStory(stories.indexOf(start))
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("html", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Use the smaller pilot split for testing")
    args = parser.parse_args()
    build(args.out.expanduser(), args.html.expanduser(), args.pilot)
