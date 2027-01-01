"""Replay a completed F609 split in one HTML file. Only the local tokenizer is needed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from tokenizers import Tokenizer

from memory_fetch import FILES, digest
from reading_audit import lines
from reading_cases import prompt
from reading_note_audit import PINS, likelihood, masked, recount, writers


def pieces(tok, ids, text):
    """Keep split UTF-8 characters together in the word-by-word display."""
    parts = []
    start = offset = 0
    for end in range(1, len(ids) + 1):
        chunk = tok.decode(ids[start:end], skip_special_tokens=False)
        if text.startswith(chunk, offset):
            parts.append([chunk, end - start])
            offset += len(chunk)
            start = end
    assert start == len(ids) and offset == len(text)
    return parts


def payload(src, out, model, pilot):
    """Check the saved measurements and include only what the viewer can show."""
    if not __debug__:
        raise RuntimeError("Use assertions for F609 data checks")
    split = "pilot" if pilot else "run"
    tokenizer = model / "tokenizer.json"
    assert digest(tokenizer) == FILES[tokenizer.name]
    tok = Tokenizer.from_file(str(tokenizer))
    paths = [src / split / (k + ".jsonl") for k in ("docs", "queries")]
    assert tuple(map(digest, paths)) == PINS[split][:2]
    docs, questions = map(lines, paths)
    folder = out / split
    routes, index, notes, losses, reads, logs = (
        lines(folder / (k + ".jsonl")) for k in ("routes", "index", "notes", "losses", "reads", "logits")
    )
    writers(tok, docs, index, notes)
    totals = recount(tok, questions, routes, docs, index, notes, reads, logs)
    assert totals == json.loads((folder / "scores.json").read_text())
    methods = defaultdict(dict)
    for r in reads:
        records = [dict(text=v["text"], width=v["width"], support=v["support"],
                        answers=[logs[p]["answer"] for p in v["probes"]]) for v in r["records"]]
        methods[r["i"]][r["arm"]] = dict(ids=r["ids"], records=records, strict=r["strict"])

    contexts, stories = {}, []
    offset = 0
    for q, route in zip(questions, routes, strict=True):
        assert q["i"] == route["i"]
        offset = likelihood(tok, q, route, docs, index, notes, losses, offset)
        trace = route["modes"]["pairs"]
        assert trace["at"] == len(docs)
        candidates = []
        for hit, score in zip(trace["hits"], route["scores"], strict=True):
            stamp = hit["stamp"]
            views = {k: losses[i] for k, i in score["examples"].items()}
            texts = {k: tok.decode(v["context"], skip_special_tokens=False) for k, v in views.items()}
            assert contexts.setdefault(stamp, texts) == texts
            # Round only for the token shading. Keep full precision on the means and order.
            nll = {k: [round(x, 5) for x in v["nll"]] for k, v in views.items() if k != "extract"}
            candidates.append(dict(stamp=stamp, matched=hit["matched"], loss=score["loss"], nll=nll))
        stories.append(dict(i=q["i"], stamp=q["stamp"], pair=q["pair"], base=q["base"], cue=q["cue"],
                            seen=q["stamp"] in trace["candidates"], count=len(trace["candidates"]),
                            parts=pieces(tok, route["suffix"], masked(q["cue"])), candidates=candidates,
                            methods=methods[q["i"]]))
    assert offset == len(losses)
    templates = [prompt(passages, "{cue}", ["{a}", "{b}"]) for passages in ([], ["{text}"])]
    return dict(pilot=pilot, size=len(docs), stories=stories, contexts=contexts, templates=templates,
                groups=totals["groups"], kept=totals["kept"], delta=totals["delta"])


def build(src, out, html, pilot=False, model=Path("/tmp/frozen590/Qwen2.5-3B-Instruct")):
    data = payload(src, out, model, pilot)
    packed = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html.parent.mkdir(parents=True, exist_ok=True)
    html.write_text(HTML.replace("%%DATA%%", packed.replace("<", r"\u003c")), encoding="utf-8")
    print(html, html.stat().st_size, "bytes,", len(data["stories"]), "stories,",
          len(data["contexts"]), "distinct shortlisted passages")


HTML = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>What did the note leave out? · F609</title>
<style>
:root{--ink:#192f3a;--teal:#086358;--soft:#e2f1e9;--paper:#f6f5ef;--line:#d5ded9;--dim:#51646c;
--rust:#94411b;--peach:#ffebdc;--gold:#f8db8f}
*{box-sizing:border-box;min-width:0}
[hidden]{display:none!important}
body{margin:0;color:var(--ink);background:var(--paper);font:15px/1.48 system-ui,sans-serif;
font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1140px;margin:auto;padding:18px 28px}
h1,h2,h3,p,pre{margin:0}
h1,h2,.passage{font:normal 18px/1.45 Georgia,serif}
h1{font-size:clamp(32px,4.2vw,48px);letter-spacing:-.035em;line-height:1.16;margin:14px 0 7px}
h2{font-size:28px;letter-spacing:-.02em}h3{font-size:16px}
.small{font-size:13px;color:var(--dim)}
.row,header,nav,.brand{display:flex;align-items:center;flex-wrap:wrap;gap:8px}
header,.row{justify-content:space-between}
header{padding-bottom:10px;border-bottom:1px solid #bfcdc6}
nav{font-size:14px;gap:19px}
a,summary{color:var(--teal);text-underline-offset:3px;font-weight:600}
.k,label,.brand{font:650 11.5px/1.4 ui-monospace,monospace;color:var(--teal);
letter-spacing:.075em;text-transform:uppercase}
.brand{gap:11px}label{display:grid;gap:6px}
button,select,summary,input{cursor:pointer}
select,button{min-height:41px;padding:7px 11px;border-radius:8px;border:1px solid #adbfba;
color:var(--ink);background:white;font:600 14px/1.25 system-ui;max-width:100%}
select{width:100%;text-overflow:ellipsis}
button:hover,select:hover{background:#e9f4ee}
button[aria-pressed=true]{color:white;background:var(--teal);border-color:var(--teal)}
:focus-visible{outline:3px solid #c85b12;outline-offset:2px}
.controls{display:grid;grid-template-columns:1fr 1fr 1.15fr;gap:14px;align-items:end;margin:19px 0 13px}
#jump{color:var(--teal)}
.segment{display:flex}.segment>*{border-radius:0;flex:1}
.segment>:first-child{border-radius:8px 0 0 8px}
.segment>:last-child{border-radius:0 8px 8px 0}
.segment>:not(:first-child){margin-left:-1px}
.segment>:is(:hover,:focus-visible,[aria-pressed=true]){position:relative}
#prev,#next{font-size:21px;flex:0 0 42px;padding:5px}
#names button{min-width:68px;min-height:36px}
#names button[aria-pressed=true]{color:var(--ink);background:var(--gold);border-color:#dca645}
.sheet,section{background:white;border:1px solid var(--line);border-radius:15px}
.sheet,.split{display:grid;grid-template-columns:1fr 1fr}
article,section{padding:19px}
#book{background:#fffcf6;border-radius:15px 0 0 15px;border-right:1px solid var(--line)}
.passage{margin-top:10px;white-space:pre-wrap}
mark{background:var(--gold);color:#352b15;border-radius:3px;padding:0 2px;font-weight:bold}
#divider{display:flex;align-items:center;gap:10px;margin:19px 0 14px;color:var(--dim);font-size:13px}
#divider:after,#divider:before{content:"";flex:1;border-top:1px dashed #adb7b2}
#cue{color:#28454d}
#read{margin:10px 0 12px;background:#f4f7f5;border-left:3px solid #72ab9b;padding:10px 13px}
#read .passage{margin:5px 0}
#verdict{padding:9px 12px;border-radius:9px;margin:10px 0;background:var(--peach);color:var(--rust)}
#verdict.good{background:var(--soft);color:var(--teal)}
#verdict p{font-size:14px;margin-top:4px}
table{width:100%;table-layout:fixed;border-collapse:collapse;text-align:center;font-size:14px}
th,td{padding:8px 4px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}
thead th{font-size:12px;color:var(--dim);font-weight:600;vertical-align:bottom}
#answers thead th:first-child{width:38%}
#answers tbody th{font-weight:500}
#answers .current{background:#fff6dd}
#answers thead .current{background:#ffedba;color:var(--ink)}
#answers td{font-weight:650}
.miss{color:var(--rust)}.right{color:var(--teal)}
details{margin-top:13px;border-top:1px solid var(--line);padding-top:11px}
summary{font-size:14px}
details p,details label,section>p,#rule,#explain,#allScores{margin-top:8px}
pre{margin-top:10px;padding:12px;background:var(--paper);border-radius:8px;white-space:pre-wrap;
font:13px/1.5 ui-monospace,monospace;overflow-wrap:anywhere}
#compare{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:9px 0 18px}
#compare button{display:grid;text-align:left;gap:4px;padding:10px 13px}
#compare span{font-weight:500;font-size:13px}
section{margin-top:16px}
.split{gap:24px;margin:16px 0 0;align-items:start}
#rank th:first-child{width:31%}
#rank th,#rank td{padding:3px}
#rank button{min-height:32px;font-size:13px;padding:5px;width:100%}
#rank tbody button{text-align:left;font-family:ui-monospace,monospace}
#rank .target{box-shadow:inset 0 0 0 2px #e7af3e}
#rank .current,#allScores .current{background:#f4f7f5}
.bar{display:block;padding:4px 0;background:linear-gradient(to right,#d0eadf var(--fill),#f3f6f4 var(--fill));border-radius:3px}
.best{font-weight:bold;color:var(--teal);box-shadow:inset 0 0 0 1px #499c89}
#trace{border:1px solid var(--line);border-radius:11px;padding:15px}
#trace h3,#trace p{margin-bottom:8px}
#trace .passage{font-size:17px;margin-top:4px}
#trace summary{padding-bottom:4px}
#trace>details{margin:0 0 12px;padding-top:6px}
#heat{line-height:1.7}
#heat span{cursor:pointer}
#heat .active{outline:2px solid #3c515a;border-radius:2px}
.legend{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}
.legend b{font-size:12px;padding:2px 7px;background:#a7dfd0;border-radius:4px}
.legend b+b{background:#ffc899}
input[type=range]{width:100%;margin:7px 0;accent-color:var(--teal)}
#focus{font-size:14px}
#allScores th:first-child{width:30%}
#allScores button{min-height:34px;font-size:13px;text-align:left;width:100%}
footer{margin:20px 0}
@media(max-width:880px){
main{padding:16px}.controls{grid-template-columns:1fr 1fr;gap:10px}
.controls>:last-child{grid-column:1/-1}
article,section{padding:16px}.passage{font-size:17px}
.sheet,.split{grid-template-columns:100%}
#book{border-radius:15px 15px 0 0;border-right:0;border-bottom:1px solid var(--line)}
#compare{grid-template-columns:1fr 1fr;gap:7px}
.split{gap:14px}#trace{grid-row:1}
}
@media(max-width:560px){
body{font-size:14px}main{padding:14px 10px}
header{gap:12px}.brand{gap:6px}.brand,.k,label{font-size:10.5px}
nav{font-size:13px;gap:13px}article,section,#trace{padding:13px}
h2{font-size:24px}
.controls{grid-template-columns:1fr;gap:8px;margin:14px 0 12px}
select,button{font-size:13px;padding:7px}
#names button{min-width:50px}
#compare button{padding:9px}
#answers tbody th{font-size:12px}
th,td{padding:7px 2px}
table,#compare span,.small{font-size:12px}
#rank button,#allScores button{font-size:12px;padding:5px 3px}
#rank th,#rank td,#allScores th,#allScores td{padding:5px 1px}
#rank th:first-child{width:33%}
#rank thead button,#allScores thead th{font-size:11px}
#allScores th:first-child{width:33%}
#allScores td{font-size:clamp(11px,3.3vw,13px)}
}
</style></head>
<body><main>
<header>
<div class=brand><svg width="29" height="24" viewBox="0 0 29 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round" aria-hidden="true">
<path d="M2 4Q9 2 14.5 6Q20 2 27 4V21Q20 19 14.5 22Q9 19 2 21Z M14.5 6V22"/>
<path d="M19 2H23V12L21 10L19 12Z" fill="#e7a53d" stroke="none"/></svg>
<span id=brand>Continuous memory · F609</span></div>
<nav><a href="#search">Compare predictions</a><a href="#results">All stories</a></nav>
</header>
<h1>What did the note leave out?</h1>
<p id=summary></p>
<div class=controls id=reader>
<div><label for=story>Story</label><div class=segment style="margin-top:6px">
<button id=prev aria-label="Previous story">‹</button><select id=story></select><button id=next aria-label="Next story">›</button></div></div>
<label>Jump to an example<select id=jump><option value="">Choose a case…</option></select></label>
<label>How to find and read the memory<select id=method></select></label>
</div>
<div class=sheet>
<article id=book>
<div class=row><h3 id=source></h3>
<div id=names class=segment role=group aria-label="Change the name in the opening"><button></button><button></button></div></div>
<p id=earlier class=passage></p>
<div id=divider></div>
<div class=k>Returning paragraph · unchanged</div>
<p id=cue class=passage></p>
</article>
<article>
<div class=row><h3 id=policy></h3><span class=small id=rate></span></div>
<p id=rule></p>
<div id=read><div class=k id=sent></div><p class=passage id=evidence></p><p id=support class=small></p></div>
<div id=verdict aria-live=polite>
<div class=row><h3 id=result></h3><b id=correct></b></div>
<p id=reason></p></div>
<table id=answers aria-label="Answers for both versions of the opening with both option orders"></table>
<p class=small id=explain>Each column changes one name in the opening. Each row swaps the order of the two choices. A pass needs the right memory, the right name in both versions and all four answers correct.</p>
<details id=inspect><summary>See the prompt and first answer</summary>
<label>Order of choices<select id=order></select></label>
<pre id=prompt></pre><p id=token></p>
<p class=small>Qwen sees the passage above without archive numbers or highlights. Only an unambiguous first token of A or B can score.</p>
</details>
</article>
</div>
<div class=k style="margin-top:14px">Compare on this story</div><div id=compare></div>
<section id=search>
<div class=row><h2>Which memory predicts these lines?</h2><a href="#reader">Back to story ↑</a></div>
<p id=path></p>
<p id=leaders></p>
<p class=small>Before prediction, we replace 16 possible names with Alex in the openings and returning text. The model writes a separate note from each masked opening. Only after choosing an address can the reader see evidence written with the real names.</p>
<div class=split id=prediction>
<div>
<p class=small style="margin-bottom:8px">Order by a column, then select an address to inspect. Lower loss means the returning words were more likely. Gold marks the true opening.</p>
<table id=rank aria-label="Mean prediction loss on the returning paragraph in nats per token">
<thead><tr><th><button data-sort=word>Word rank</button></th><th><button data-sort=note>Note</button></th>
<th><button data-sort=source>Opening</button></th><th><button data-sort=extract>Extract</button></th></tr></thead><tbody></tbody>
</table>
<p class=small style="margin-top:8px">Each bar starts at zero. Smaller is better. Scores are mean negative log probabilities in nats per token, rounded here. Word rank breaks exact ties.</p>
</div>
<div id=trace>
<label>Inspect a memory<select id=address></select></label>
<p id=matched class=small style="margin-top:8px"></p>
<div class=k>Note used for prediction</div><p class=passage id=note></p>
<details><summary>See the masked opening and its extract</summary>
<p id=masked class=passage></p><div class=k>Extract</div><p id=extract class=passage></p>
<p class=small>The extract joins the first and last pieces of this opening, up to the length of the note in tokens. It can cut through words.</p>
</details>
<h3>Where the predictions differ</h3>
<p class=small>Each color shows which text at this address made the next piece more likely. Select a piece or use the slider to see its loss.</p>
<div class=legend><b>Note better</b><b>Opening better</b></div>
<p id=heat class=passage></p>
<input id=position type=range min=0 aria-label="Piece of returning paragraph">
<p id=focus aria-live=polite></p>
<p class=small>Darker color means a larger difference, up to four times as likely. Both predictions include the preceding words of this return.</p>
</div>
</div>
<details><summary>How did the shortlist form?</summary>
<p>Search takes up to 12 rare words from the returning paragraph, excluding the possible names. It samples matches across time, spending up to half its visits on pairs of words. It ranks candidates by all shared terms, giving more weight to rare matches and a penalty for larger vocabularies. Up to 16 passages enter the prediction test.</p>
<p>The same frozen model writes each note before seeing the return, then scores each piece of the actual return given the candidate, two line breaks and all earlier pieces. It never sees the question or the two choices during ranking.</p>
</details>
</section>
<section id=results>
<div class=row><h2 id=totalsTitle></h2><a href="#reader">Back to story ↑</a></div>
<p id=coverage></p>
<p>Select a method to see it on the current story. Each number counts stories. A hit finds the true opening. “Names” requires a hit and the correct spelling in each version. “4 right” counts correct answers even without that evidence. A pass requires all three.</p>
<table id=allScores aria-label="Results for each search and reading method">
<thead><tr><th>Find → read</th><th>Hit</th><th>Names</th><th>4 right</th><th>Pass</th><th>Copy</th></tr></thead><tbody></tbody></table>
<p id=retained></p>
<p class=small>“Copy” chooses the more frequent name in each version. Ties fail. Supplying the address skips search and isolates what the reader can do with the available text.</p>
<details><summary>How uncertain are the differences?</summary><p id=intervals></p>
<p class=small>These 95% intervals use 5,000 paired resamples of whole stories within three original gap groups. They cover one archive order on these open examples. A name can be copied directly from an opening.</p>
</details>
</section>
<footer class=small id=footer></footer>
</main>
<script id=data type="application/json">%%DATA%%</script>
<script>
"use strict"
const el = id => document.getElementById(id)
const {pilot,size,stories,contexts,templates,groups,kept,delta} = JSON.parse(el("data").textContent)
const policies = {
  compact: ["Note → note","Rank by the notes’ predictions. Answer from a note written with the names visible."],
  reopen: ["Note → opening","Keep the winning note’s address. Reopen the full passage there to answer."],
  extract: ["Note → extract","Keep the winning note’s address. Read just the beginning and end of the passage."],
  raw_rank: ["Opening → opening","Rank by the full openings’ predictions. Read the winning opening."],
  extract_rank: ["Extract → opening","Rank by predictions from the beginning and end of each opening. Read the winner in full."],
  lexical: ["Words and pairs → opening","Read the first word match from the shortlist, before scoring predictions."],
  newest: ["F608 → opening","Read the winner from F608’s search of the newest matches for each word."],
  rotated: ["Shifted scores → opening","Give each candidate the next note’s score in word order, wrapping around. Read the winning passage."],
  oracle_note: ["Given source → note","Supply the right address and answer from its note."],
  oracle_extract: ["Given source → extract","Supply the right address and read the beginning and end of the opening."],
  oracle: ["Given source → opening","Supply the right opening in full."],
  off: ["No memory","Ask with only the returning paragraph and the two names."]
}
const count = stories.length
const number = n => n.toLocaleString("en-US")
const hit = (q,m) => m.ids[0]===q.stamp
const both = m => m.records.every(v => v.support)
const source = q => q.candidates.find(c => c.stamp===q.stamp)
const order = (q,key) => key==="word" ? q.candidates :
  [...q.candidates].sort((a,b) => a.loss[key]-b.loss[key])
const options = (q,rev) => rev ? [...q.pair].reverse() : q.pair
const grade = (m,v,r) => m.records[v].answers[r]===(r===v ? "A" : "B")
const pressed = (b,which) => b.setAttribute("aria-pressed",String(which))
function add(parent,tag,text,cls="") {
  const child = document.createElement(tag)
  child.className = cls
  child.textContent = text
  parent.append(child)
  return child
}
function button(parent,label,action) {
  const b = add(parent,"button",label)
  b.onclick = action
  return b
}
function bar(cell,value,fraction) {
  const b = add(cell,"span",value,"bar")
  b.style.setProperty("--fill",(100*fraction)+"%")
  return b
}
let story, version, memory, key="compact", sort="note"
function highlight(id,text) {
  const p = el(id)
  p.replaceChildren()
  const pattern = new RegExp("\\b("+story.pair.join("|")+")\\b","g")
  for(const part of text.split(pattern)) {
    if(story.pair.includes(part)) add(p,"mark",part)
    else p.append(part)
  }
}
function showPrompt() {
  const m = story.methods[key]
  const v = m.records[version]
  const r = el("order").selectedIndex
  const [a,b] = options(story,r)
  const values = {cue:story.cue,a,b,text:v.text}
  el("prompt").textContent = templates[m.ids.length].replace(/\{(cue|a|b|text)\}/g,(_,name) => values[name])
  const answer = v.answers[r]
  el("token").textContent = answer ? "First answer · "+JSON.stringify(answer) : "Tied first tokens"
}
function selectName(v) {
  version = v
  const m = story.methods[key]
  const record = m.records[v]
  const name = story.pair[v]
  nameButtons.forEach((b,i) => {
    b.textContent = story.pair[i]
    pressed(b,i===version)
  })
  highlight("earlier",story.methods.oracle.records[v].text)
  const view = key.endsWith("extract") ? "Extract" : ["compact","oracle_note"].includes(key) ? "Note" : "Opening"
  el("sent").textContent = m.ids.length ? view+" #"+m.ids[0]+" sent to Qwen · "+record.width+" tokens" : "No passage sent"
  highlight("evidence",m.ids.length ? record.text : "")
  el("support").textContent = !m.ids.length ? "The reader sees only the question and new lines." :
    (record.support ? name+" appears here." : name+" is missing.")+
    (hit(story,m) ? " This is the right address." : " This is a different story.")
  for(const row of el("answers").rows) {
    story.pair.forEach((_,i) => row.cells[i+1].classList.toggle("current",i===v))
  }
  showPrompt()
}
function describe(q,m) {
  if(!m.ids.length) return "No evidence"
  if(!hit(q,m)) return "Wrong opening"
  if(!both(m)) return "Missing name"
  return m.strict ? "Passed" : "Reader error"
}
function selectMethod(k) {
  key = k
  el("method").value = k
  const m = story.methods[k]
  const score = groups[k]
  el("policy").textContent = policies[k][0]
  el("rate").textContent = score.strict+" of "+score.n+" stories passed"
  el("rule").textContent = policies[k][1]
  el("verdict").classList.toggle("good",m.strict)
  el("result").textContent = describe(story,m)
  const absent = story.pair.filter((_,i) => !m.records[i].support)
  el("reason").textContent = !m.ids.length ? "There is no earlier evidence for either version." :
    !hit(story,m) ? "Only #"+story.stamp+" changes. Both versions send the same text from #"+m.ids[0]+"." :
    absent.length ? "The evidence leaves out "+absent.join(" and ")+"."+
      (story.methods.reopen.strict && ["compact","extract"].includes(k) ? " Reopening #"+story.stamp+" passes." : "") :
    m.strict ? "The answer follows the name even when the choices swap." :
    "Both names survive in their versions, but the reader misses at least one choice."
  const table = el("answers")
  table.replaceChildren()
  const row = table.createTHead().insertRow()
  add(row,"th","Choice order")
  story.pair.forEach(name => add(row,"th","If "+name))
  const body = table.createTBody()
  let correct = 0
  for(const r of [0,1]) {
    const names = options(story,r)
    const tr = body.insertRow()
    add(tr,"th","A "+names[0]+" · B "+names[1])
    for(const v of [0,1]) {
      const ok = grade(m,v,r)
      const answer = m.records[v].answers[r]
      const choice = names[["A","B"].indexOf(answer)]
      correct += Number(ok)
      const text = choice || (answer ? JSON.stringify(answer) : "Tie")
      add(tr,"td",text+(ok ? " ✓" : " ×"),ok ? "right" : "miss")
    }
  }
  el("correct").textContent = correct+" of 4 right"
  for(const [arm,b] of compare) {
    const other = story.methods[arm]
    pressed(b,arm===k)
    b.lastChild.textContent = other.ids.length ? "#"+other.ids[0]+" · "+describe(story,other) : "No evidence"
  }
  for(const [arm,b] of scores) {
    pressed(b,arm===k)
    b.closest("tr").classList.toggle("current",arm===k)
  }
  selectName(version)
}
const sortButtons = Array.from(el("rank").querySelectorAll("thead button"))
function showLoss() {
  const pos = el("position").valueAsNumber
  const spans = el("heat").children
  for(const span of spans) span.classList.toggle("active",span===spans[pos])
  el("focus").textContent = spans[pos].title
  el("position").setAttribute("aria-valuetext",spans[pos].title)
}
function inspect(stamp) {
  memory = story.candidates.find(c => c.stamp===stamp)
  el("address").value = stamp
  for(const b of el("rank").querySelectorAll("tbody button")) {
    const active = +b.value===stamp
    pressed(b,active)
    b.closest("tr").classList.toggle("current",active)
  }
  el("matched").textContent = "Matched words · "+memory.matched.join(", ")
  const context = contexts[stamp]
  for(const [id,field] of [["note","note"],["masked","source"],["extract","extract"]]) {
    el(id).textContent = context[field]
  }
  const line = el("heat")
  const slider = el("position")
  line.replaceChildren()
  slider.max = story.parts.length-1
  let start = 0, largest = -1
  story.parts.forEach(([chunk,n],pos) => {
    const total = view => memory.nll[view].slice(start,start+n).reduce((a,b) => a+b,0)
    const note = total("note"), opening = total("source")
    start += n
    const piece = add(line,"span",chunk)
    const diff = opening-note
    const color = diff>0 ? "167,223,208" : "255,200,153"
    piece.style.backgroundColor = "rgba("+color+","+Math.min(1,Math.abs(diff)/Math.log(4))+")"
    piece.title = JSON.stringify(chunk)+" · "+n+" token"+(n===1 ? "" : "s")+
      " · Note "+note.toFixed(3)+" · Opening "+opening.toFixed(3)+" nats"
    piece.onclick = () => {
      slider.value = pos
      showLoss()
    }
    if(pos===0 || (/[a-z]/i.test(chunk) && Math.abs(diff)>largest)) {
      if(/[a-z]/i.test(chunk)) largest = Math.abs(diff)
      slider.value = pos
    }
  })
  showLoss()
}
function sortChart(k) {
  sort = k
  const sorted = order(story,k)
  const body = el("rank").tBodies[0]
  body.replaceChildren()
  el("address").replaceChildren()
  const fields = ["note","source","extract"]
  const best = fields.map(field => order(story,field)[0].stamp)
  const max = Math.max(...sorted.flatMap(c => Object.values(c.loss)))
  sortButtons.forEach(b => {
    pressed(b,b.dataset.sort===k)
    const th = b.closest("th")
    if(b.dataset.sort===k) th.setAttribute("aria-sort","ascending")
    else th.removeAttribute("aria-sort")
  })
  sorted.forEach((c,index) => {
    const tr = body.insertRow()
    const s = c.stamp
    const target = s===story.stamp
    const label = (index+1)+" · #"+s
    const b = button(tr.insertCell(),label,() => {
      inspect(s)
      if(matchMedia("(max-width:880px)").matches) el("trace").scrollIntoView()
    })
    b.value = s
    b.classList.toggle("target",target)
    b.setAttribute("aria-label","Rank "+(index+1)+", memory "+s+(target ? ", true opening" : ""))
    el("address").add(new Option(label+(target ? " · true opening" : "")+" · "+c.matched.slice(0,2).join(", "),s))
    fields.forEach((field,i) => {
      const loss = c.loss[field]
      const item = bar(tr.insertCell(),loss.toFixed(3),loss/max)
      item.classList.toggle("best",best[i]===s)
      item.title = String(loss)
    })
  })
  inspect(sorted[0].stamp)
}
function showRanking() {
  const candidates = story.candidates
  const i = candidates.indexOf(source(story))
  const n = candidates.length
  el("path").textContent = "Word search found "+story.count+" candidates and kept "+n+". "+
    "Opening #"+story.stamp+(i>=0 ? " ranked "+(i+1)+" of "+n+" by word match." :
      story.seen ? " fell below the shortlist." : " was missing from the candidates.")
  el("prediction").hidden = !n
  if(!n) {
    el("leaders").textContent = "No memory reached the prediction test."
    return
  }
  const winner = field => "#"+order(story,field)[0].stamp
  const position = field => order(story,field).indexOf(source(story))+1
  el("leaders").textContent = "The best note came from "+winner("note")+". The best full opening was "+
    winner("source")+"."+(i>=0 ? " The true passage ranked "+position("note")+" by note and "+
      position("source")+" by opening." : "")
  sortChart(sort)
}
function selectStory(i) {
  story = stories[i]
  version = story.base
  el("story").selectedIndex = i
  el("source").textContent = "True opening #"+story.stamp
  el("divider").textContent = number(size-story.stamp)+" more passages stored"
  el("cue").textContent = story.cue
  el("order").replaceChildren(...[0,1].map(r => {
    const [a,b] = options(story,r)
    return new Option("A · "+a+"   /   B · "+b,r)
  }))
  selectMethod(key)
  showRanking()
}
const nameButtons = Array.from(el("names").children)
nameButtons.forEach((b,i) => {b.onclick = () => selectName(i)})
sortButtons.forEach(b => {b.onclick = () => sortChart(b.dataset.sort)})
const compare = [["compact","Read the note"],["reopen","Reopen its passage"],
                 ["raw_rank","Rank full openings"],["lexical","Use word matches"]].map(([arm,title]) => {
  const b = button(el("compare"),title,() => selectMethod(arm))
  add(b,"span","")
  return [arm,b]
})
const scores = Object.entries(policies).map(([arm,[title]]) => {
  el("method").add(new Option(title,arm))
  const tr = el("allScores").tBodies[0].insertRow()
  const b = button(tr.insertCell(),title,() => {
    selectMethod(arm)
    el("method").focus({preventScroll:true})
    el("reader").scrollIntoView()
  })
  const g = groups[arm]
  for(const name of ["hit","supported","answer","strict","copy"]) {
    bar(tr.insertCell(),g[name],g[name]/g.n)
  }
  return [arm,b]
})
stories.forEach((q,i) => {
  const word = (source(q) || q.candidates[0])?.matched[0]
  el("story").add(new Option((i+1)+" · "+(word || "#"+q.stamp)+" · "+q.pair.join(" / "),q.i))
})
const examples = [
  ["Reopening restores a name",q => !both(q.methods.compact) && q.methods.reopen.strict],
  ["The note is enough",q => q.methods.compact.strict],
  ["Note wins, word search misses",q => !hit(q,q.methods.lexical) && hit(q,q.methods.compact)],
  ["Opening wins, note misses",q => !hit(q,q.methods.compact) && hit(q,q.methods.raw_rank)],
  ["Note wins, opening misses",q => hit(q,q.methods.compact) && !hit(q,q.methods.raw_rank)],
  ["Neither ranks it first",q => source(q) && !hit(q,q.methods.compact) && !hit(q,q.methods.raw_rank)],
  ["Below the shortlist",q => q.seen && !source(q)],
  ["Search never finds it",q => !q.seen],
  ["Reader misses a visible name",q => hit(q,q.methods.compact) && both(q.methods.compact) && !q.methods.compact.strict]
].map(([title,test]) => [title,stories.filter(test)])
examples.forEach(([title,rows],i) => {
  if(rows.length) el("jump").add(new Option(title+" · "+rows.length,i))
})
el("jump").onchange = () => {
  if(!el("jump").value) return
  const rows = examples[+el("jump").value][1]
  const next = rows[(rows.indexOf(story)+1)%rows.length]
  key = "compact"
  sort = "note"
  el("jump").value = ""
  selectStory(stories.indexOf(next))
}
el("story").onchange = () => selectStory(el("story").selectedIndex)
el("method").onchange = () => selectMethod(el("method").value)
el("order").onchange = showPrompt
el("address").onchange = () => inspect(+el("address").value)
el("position").oninput = showLoss
el("prev").onclick = () => selectStory((el("story").selectedIndex+count-1)%count)
el("next").onclick = () => selectStory((el("story").selectedIndex+1)%count)
if(pilot) el("brand").textContent += " · Pilot"
el("summary").textContent = "Among "+number(size)+" passages, notes found "+groups.compact.hit+
  " of "+count+" openings. Qwen passed "+groups.compact.strict+" stories using notes and "+
  groups.reopen.strict+" by reopening the same passages."
el("totalsTitle").textContent = "All "+count+(pilot ? " pilot" : "")+" stories"
el("coverage").textContent = "The shortlist contained "+stories.filter(source).length+
  " true openings. Ranking by note put "+groups.compact.hit+" first. Ranking by the full text put "+
  groups.raw_rank.hit+" first."
el("retained").textContent = "With the right address supplied, notes preserved "+kept+" of "+
  groups.oracle.strict+" stories that passed with the full opening."
function interval(baseline,title) {
  const [gain,low,high] = delta["compact-"+baseline].map(x => (x*100).toFixed(1))
  return "Reading the winning note minus "+title+" gave "+gain+" percentage points, with an interval from "+low+" to "+high+"."
}
el("intervals").textContent = interval("newest","F608")+" "+interval("lexical","word and pair search with reopening")
el("footer").textContent = (pilot ? "Pilot only" : "Main comparison")+
  " · Open TinyStories passages · Frozen Qwen2.5-3B-Instruct · Recorded answers replayed offline. No model runs here."
const shortest = rows => [...rows].sort((a,b) => a.methods.oracle.records[0].text.length-b.methods.oracle.records[0].text.length)[0]
const start = shortest(examples[0][1].filter(q => !q.methods.compact.records[q.base].support)) ||
  shortest(examples[0][1]) || shortest(examples[1][1]) || stories[0]
selectStory(stories.indexOf(start))
</script></body></html>"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help="F608 results directory")
    parser.add_argument("out", type=Path, help="F609 results directory")
    parser.add_argument("html", type=Path)
    parser.add_argument("--pilot", action="store_true", help="Show the smaller pilot split")
    parser.add_argument("--model", type=Path, default=Path("/tmp/frozen590/Qwen2.5-3B-Instruct"),
                        help="Directory containing F590's pinned tokenizer.json")
    args = parser.parse_args()
    build(args.src.expanduser(), args.out.expanduser(), args.html.expanduser(), args.pilot, args.model.expanduser())
