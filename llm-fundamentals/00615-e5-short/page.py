"""Build one offline report from F612, F614, F615 and optionally F616."""
from collections import Counter
import json
from pathlib import Path
import sys


TITLES = {
    "longmemeval": "LongMemEval S · sessions",
    "musique": "MuSiQue · paragraphs",
    "locomoplus": "LoCoMo-Plus · turns",
    "nolima": "NoLiMa · host lines",
    "nolima-fixed": "NoLiMa · isolated target",
    "mqar": "MQAR · bindings", "bridges": "Bridges",
    "chains": "Chains", "revisions": "Revisions", "constraints": "Constraints",
}


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(root, panel, name):
    """Keep only aggregates and a transient join key for each matched question."""
    folder = root / panel
    system = f"../dev/e5_memory/{name}.py"
    report = json.loads((folder / "report.json").read_text())
    reader = report["reader"]
    check(report["k"] == 4 and bool(reader) == (panel == "copy"), folder)
    signature = (report["version"], report["digest"], reader, report["plugins"].get(reader))
    stats = {(r["dataset"], r["scale"]): r for r in report["results"] if r["system"] == system}
    questions, wins, counts = {}, set(), Counter()
    with (folder / "queries.jsonl").open() as stream:
        for r in map(json.loads, stream):
            if r["system"] != system:
                continue
            group = (r["dataset"], r["scale"])
            key = (*group, r["case"], r["index"])
            check(key not in questions and group in stats, "unmatched or duplicate question")
            support = tuple(r["support"] or ())
            questions[key] = (support, r["group"], r["at"])
            counts[group] += 1
            if support:
                hit = set(support) <= set(r["ranking"])
                check(hit == r["scores"]["all"], "wrong retrieval label")
                if group[0] == "longmemeval" and hit:
                    wins.add(key)
    check(stats and counts == {k:r["queries"] for k,r in stats.items()}, folder)
    return signature, stats, questions, wins


def assemble(longflat, longpairs, out, top=None):
    sources = [(longflat, "flat"), (longpairs, "pair_time"), (longpairs, "pair_group"),
               (out / "scan", "flat"), (out / "pairs", "pair_time"), (out / "pairs", "pair_group")]
    if top:
        sources += [(top, "quad_time"), (top, "quad_group")]
    tasks, changes = [], {}
    for panel in ("public", "fixed", "copy", "local"):
        systems = [read(root, panel, name) for root, name in sources]
        sig, first, questions, _ = systems[0]
        check(all((s == sig and q == questions and r.keys() == first.keys())
                  for s, r, q, _ in systems), f"inputs, cutoffs or reader differ on {panel}")
        for group, ref in first.items():
            name, size = group
            n, eligible = ref["queries"], ref["scores"]["all"]["n"]
            label = TITLES[name] + (f" · {size:,} records" if size != "mixed" else "")
            if panel == "copy":
                label += " · copy reader"
            rows = []
            for _, stats, _, wins in systems:
                s = stats[group]
                score = s["scores"]
                check(n == s["queries"] and eligible == score["all"]["n"] == score["any"]["n"]
                      and s["too_many_sources"] == ref["too_many_sources"], label)
                if name == "longmemeval":
                    check(len(wins) == score["all"]["total"], label)
                rows.append(dict(all=score["all"]["total"], any=score["any"]["total"],
                                 em=score["em_all"]["total"] if panel == "copy" else None,
                                 reads=s["reads"]["total"], ms=s["p50_ms"], p95=s["p95_ms"],
                                 write=s["write_ms"]/s["cases"], bytes=s["returned_bytes"]["mean"]))
            tasks.append(dict(label=label, count=n, eligible=eligible, over=ref["too_many_sources"],
                              rows=rows, host=name == "nolima", copy=panel == "copy"))
            if name != "longmemeval":
                continue
            sizes = {k:len(v[0]) for k,v in questions.items() if k[:2] == group and v[0]}
            check(len(sizes) == eligible, "unmatched LongMemEval eligibility")
            for limit in ("all", "multi", 1, 2, 3, 4, "over"):
                selected = {k for k,m in sizes.items() if limit in ("all", m)
                            or (limit == "multi" and m > 1) or (limit == "over" and m > 4)}
                hits = [win & selected for _,_,_,win in systems]
                changes[limit] = dict(n=len(selected), wins=[len(w) for w in hits],
                                      both=[[len(b & w) for b in hits] for w in hits])
    check(changes, "missing LongMemEval")
    tasks.sort(key=lambda t: not t["label"].startswith("LongMemEval"))
    return dict(tasks=tasks, changes=changes, top=bool(top))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Window size and memory retrieval</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f4;color:#17303c;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:3rem 4vw}h1,h2{letter-spacing:-.035em;line-height:1.1}
h1{font-size:clamp(2rem,5vw,3.4rem);margin:.3em 0}h2{margin:1.5em 0 .4em}
p{max-width:86ch;margin:.65rem 0 1rem}small,.note,label{font-size:.91rem;color:#485f69}
#cards,.controls{display:flex;gap:.85rem;flex-wrap:wrap}
article{flex:1 1 235px;background:#113c47;color:white;padding:1.1rem;border-radius:.75rem}
article strong{display:block;font-size:1.9rem;color:#8fe6ce}article div{font-size:.94rem}
label{display:grid;gap:.25rem;max-width:100%;font-weight:650}
select{background:white;font:inherit;font-weight:500;border:1px solid #9aafb2;border-radius:.4rem;
padding:.55em;color:#17303c;min-width:0;width:100%;max-width:100%}
.scroll{overflow:auto;background:white;border-radius:.6rem;margin:.5rem 0}
table{width:100%;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap;font-size:.91rem}
th,td{padding:.6em .85em;text-align:right;border-bottom:1px solid #e5ebea}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dae6e4}td.positive{color:#006c4d}td.negative{color:#983a24}
td.bar{font-weight:650;background:linear-gradient(90deg,#c8ece1 var(--w),transparent var(--w))}
@media(max-width:550px){main{padding:1.6rem 4vw}.controls label{width:100%}table{font-size:.83rem}}
</style>
<main>
<small id="tag"></small>
<h1 id="title"></h1>
<p id="summary"></p>
<div id="cards"></div>
<h2>Which successes survived?</h2>
<p>LongMemEval S · A complete retrieval places every required session in the first four records.
Only questions with evidence count here. Compare the same questions and change the number of
sessions required.</p>
<div class="controls">
<label>Baseline<select id="base"></select></label>
<label>Required sessions<select id="subset"><option value="all">All eligible</option>
<option value="multi">Two or more</option><option value="1">One</option>
<option value="2">Two</option><option value="3">Three</option><option value="4">Four</option>
<option value="over">More than four</option></select></label></div>
<p id="where" class="note" aria-live="polite"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Paired changes">
<table><thead><tr><th>Method · tokens</th><th>Complete</th><th>Kept</th>
<th>Gained</th><th>Lost</th><th>Net</th><th>Retention</th></tr></thead><tbody id="paired"></tbody></table>
</div>
<p class="note">Kept and lost divide the baseline successes. Gained counts newly complete retrievals.
Retention is the fraction of baseline successes kept. A dash means there were no baseline successes.
Questions needing more than four sessions cannot fit.</p>
<h2>Evidence and cost by task</h2>
<label>Benchmark<select id="task"></select></label>
<p id="info" class="note" aria-live="polite"></p>
<div class="scroll" tabindex="0" role="region" aria-label="Task metrics"><table id="metrics"></table></div>
<p>All requires every annotated source. Any requires at least one. Only the MQAR copy reader
checks an answer. Copy requires the exact value together with its evidence.</p>
<p class="note">Comparisons include all vectors scored across all questions, including summaries.
Query p50 and p95 use cached vectors and include the reader on the copy panel.
Write time averages over histories and includes building the index. Bytes average over
all questions and count the original text returned. Offline encoding is excluded.
Read timings as observations from separate runs.</p>
<p class="note">The fixed NoLiMa panel isolates the target. Host wording changes with archive size.
MQAR with and without a reader uses the same probes. All panels are open development checks.</p>
<noscript>Enable JavaScript to explore these local results.</noscript>
</main>
<script>
const data=DATA
const id=s=>document.getElementById(s), num=x=>x.toLocaleString('en-US')
const names=['Flat · 480','Time pairs · 480','Similarity pairs · 480',
             'Flat · 120','Time pairs · 120','Similarity pairs · 120']
if(data.top) names.push('Time ABCD · 120','Similarity ABCD · 120')
const fmt=(x,n)=>n?(100*x/n).toFixed(1)+'%':'—'
const bar=(n,total,label)=>'<td class="bar" style="--w:'+(total?100*n/total:0)+'%">'+label+'</td>'
const rows=(arr,fn)=>arr.map(fn).join('')
const all=data.changes.all
id('tag').textContent='OPEN RETRIEVAL TESTS  /  F612 · F614 · F615'+(data.top?' · F616':'')
id('title').textContent=data.top?'What does a third level change?':'What changes with shorter windows?'
id('summary').textContent='The cards show complete evidence on '+all.n+' eligible LongMemEval questions. '+
 (data.top?'Each arrow compares two levels with three at 120 tokens. The new level encodes four windows together. ':
 'Each arrow compares 480 to 120 WordPieces per window, keeping the same search method. ')+
 'Flat search scans all windows. Two levels add summaries of pairs grouped by time or similarity.'
id('cards').innerHTML=rows(data.top?[6,7]:[3,4,5],i=>{
 const b=i-(data.top?2:3), kept=all.both[i][b]
 return '<article><b>'+names[i].split(' · ')[0]+'</b><strong>'+all.wins[b]+' → '+all.wins[i]+
 '</strong><div>'+kept+' kept · '+(all.wins[i]-kept)+' gained · '+(all.wins[b]-kept)+' lost</div></article>'
})
names.forEach((s,i)=>id('base').add(new Option(s,i)))
id('base').value=data.top?5:0
function update(){
 const b=+id('base').value, c=data.changes[id('subset').value], ref=c.wins[b]
 id('where').textContent=c.n+' eligible questions · '+ref+' baseline successes'
 id('paired').innerHTML=rows(names,(name,i)=>{
  const kept=c.both[i][b], hit=c.wins[i], net=hit-ref
  return '<tr><th scope="row">'+name+'</th><td>'+hit+'/'+c.n+'</td><td>'+kept+
   '</td><td class="positive">'+(hit-kept)+'</td><td class="negative">'+(ref-kept)+
   '</td><td>'+(net>0?'+':'')+net+'</td>'+bar(kept,ref,fmt(kept,ref))+'</tr>'
 })
}
id('base').onchange=id('subset').onchange=update
update()
data.tasks.forEach((t,i)=>id('task').add(new Option(t.label,i)))
function show(){
 const t=data.tasks[+id('task').value]
 id('info').textContent=num(t.eligible)+' eligible for retrieval · '+t.over+' over budget · '+
 num(t.count)+' total queries charged'+(t.host?' · Host wording changes with size':'')
 id('metrics').innerHTML='<thead><tr><th>Method · tokens</th><th>All</th><th>Any</th>'+
 (t.copy?'<th>Copy</th>':'')+'<th>Comparisons</th><th>p50 ms</th><th>p95 ms</th>'+
 '<th>Write ms</th><th>Bytes</th></tr></thead><tbody>'+rows(t.rows,(r,i)=>{
 const val=x=>num(x)+' · '+fmt(x,t.eligible)
 return '<tr><th scope="row">'+names[i]+'</th>'+bar(r.all,t.eligible,val(r.all))+
 '<td>'+val(r.any)+'</td>'+(t.copy?'<td>'+val(r.em)+'</td>':'')+'<td>'+num(r.reads)+
 '</td><td>'+r.ms.toFixed(3)+'</td><td>'+r.p95.toFixed(3)+'</td><td>'+r.write.toFixed(2)+
 '</td><td>'+num(Math.round(r.bytes))+'</td></tr>'
 })+'</tbody>'
}
id('task').onchange=show
show()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        sys.exit("usage: python page.py LONGFLAT LONGPAIRS OUT [TOP]")
    args = list(map(Path, sys.argv[1:]))
    result = json.dumps(assemble(*args), separators=(",", ":"), allow_nan=False)
    (args[-1] / "index.html").write_text(PAGE.replace("DATA", result), encoding="utf8")
