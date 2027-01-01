"""Build an offline F618 comparison from the matched logs. Only aggregates enter the page."""
import json
from pathlib import Path
import runpy
import sys

SHARED = runpy.run_path(str(Path(__file__).resolve().parents[1] / "00615-e5-short/page.py"))
check = SHARED["check"]
LEVELS = ("octet_reads", "quad_reads", "pair_reads", "leaf_reads")


def stages(folder, questions, total):
    expected = {k for k in questions if k[0] == "longmemeval"}
    seen = set()
    counts = [0] * len(LEVELS)
    with (folder / "visited.jsonl").open() as stream:
        for r in map(json.loads, stream):
            if r["system"] != "../dev/e5_memory/octets.py" or r["dataset"] != "longmemeval":
                continue
            key = (r["dataset"], r["scale"], r["case"], r["index"])
            check(key not in seen and key in expected, "duplicate or unexpected search trace")
            seen.add(key)
            for i, name in enumerate(LEVELS):
                check(isinstance(r[name], int) and r[name] >= 0, name)
                counts[i] += r[name]
    check(seen == expected and sum(counts) == total, "missing trace or incorrect comparison total")
    return counts


def retention(questions, systems):
    sizes = {k: len(v[0]) for k, v in questions.items() if k[0] == "longmemeval" and v[0]}
    result = {}
    for limit in ("all", "multi", 1, 2, 3, 4, "over"):
        selected = {k for k, n in sizes.items() if limit in ("all", n)
                    or (limit == "multi" and n > 1) or (limit == "over" and n > 4)}
        hits = [wins & selected for _, _, _, wins in systems]
        result[limit] = dict(n=len(selected), wins=[len(w) for w in hits],
                             both=[[len(a & b) for b in hits] for a in hits])
    return result


def survival(path, complete, levels):
    primary = json.loads(path.read_text())["primary"]
    check(primary["dataset"] == "longmemeval" and primary["all"] == complete["wins"][4]
          and [primary[key] for key in LEVELS] == levels, "summary differs from search logs")
    kept = complete["both"][3][4]
    lost = complete["wins"][3] - kept
    counts = primary["survival"]
    for group, expected in (("retained", kept), ("lost", lost), ("lost_missing_only", lost)):
        row = counts[group]
        check(row["n"] == expected, f"mismatched {group} count")
        sessions = best = expected
        for stage in ("octets", "quads", "visited"):
            check(0 <= row["best_"+stage] <= best and row["best_"+stage] <= row[stage] <= sessions,
                  f"invalid coverage at {group} / {stage}")
            sessions, best = row[stage], row["best_"+stage]
    check(counts["retained"]["visited"] == kept and counts["lost"]["octets"] == lost
          and counts["lost"]["best_octets"] == counts["lost_missing_only"]["best_octets"],
          "session or missing-window diagnosis changed")
    return counts


def assemble(out, ref):
    paths = [(out, "long_scan", "Flat · 480"), (ref / "scan", "flat", "Flat · 120"),
             (ref / "pairs", "pair_group", "2 levels · 120"), (out, "mean_group", "3 levels · 120"),
             (out, "octets", "4 levels · 120")]
    tasks, changes, levels = [], {}, []
    for panel in ("public", "fixed", "copy", "local"):
        systems = [SHARED["read"](folder, panel, name) for folder, name, _ in paths]
        sig, first, questions, _ = systems[0]
        check(all(s == sig and q == questions and r.keys() == first.keys() for s, r, q, _ in systems),
              f"unmatched inputs, cutoff or reader on {panel}")
        for group, base in first.items():
            name, size = group
            n, eligible = base["queries"], base["scores"]["all"]["n"]
            label = SHARED["TITLES"][name] + (f" · {size:,} records" if size != "mixed" else "")
            if panel == "copy":
                label += " · copy reader"
            rows = []
            for _, stats, _, wins in systems:
                r = stats[group]
                score = r["scores"]
                check(n == r["queries"] and eligible == score["all"]["n"] == score["any"]["n"]
                      and r["too_many_sources"] == base["too_many_sources"], label)
                if name == "longmemeval":
                    check(score["all"]["total"] == len(wins) and score["empty"]["n"] == n - eligible,
                          "LongMemEval labels disagree")
                rows.append(dict(all=score["all"]["total"], any=score["any"]["total"],
                                 copy=score["em_all"]["total"] if panel == "copy" else None,
                                 empty=score.get("empty", {}).get("total"), reads=r["reads"]["total"],
                                 p50=r["p50_ms"], p95=r["p95_ms"], write=r["write_ms"] / r["cases"],
                                 bytes=r["returned_bytes"]["mean"]))
            tasks.append(dict(label=label, rows=rows, queries=n, eligible=eligible,
                              over=base["too_many_sources"], copy=panel == "copy"))
            if name == "longmemeval":
                changes = retention(questions, systems)
                check((changes["all"]["n"], eligible, n, changes["over"]["n"], base["too_many_sources"])
                      == (470, 470, 500, 14, 14), "unexpected LongMemEval coverage")
                levels = stages(out / panel, questions, rows[-1]["reads"])
    tasks.sort(key=lambda t: not t["label"].startswith("LongMemEval"))
    check(len(tasks) == 25 and changes and levels, "incomplete panels")
    return dict(tasks=tasks, changes=changes, levels=levels, names=[label for _, _, label in paths],
                survival=survival(out / "summary.json", changes["all"], levels))


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F618 · Four levels of associative memory</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:3rem 3vw 5rem}h1,h2{letter-spacing:-.04em;line-height:1.1}
h1{font-size:clamp(2rem,4.7vw,3.35rem);margin:.45em 0 .25em}
h2{font-size:clamp(1.4rem,3vw,1.9rem);margin:1.35em 0 .45em}p{max-width:84ch;margin:.55rem 0 1rem}
.tag{font-weight:700;letter-spacing:.13em;font-size:.76rem;color:#26766a}
.note,label{color:#476166;font-size:.91rem}.controls{display:flex;flex-wrap:wrap;gap:1em}
label{font-weight:650;display:grid;gap:.3em;max-width:100%;width:fit-content}
select{font:inherit;font-weight:500;background:white;min-width:0;max-width:100%;color:#163c40;
border:1px solid #98aaa4;padding:.55em;border-radius:.45em}select:focus-visible{outline:3px solid #d17137}
#cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem}
article{border-radius:.8rem;padding:1.15rem;background:#113d42;color:white;font-variant-numeric:tabular-nums}
article:last-child{background:#09594e}article b{font-size:1.1rem}article div{font-size:.94rem}
article strong{display:block;font-size:1.7rem;color:#a3f5db}
.scroll{overflow:auto;background:white;border-radius:.7rem;margin:.6rem 0}
table{width:100%;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap;font-size:.91rem}
th,td{padding:.65em .75em;text-align:right;border-bottom:1px solid #e1ebe6}
tbody th:first-child,thead tr:first-child th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dbe9e4}
tr.ref>*:nth-child(n){background:#ffefd3}
td.bar{font-weight:680;background:linear-gradient(90deg,#d0f2e7 var(--w),transparent var(--w))}
.pos{color:#006954}.neg{color:#a53515}
#cost{padding:1rem;background:white;border-radius:.7rem}#stack{display:flex;border-radius:.35rem;height:1.6rem;overflow:hidden}
#legend{display:grid;grid-template-columns:repeat(4,1fr);gap:.7rem;margin-top:1rem;font-size:.92rem}
#legend span{display:block}#legend b{border-left:6px solid var(--c);padding-left:.5em}
@media(max-width:735px){#cards{grid-template-columns:1fr}article{padding:.7rem 1rem}
article strong{font-size:1.22rem;float:right}article div{clear:both}
#legend{grid-template-columns:1fr 1fr}main{padding:1.5rem 4vw 3rem}table{font-size:.81rem}.controls label{width:100%}}
</style>
<main>
<div class="tag">F618 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</div>
<h1>What does the fourth level buy?</h1>
<p>The new search scores every group of eight windows. It opens up to 32 groups,
then 16 groups of four and eight pairs. It scores the remaining windows to return
up to four distinct records. Each summary is a normalized average of its children.</p>
<h2>LongMemEval S</h2>
<div id="cards"></div>
<p id="decision"></p>
<p class="note">Complete retrieval requires all supporting sessions in the first four results.
The 14 questions needing more than four count as misses. The 30 without evidence count only
toward costs and the separate empty result check. Timings use cached vectors.</p>
<h2>Where do the comparisons go?</h2>
<div id="cost"><div id="stack" aria-hidden="true"></div><div id="legend"></div></div>
<p id="saving"></p>
<p class="note">Each level counts every vector scored across 500 questions, including groups
that never open. The top scan still grows linearly with history. Fewer comparisons alone
cannot establish faster retrieval. Index building also takes time.</p>
<h2>Which successes survive?</h2>
<div class="controls">
<label>Compare against<select id="base"></select></label>
<label>Required sessions<select id="subset"><option value="all">All eligible</option>
<option value="multi">Two or more</option><option value="1">One</option>
<option value="2">Two</option><option value="3">Three</option><option value="4">Four</option>
<option value="over">More than four</option></select></label>
</div>
<p class="note" id="where" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Paired retrieval changes" tabindex="0">
<table><thead><tr><th>Search · tokens</th><th>Complete</th><th>Kept</th><th>Gained</th><th>Lost</th>
<th>Net</th><th>Retention</th></tr></thead><tbody id="paired"></tbody></table></div>
<p class="note">Kept and lost divide baseline successes. Gained counts newly complete retrievals.
Retention is the fraction of baseline successes kept. A dash means the baseline had no successes.
All trees use the same similarity order and short windows.</p>
<h2>Did the strongest passages survive?</h2>
<p>Start with all LongMemEval questions the three-level search got right. Each cell counts
questions. <b>Sessions</b> means at least one passage from every required session remains.
<b>Best</b> requires a top-scoring passage from the earlier search for each of those sessions.
Ties count.</p>
<div class="scroll" role="region" aria-label="Session and passage coverage after each selection" tabindex="0">
<table><thead><tr><th rowspan="2">Groups opened</th><th colspan="2" id="kept"></th><th colspan="2" id="lost"></th></tr>
<tr><th>Sessions</th><th>Best</th><th>Sessions</th><th>Best</th></tr></thead>
<tbody id="coverage"></tbody></table></div>
<p id="diagnosis"></p>
<h2>Evidence and measured cost by task</h2>
<label>Benchmark<select id="task"></select></label>
<p id="info" class="note" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Benchmark results" tabindex="0"><table id="metrics"></table></div>
<p>All requires every annotated source. Any requires at least one. Empty counts unsupported
requests that returned zero records. Only the MQAR copy reader checks an answer. Copy requires
the exact value together with its evidence.</p>
<p class="note">The 120-token flat scan and two-level search use archived F615 measurements.
The other three searches ran together. Comparisons count all vectors scored. Query p50 and p95
include the reader on the copy panel. Write time averages over histories and includes index
construction. Bytes count average original text returned. Offline E5 encoding is excluded.
The fixed NoLiMa panel isolates the target. Host wording varies with archive size.</p>
<noscript>Enable JavaScript to explore these offline results.</noscript>
</main>
<script>
const data=PAYLOAD
const id=s=>document.getElementById(s), fmt=x=>x.toLocaleString('en-US')
const pct=(x,n)=>n?(100*x/n).toFixed(1)+'%':'—', signed=x=>x>0?'+'+x:x
const bar=(x,n,label)=>'<td class="bar" style="--w:'+(n?100*x/n:0)+'%">'+label+'</td>'
const rows=(a,f)=>a.map(f).join(''), th=i=>'<th scope="row">'+data.names[i]+'</th>'
const lm=data.tasks[0], four=lm.rows[4]
id('cards').innerHTML=rows([0,3,4],i=>{
 const r=lm.rows[i]
 return '<article><b>'+data.names[i]+'</b><strong>'+r.all+' / '+lm.eligible+'</strong><div>'+
 fmt(r.reads)+' comparisons</div><div>'+r.p50.toFixed(3)+' ms median query</div></article>'
})
id('decision').textContent='The fourth level '+(four.all>=390&&four.reads<133692?'met':'missed')+
 ' the planned target of at least 390 complete retrievals and fewer than 133,692 comparisons.'
const labels=['Groups of 8','Groups of 4','Pairs','Windows'], colors=['#195365','#188776','#dd9839','#90598b']
id('stack').innerHTML=rows(data.levels,(n,i)=>'<span style="background:'+colors[i]+';flex:'+n+'"></span>')
id('legend').innerHTML=rows(data.levels,(n,i)=>'<div><b style="--c:'+colors[i]+'">'+labels[i]+
 '</b><span>'+fmt(n)+' · '+pct(n,four.reads)+'</span></div>')
id('saving').textContent=[0,3].map(i=>{
 const r=lm.rows[i], diff=r.reads-four.reads
 return 'Against '+data.names[i]+', four levels used '+fmt(Math.abs(diff))+(diff>=0?' fewer':' more')+
 ' comparisons ('+pct(Math.abs(diff),r.reads)+').'
}).join(' ')
data.names.forEach((name,i)=>id('base').add(new Option(name,i)))
id('base').value=3
function update(){
 const b=+id('base').value,c=data.changes[id('subset').value],ref=c.wins[b]
 id('where').textContent=c.n+' eligible questions · '+ref+' baseline successes'
 id('paired').innerHTML=rows(data.names,(_,i)=>{
  const kept=c.both[i][b],hit=c.wins[i]
  return '<tr class="'+(i===b?'ref':'')+'">'+th(i)+'<td>'+hit+'/'+c.n+'</td><td>'+kept+
   '</td><td class="pos">'+(hit-kept)+'</td><td class="neg">'+(ref-kept)+
   '</td><td>'+signed(hit-ref)+'</td>'+bar(kept,ref,pct(kept,ref))+'</tr>'
 })
}
id('base').onchange=id('subset').onchange=update
update()
const {retained,lost,lost_missing_only}=data.survival
id('kept').textContent=retained.n+' kept by four levels'
id('lost').textContent=lost.n+' lost by four levels'
id('coverage').innerHTML=rows(['octets','quads','visited'],(stage,i)=>
 '<tr><th scope="row">'+['32 groups of 8','16 groups of 4','8 pairs'][i]+'</th>'+
 rows([retained,lost],r=>'<td>'+r[stage]+'</td>'+bar(r['best_'+stage],r.n,r['best_'+stage]))+'</tr>')
id('diagnosis').textContent='All '+lost.n+' losses still had every required session after the first selection. '+
 'In '+(lost.n-lost_missing_only.best_octets)+' of those '+lost.n+', that step had already discarded the strongest '+
 'passage for a session missing from the final four results. A weaker passage can keep a session in the search '+
 'but rank too low. Losing the best passage did not guarantee failure. '+
 (retained.n-retained.best_octets)+' successful questions also lost one at this step.'
data.tasks.forEach((t,i)=>id('task').add(new Option(t.label,i)))
function show(){
 const t=data.tasks[+id('task').value], missing=t.queries-t.eligible
 id('info').textContent=fmt(t.eligible)+' eligible for retrieval · '+t.over+' over budget · '+
 fmt(missing)+' without evidence · '+fmt(t.queries)+' total queries charged'
 id('metrics').innerHTML='<thead><tr><th>Search · tokens</th><th>All</th><th>Any</th>'+
 (t.copy?'<th>Copy</th>':'')+(missing?'<th>Empty</th>':'')+
 '<th>Comparisons</th><th>p50 ms</th><th>p95 ms</th><th>Write ms</th><th>Bytes</th></tr></thead><tbody>'+
 rows(t.rows,(r,i)=>{
 const val=x=>fmt(x)+' · '+pct(x,t.eligible)
 return '<tr>'+th(i)+bar(r.all,t.eligible,val(r.all))+'<td>'+val(r.any)+'</td>'+
 (t.copy?'<td>'+val(r.copy)+'</td>':'')+(missing?'<td>'+r.empty+'/'+missing+'</td>':'')+
 '<td>'+fmt(r.reads)+'</td><td>'+r.p50.toFixed(3)+'</td><td>'+r.p95.toFixed(3)+
 '</td><td>'+r.write.toFixed(2)+'</td><td>'+fmt(Math.round(r.bytes))+'</td></tr>'
 })+'</tbody>'
}
id('task').onchange=show
show()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python page.py OUT SHORTREF")
    out, ref = map(Path, sys.argv[1:])
    payload = json.dumps(assemble(out, ref), separators=(",", ":"), allow_nan=False)
    (out / "index.html").write_text(PAGE.replace("PAYLOAD", payload), encoding="utf8")
