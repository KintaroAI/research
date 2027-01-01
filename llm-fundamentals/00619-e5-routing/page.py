"""F619. One offline page containing open benchmark aggregates only."""
import json
from pathlib import Path
import runpy
import sys


titles = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))["TITLES"]
ARMS = ("A", "B", "C", "D0", "D")


def assemble(out):
    summary = json.loads((out/"summary.json").read_text())
    tasks = []
    for panel in ("public", "fixed", "copy", "local"):
        for task in summary["panels"][panel]:
            if set(task["arms"]) != set(ARMS):
                raise ValueError("incomplete benchmark")
            size = task["scale"]
            title = titles[task["dataset"]]
            if size != "mixed":
                title += f" · {size:,} records"
            if panel == "copy":
                title += " · copy reader"
            if task["dataset"] != "longmemeval":
                # Keep only the benchmark table fields for secondary panels.
                task["arms"] = {arm:{key:value for key,value in row.items()
                                     if not isinstance(value,dict)}
                                for arm,row in task["arms"].items()}
            tasks.append(dict(task, label=title))
    tasks.sort(key=lambda task: task["dataset"] != "longmemeval")
    if len(tasks) != 25 or len({task["label"] for task in tasks}) != 25:
        raise ValueError("missing or duplicate tasks")
    lm = tasks[0]
    if lm != dict(summary["primary"], label=lm["label"]):
        raise ValueError("incomplete panels or mismatched LongMemEval task")
    if (lm["n"],lm["queries"],lm["missing"],lm["over_budget"]) != (470,500,30,14):
        raise ValueError("LongMemEval input changed")
    for arm, ref in (("B","A"), ("C","A"), ("D","D0")):
        row, control = lm["arms"][arm], lm["arms"][ref]
        change = row["vs"][ref]
        goal = summary["targets"][arm]
        passed = row["all"] >= 390 and row["reads"] < 133692 and row["all"] > control["all"]
        if (goal["met_open_target"] != passed or goal["control"] != ref or
                goal["score"] != row["all"] or change["net"] != row["all"]-control["all"]):
            raise ValueError("gate and comparison disagree")
    edges = json.loads((out/"boundaries.json").read_text())
    detail = edges["singleton"].pop("rows")
    if len(detail) != edges["one"]["A"]["histories"] or any(
            edges["all"][a]["complete"] != lm["arms"][a]["all"] for a in ARMS):
        raise ValueError("boundary audit does not match panel")
    return dict(tasks=tasks, targets=summary["targets"], damage=summary["damage"], edges=edges)


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F619 · Can learned summaries preserve a path?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.5 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:3rem 3vw 5rem}
h1,h2{letter-spacing:-.04em;line-height:1.1}
h1{font-size:clamp(2rem,4.4vw,3.3rem);margin:.45em 0 .25em}
h2{font-size:clamp(1.4rem,3vw,1.9rem);margin:1.35em 0 .45em}
p{max-width:87ch;margin:.55rem 0 1rem}a{color:#006954}
.tag{font-weight:700;letter-spacing:.13em;font-size:.76rem;color:#26766a}
.note,label,summary{color:#476166;font-size:.91rem}
.controls{display:flex;flex-wrap:wrap;gap:1em}
label{font-weight:650;display:grid;gap:.3em;max-width:100%;width:fit-content}
select{font:inherit;font-weight:500;background:white;min-width:0;max-width:100%;color:#163c40;
border:1px solid #98aaa4;padding:.55em;border-radius:.45em}
:focus-visible{outline:3px solid #d17137}
#cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:1rem 0}
article{border-radius:.8rem;padding:1.15rem;background:#113d42;color:white;font-variant-numeric:tabular-nums}
article b{font-size:1.08rem}article div{font-size:.94rem}
article strong{display:block;font-size:1.7rem;color:#a3f5db}
.scroll{overflow:auto;background:white;border-radius:.7rem;margin:.6rem 0}
table{width:100%;font-variant-numeric:tabular-nums;border-spacing:0;white-space:nowrap;font-size:.91rem}
th,td{padding:.65em .75em;text-align:right;border-bottom:1px solid #e1ebe6}
th:first-child{text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#dbe9e4}
tr.ref>*{background:#ffefd3}
td.bar{font-weight:680;background:linear-gradient(90deg,#d0f2e7 var(--w),transparent var(--w))}
.pos{color:#006954}.neg{color:#a53515}
summary{cursor:pointer;text-decoration:underline;width:fit-content;padding:.5rem 0}
@media(max-width:750px){#cards{grid-template-columns:1fr}article{padding:.7rem 1rem}
article strong{font-size:1.2rem}main{padding:1.5rem 4vw 3rem}table{font-size:.81rem}.controls label{width:100%}}
</style>
<main>
<div class="tag">F619 &nbsp; / &nbsp; ASSOCIATIVE MEMORY</div>
<h1>Can a learned summary keep the right branch open?</h1>
<p>Three models learned to combine passages on SQuAD. They trained through two merges
and used the same operation again for a third. Each search returns up to four original
records. <a href="training.html">Inspect training and held-out results</a>.</p>
<h2>LongMemEval S</h2>
<p>Each card counts questions where retrieval found <b>every required session</b>.
The change is relative to the fixed method with the same grouping.</p>
<div id="cards"></div>
<p id="decision"></p>
<div class="scroll" role="region" aria-label="Complete retrieval by number of sessions" tabindex="0">
<table><thead><tr><th>Summary</th><th>All /470</th><th>One /170</th><th>Multiple /300</th>
<th>Comparisons</th><th>Median ms</th><th>Build ms</th></tr></thead><tbody id="headline"></tbody></table></div>
<p class="note">All 500 requests count toward work. The 470 with evidence include 14 needing more than
four sessions. A transfer claim also requires a gain on held-out SQuAD. No generative reader took
this test.</p>
<details><summary>How the five searches spend their comparison budget</summary>
<p>A, B and C score one vector per group. They open 32 groups of eight windows, then 16
groups of four and eight pairs. D0 and D score two vectors per group and keep the higher
score. They open 16 groups of sixteen windows, then eight groups of eight and four groups
of four. D0 uses a normalized mean for each half. D adds a learned correction using the
whole group. Comparing D with D0 isolates learning. Comparing D with A also
changes the grouping.</p>
<div class="scroll" role="region" aria-label="Comparisons at each stage" tabindex="0">
<table><thead><tr><th>Summary</th><th>First</th><th>Second</th><th>Third</th><th>Windows</th><th>Total</th></tr></thead>
<tbody id="work"></tbody></table></div>
<p class="note">The top scan grows linearly with the history. Each method scores up to
64, 32 and 16 vectors after this scan. Empty slots cost no comparison.
All five use the same short E5 windows and similarity order.</p>
<div class="scroll" role="region" aria-label="Which of two scores won" tabindex="0">
<table><thead><tr><th>Method and stage</th><th>Left wins</th><th>Right wins</th><th>Ties</th>
<th>One slot only</th></tr></thead><tbody id="slots"></tbody></table></div>
<p class="note">For every scored node with two vectors, the larger similarity sets its score.
Each row includes nodes that the search then discards. The last column counts partial nodes
where only one vector exists.</p>
</details>

<h2>Which questions changed?</h2>
<div class="controls">
<label>Compare with<select id="base"><option value="A">A · Mean</option>
<option value="D0">D0 · Two means</option></select></label>
<label>Required sessions<select id="subset"><option value="all">All eligible</option>
<option value="multi">Two or more</option><option value="1">One</option>
<option value="2">Two</option><option value="3">Three</option><option value="4">Four</option>
<option value="over">More than four</option></select></label>
</div>
<p id="where" class="note" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Gains and losses with paired controls" tabindex="0">
<table><thead><tr><th>Summary</th><th>Complete</th><th>Kept</th><th>Gained</th><th>Lost</th>
<th>Net</th><th>Retention</th><th>Net 95% interval</th></tr></thead>
<tbody id="paired"></tbody></table></div>
<p class="note">Kept and lost divide the reference successes. Gained counts new successes.
Intervals describe variation under 20,000 paired resamples of the 470 eligible questions.
They cover the full panel only. No correction for comparing several methods.</p>

<h2>Where does a search lose evidence?</h2>
<label>LongMemEval method<select id="inspect"></select></label>
<p id="losses" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Session and best passage coverage" tabindex="0">
<table><thead><tr><th>After selection</th><th>Every session</th><th>Every strongest passage</th>
<th>Kept with best A</th><th>Lost with best A</th></tr></thead><tbody id="coverage"></tbody></table></div>
<p class="note">The first two measures cover all supported questions. For each required session,
they check whether any passage remains, then whether a highest-scoring passage from the
entire session remains. The last two measures start from A’s successes and track A’s
best visited passage per required session. Ties count. Labels identify whole sessions.</p>

<h2>What if one passage has no partner?</h2>
<p id="single"></p>
<p>Each column shows the median best query similarity among merged vectors at that depth,
scanning the entire level. The last column counts how often the unmerged passage beat every
top vector. A higher number here can mean an unrelated passage gets priority.</p>
<div class="scroll" role="region" aria-label="Scores of merged and unmerged passages" tabindex="0">
<table><thead><tr><th>Summary</th><th>Merge 1</th><th>Merge 2</th><th>Merge 3</th>
<th>Unmerged wins</th></tr></thead><tbody id="peaks"></tbody></table></div>
<p class="note">This check followed the main evaluation. The models trained on complete groups.
The search ranks passages within each level. An unchanged passage competes against vectors
that have already gone through the model. D and D0 each use the stronger of two scores.</p>
<label>Windows left after grouping by eight<select id="tail">
<option value="one">One</option><option value="one_to_four">One to four</option>
<option value="other">Zero or five to seven</option><option value="all">All histories</option>
</select></label>
<div class="scroll" role="region" aria-label="Coverage by length" tabindex="0">
<table><thead><tr><th>Summary</th><th>Fewer than 16 windows scored</th><th>Complete retrieval</th>
<th>Gained</th><th>Lost</th></tr></thead><tbody id="edges"></tbody></table></div>
<p class="note">Work covers every request. Retrieval counts only questions with evidence.
Gains and losses compare D to D0 and the others to A. Groups of eight follow similarity order.
The unmerged passage can come from any time in the history.</p>

<h2>All open tasks</h2>
<label>Benchmark<select id="task"></select></label>
<p id="info" class="note" aria-live="polite"></p>
<div class="scroll" role="region" aria-label="Quality and work by task" tabindex="0"><table id="metrics"></table></div>
<p class="note">Any requires one supporting record and All requires every supporting record.
Empty counts unsupported requests returning no records. The MQAR copy panel also checks
the answer. Copy requires the exact answer with complete evidence.
Query times include the reader on that panel. Build time averages over histories.
Bytes count mean returned original text. E5 vectors were cached. Timings reflect a single run.</p>
<details><summary>Did the isolated NoLiMa cue matter?</summary>
<p>Rotate questions among the 58 examples within each size. Each history and target stay fixed.
A strong retrieval result should depend on the original question.</p>
<div class="scroll" role="region" aria-label="NoLiMa control" tabindex="0">
<table><thead><tr><th>Summary</th><th>16 records</th><th>Rotated</th><th>256 records</th>
<th>Rotated</th></tr></thead><tbody id="damage"></tbody></table></div>
</details>
<noscript>Enable JavaScript to explore these offline results.</noscript>
</main>
<script>
const data=PAYLOAD
const names={A:'A · Mean',B:'B · Weighted',C:'C · Transformer',D0:'D0 · Two means',D:'D · Two learned'}
const arms=Object.keys(names), lm=data.tasks[0].arms, goals=data.targets
const id=s=>document.getElementById(s), fmt=x=>x.toLocaleString('en-US')
const pct=(x,n)=>n?(100*x/n).toFixed(1)+'%':'—', signed=x=>x>0?'+'+x:x
const bar=(x,n,label)=>'<td class="bar" style="--w:'+(n?100*x/n:0)+'%">'+label+'</td>'
const rows=(a,f)=>a.map(f).join(''), th=m=>'<th scope="row">'+names[m]+'</th>'
const fraction=(x,n)=>n?x+'/'+n:'—'
id('cards').innerHTML=rows(Object.entries(goals),([m,t])=>
 '<article><b>'+names[m]+'</b><strong>'+t.score+' / 470</strong><div>'+
 signed(t.net)+' vs '+names[t.control]+'</div></article>')
const passed=Object.keys(goals).filter(m=>goals[m].met_open_target)
id('decision').textContent=(passed.length?'Passed on this panel · '+passed.join(', '):'No learned method passed on this panel')+
 '. We required at least 390 complete retrievals, more than the matched control and fewer than 133,692 comparisons.'
id('headline').innerHTML=rows(arms,m=>{
 const r=lm[m], b=r.by_support
 return '<tr>'+th(m)+bar(r.all,470,r.all)+'<td>'+b.single.A.candidate+'</td><td>'+b.multi.A.candidate+
 '</td><td>'+fmt(r.reads)+'</td><td>'+r.p50_ms.toFixed(3)+'</td><td>'+r.mean_build_ms.toFixed(2)+'</td></tr>'
})
id('work').innerHTML=rows(arms,m=>'<tr>'+th(m)+rows(['top_reads','middle_reads','bottom_reads','leaf_reads','reads'],
 k=>'<td>'+fmt(lm[m][k])+'</td>')+'</tr>')
id('slots').innerHTML=rows(['D0','D'],m=>rows(['top','middle','bottom'],stage=>'<tr><th scope="row">'+m+
 ' · '+stage+'</th>'+rows(['left','right','tie','single'],key=>'<td>'+
 fmt(lm[m].slots[stage][key])+'</td>')+'</tr>'))
function update(){
 const b=id('base').value, sub=id('subset').value
 const values=m=>sub==='all'?lm[m].vs[b]:lm[m].by_support[sub][b], ref=values(b)
 id('where').textContent=ref.n+' eligible questions · '+ref.baseline+' reference successes'
 id('paired').innerHTML=rows(arms,m=>{
  const r=values(m)
  const ci=sub==='all'&&b!==m?r.net_ci95.map(signed).join(' to '):'—'
  return '<tr class="'+(m===b?'ref':'')+'">'+th(m)+'<td>'+r.candidate+'/'+r.n+'</td><td>'+r.retained+
   '</td><td class="pos">'+r.gained+'</td><td class="neg">'+r.lost+
   '</td><td>'+signed(r.net)+'</td>'+bar(r.retained,r.baseline,pct(r.retained,r.baseline))+'<td>'+ci+'</td></tr>'
 })
}
id('base').onchange=id('subset').onchange=update
update()
arms.forEach(m=>id('inspect').add(new Option(names[m],m)))
id('inspect').value='C'
function inspect(){
 const m=id('inspect').value, r=lm[m], v=r.vs.A, s=r.survival
 const stages=m.startsWith('D')?['16 groups of 16','8 groups of 8','4 groups of 4']:['32 groups of 8','16 groups of 4','8 pairs']
 id('losses').textContent='Compared with A, '+m+' changed '+v.changed_ranking+' of 500 ranked lists and '+v.changed_set+
 ' sets of returned sessions. '+(v.lost?'Of the '+v.lost+' questions that lost complete retrieval, '+
 v.lost_top+' first lost a required session at the top, '+v.lost_middle+' in the middle, '+
 v.lost_bottom+' at the last cut and '+v.lost_at_rank+' in final ranking.':'Every success from A survived.')
 id('coverage').innerHTML=rows(['top','middle','visited'],(key,i)=>{
  const f=(z,k)=>bar(z[k],z.n,fraction(z[k],z.n))
  return '<tr><th scope="row">'+stages[i]+'</th>'+f(s.eligible,key)+f(s.eligible,'full_'+key)+
   f(s.retained,'best_'+key)+f(s.lost,'best_'+key)+'</tr>'
 })
}
id('inspect').onchange=inspect
inspect()
const stats=data.edges.singleton, total=data.edges.one.A.histories
id('single').textContent='In '+total+' histories, one passage passed through all three merges unchanged. '+
 'Its median similarity was '+stats.median_singleton_score.toFixed(3)+
 '. Across the original passages its median rank was '+stats.median_flat_rank+
 ' out of a median of '+fmt(stats.median_size)+'. It reached the top 16 in '+stats.flat_first_16+' of the '+total+' cases.'
id('peaks').innerHTML=rows(arms,m=>'<tr>'+th(m)+rows(stats.median_best_score[m],v=>
 '<td>'+v.toFixed(3)+'</td>')+'<td>'+fraction(stats.ahead_of_every_merged_key[m],total)+'</td></tr>')
function tail(){
 const group=data.edges[id('tail').value]
 id('edges').innerHTML=rows(arms,m=>{
  const r=group[m]
  return '<tr>'+th(m)+'<td>'+fraction(r.short_leaves,r.histories)+'</td>'+
    bar(r.complete,r.supported,fraction(r.complete,r.supported))+'<td>'+r.gained+'</td><td>'+r.lost+'</td></tr>'
 })
}
id('tail').onchange=tail
tail()
data.tasks.forEach((t,i)=>id('task').add(new Option(t.label,i)))
function show(){
 const t=data.tasks[+id('task').value], copy='em_all' in t.arms.A
 id('info').textContent=fmt(t.n)+' eligible · '+t.over_budget+' over budget · '+
 fmt(t.missing)+' without evidence · '+fmt(t.queries)+' total queries charged'
 id('metrics').innerHTML='<thead><tr><th>Summary</th><th>All</th><th>Any</th>'+
 (copy?'<th>Answers</th><th>Exact</th><th>Copy</th>':'')+(t.missing?'<th>Empty</th>':'')+
 '<th>Comparisons</th><th>p50 ms</th><th>p95 ms</th><th>Build ms</th><th>Bytes</th></tr></thead><tbody>'+
 rows(arms,m=>{
  const r=t.arms[m]
  return '<tr>'+th(m)+bar(r.all,t.n,fraction(r.all,t.n))+'<td>'+fraction(r.any,t.n)+'</td>'+
   (copy?'<td>'+r.answers+'</td><td>'+r.em+'</td><td>'+r.em_all+'</td>':'')+
   (t.missing?'<td>'+fraction(r.empty_on_missing,t.missing)+'</td>':'')+
   '<td>'+fmt(r.reads)+'</td><td>'+r.p50_ms.toFixed(3)+'</td><td>'+r.p95_ms.toFixed(3)+
   '</td><td>'+r.mean_build_ms.toFixed(2)+'</td><td>'+fmt(Math.round(r.mean_returned_bytes))+'</td></tr>'
 })+'</tbody>'
}
id('task').onchange=show
show()
id('damage').innerHTML=rows(arms,m=>'<tr>'+th(m)+rows([16,256],size=>{
 const r=data.damage[m][size]
 return '<td>'+fraction(r.intact,r.n)+'</td><td>'+fraction(r.damaged,r.n)+'</td>'
})+'</tr>')
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    payload = json.dumps(assemble(out), separators=(",", ":"), allow_nan=False)
    (out/"index.html").write_text(PAGE.replace("PAYLOAD",payload), encoding="utf8")
