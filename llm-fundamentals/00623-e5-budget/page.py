"""Build F623's offline comparison. Export IDs and session positions only."""
import json
from pathlib import Path
import runpy
import sys

ARMS = ("A", "Early", "Late")
STAGES = ("top", "middle", "visited")
READS = ("top_reads", "middle_reads", "bottom_reads", "leaf_reads")
TITLES = runpy.run_path(str(Path(__file__).resolve().parents[1]/"00615-e5-short/page.py"))["TITLES"]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def addresses(values, limit):
    check(len(set(values)) == len(values) <= limit and
          all(type(k) is int and k > 0 for k in values), "invalid session numbers")
    return values


def request(item):
    support = addresses(item["common"]["support"], item["common"]["at"])
    row = dict(case=item["case"], support=support)
    for name in ARMS:
        result = item["arms"][name]
        trace = result["trace"]
        three = addresses(trace["three_ranking"], 4)
        check(row.setdefault("three", three) == three, "changed three-level ranking")
        rank = addresses(result["ranking"], 4)
        counts = [trace[k] for k in READS]
        check(sum(counts) == result["reads"] and counts[-1] == result["candidates"],
              (name, "reads"))
        check(set(trace["visited"]) <= set(trace["middle"]) <= set(trace["top"]) and
              set(rank) <= set(trace["visited"]), (name, "session survival"))
        # Per supporting session, 0 means absent, 1 present, 2 present with a
        # best window from the three-level search. No private text enters HTML.
        paths = []
        for key in STAGES:
            present, best = set(trace[key]), set(trace["best_three_"+key])
            check(best <= present, (name, "unreachable best passage"))
            paths.append([2 if i in best else int(i in present) for i in support])
        check(all(x >= y >= z for x,y,z in zip(*paths)), (name, "passage reappeared"))
        win = bool(support) and set(support) <= set(rank)
        if support:
            check(win == result["scores"]["all"], (name, "complete evidence"))
        else:
            check("all" not in result["scores"], "unsupported request scored")
        row[name] = dict(rank=rank, win=win, counts=counts, paths=paths)
    a, late = row["A"], row["Late"]
    check(a["paths"][:2] == late["paths"][:2] and a["counts"][:3] == late["counts"][:3],
          "late opening changed earlier selections")
    row["early"] = (bool(support) and not a["win"] and set(support) <= set(three)
                    and any(flag != 2 for flag in a["paths"][0]))
    row["late"] = bool(support) and all(a["paths"][1]) and not all(a["paths"][2])
    return row


def payload(out):
    results = json.loads((out/"open.json").read_text())
    primary = results["primary"]["arms"]
    with (out/"open/public.jsonl").open() as f:
        records = [request(r) for r in map(json.loads, f) if r["dataset"] == "longmemeval"]
    eligible = [r for r in records if r["support"]]
    check(results["k"] == 4 and len(records) == len({r["case"] for r in records}) == 500
          and len(eligible) == 470 and sum(len(r["support"]) == 1 for r in eligible) == 170
          and sum(len(r["support"]) > 4 for r in eligible) == 14, "LongMemEval coverage")
    check(sum(r["early"] for r in eligible) == 6 and sum(r["late"] for r in eligible) == 46
          and sum(set(r["support"]) <= set(r["three"]) for r in eligible) == 391,
          "previous loss groups")
    memory = {}
    for name in ARMS:
        s = primary[name]
        keys = ("all any single multi reads p50_ms p95_ms mean_returned_bytes "
                "mean_total_build_ms empty_on_missing").split()
        memory[name] = {k:s[k] for k in keys}
        memory[name]["counts"] = [s[k] for k in READS]
        check(sum(r[name]["win"] for r in eligible) == s["all"] == s["single"]+s["multi"]
              and sum(r[name]["win"] for r in eligible if len(r["support"]) == 1) == s["single"]
              and sum(bool(set(r["support"]) & set(r[name]["rank"])) for r in eligible) == s["any"],
              (name, "retrieval totals"))
        check(sum(memory[name]["counts"]) == s["reads"] and
              all(sum(r[name]["counts"][i] for r in records) == s[k] for i,k in enumerate(READS)),
              (name, "comparison totals"))
        for i,key in enumerate(STAGES):
            check(sum(all(r[name]["paths"][i]) for r in eligible) == s["survival"][key],
                  (name, key))
    check((primary["A"]["all"], primary["A"]["reads"]) == (388, 119168), "F622 control")

    pairs = []
    for candidate, ref in (("Early","A"), ("Late","A"), ("Late","Early")):
        gained = sum(r[candidate]["win"] and not r[ref]["win"] for r in eligible)
        lost = sum(r[ref]["win"] and not r[candidate]["win"] for r in eligible)
        trial = primary[candidate]["vs"][ref]
        check((gained, lost) == (trial["gained"], trial["lost"]), (candidate, ref, "changes"))
        pairs.append([candidate+" vs "+ref, gained, lost, *trial["net_ci95"]])

    panels = []
    for group, tests in results["panels"].items():
        for test in tests:
            label = TITLES[test["dataset"]]
            if test["scale"] != "mixed":
                label += f' · {test["scale"]:,} records'
            keys = ["all", "any", "first", "reads"]
            if group == "copy":
                label += " · copy reader"
                keys += ["em", "em_all"]
            values = {a:{k:test["arms"][a][k] for k in keys} for a in ARMS}
            if group == "fixed":
                for a in ARMS:
                    damage = results["damage"][a][str(test["scale"])]
                    check(damage["intact"] == values[a]["all"], "rotated cue control")
                    values[a]["rotated"] = damage["damaged"]
            panels.append(dict(label=label, n=test["n"], arms=values))
    check(len(panels) == len({p["label"] for p in panels}) == 25, "open panel coverage")
    panels.sort(key=lambda p:not p["label"].startswith("LongMemEval"))
    return dict(records=records, memory=memory, pairs=pairs, panels=panels)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F623 · Where should 16 extra comparisons go?</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f5ef;color:#162f41;font:16px/1.52 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1100px,92%);margin:auto;padding:2.2rem 0 3rem}
h1,h2,h3{line-height:1.15;letter-spacing:-.035em}
h1{font-size:clamp(2rem,4vw,3.1rem);margin:.32em 0}
h2{font-size:clamp(1.45rem,3vw,1.9rem);margin:1.5em 0 .5em}
h3{font-size:1.08rem;margin:0 0 .4rem;letter-spacing:-.01em}
p{max-width:92ch;margin:.6em 0 1em}
.tag{font-weight:750;color:#01665f;letter-spacing:.14em;text-transform:uppercase;font-size:.78rem}
.note,footer,small{font-size:.9rem;color:#495f6b}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem;margin:1.1rem 0}
.A{--ink:#354f6e}.Early{--ink:#9c421d}.Late{--ink:#006c5c}
article{border-radius:.75rem;background:white;border:1px solid #dce1df;border-top:5px solid var(--ink);padding:1rem}
article h3,article strong{color:var(--ink)}
#overview strong{font-size:2.15rem;line-height:1.1;letter-spacing:-.035em}
#overview small{display:block;margin-top:.4rem}
.panel{background:white;border:1px solid #dde3df;border-radius:.7rem;overflow:auto;margin:.8rem 0}
table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:.93rem}
th,td{padding:.62em .9em;border-bottom:1px solid #e3e7e5}
tr:last-child>*{border-bottom:0}
th:first-child{text-align:left;position:sticky;left:0;background:white;color:var(--ink)}
thead th,thead th:first-child{background:#e3ebe9}
a,summary{color:#00685e}
label,summary{font-size:.92rem;font-weight:670}
summary{cursor:pointer;padding:.6rem 0}
details{margin-top:.7rem;border-top:1px solid #d4deda}
.controls{display:flex;gap:.7rem;align-items:end;flex-wrap:wrap}
label{display:grid;gap:.3rem;width:fit-content;max-width:100%;min-width:0}
button,select{padding:.58rem .7rem;font:inherit;color:inherit;border:1px solid #a6b8bb;
 border-radius:.45rem;background:white;cursor:pointer;max-width:100%;min-width:0}
button:disabled{cursor:default;opacity:.5}
button:hover:enabled{border-color:#005f50}
:focus-visible{outline:3px solid #bf571d;outline-offset:3px}
nav{display:flex;gap:.45rem;font-size:.91rem;font-weight:620}
#groups{display:grid;grid-template-columns:1fr 1fr;gap:.85rem;margin:1rem 0}
#groups button{text-align:left;font-size:.94rem;padding:1rem;border:2px solid #d4dedc}
#groups button[aria-pressed=true]{background:#e0f1eb;border-color:#00665b}
#groups b{display:block;font-size:1.04rem;margin-bottom:.35rem}
#example{background:#e9eeed;padding:1rem;border-radius:.8rem;overflow-wrap:anywhere}
#trace{margin-bottom:.2rem}
.step{display:flex;justify-content:space-between;align-items:center;gap:.45rem;padding:.38rem 0;
 border-bottom:1px solid #e8edeb;font-size:.89rem}
.chips{display:inline-flex;flex-wrap:wrap;gap:.24rem;vertical-align:middle}
.chips span,.chips mark{padding:.08rem .43rem;border-radius:.28rem;font-size:.87rem;font-weight:660;background:#eef1f3}
.chips .missing{background:#f9dfd6;color:#883316;text-decoration:line-through}
.chips .other{background:#fff0cf;color:#684706}
.chips mark{background:#c6ebdb;color:#084d3f;box-shadow:inset 0 0 0 1px #448769}
.rank{margin:.72rem 0 .42rem;font-size:.89rem}
footer{margin-top:2rem;padding-top:1rem;border-top:1px solid #d4deda}
@media(max-width:870px){
 #trace{grid-template-columns:1fr}
 .grid{gap:.55rem}
 article{padding:.8rem}
}
@media(max-width:710px){
 main{padding-top:1.4rem}
 .grid,#groups{grid-template-columns:1fr}
 #groups button,#example{padding:.75rem}
 th,td{font-size:.88rem;padding:.55em}
 label{flex:1 1 14rem}
 #overview strong{font-size:1.7rem}
}
</style>
<main>
<div class="tag">F623 &nbsp; / &nbsp; Associative memory</div>
<h1>Where should 16 extra comparisons go?</h1>
<p>Opening more groups <b>early</b> lets more passages compete for a place in the search.
Opening more pairs <b>late</b> lets the search score more original passages before returning up to four sessions.
Both choices raise the maximum work by the same amount.</p>
<div id="overview" class="grid"></div>
<p id="goal"></p>
<div id="pairs" class="panel"></div>
<p class="note">A gain means the first method returned every required session and the second missed at least one.
The intervals use 20,000 paired resamples of the 470 supported LongMemEval S questions.
An interval that includes zero leaves the direction uncertain. These open questions have been used before.</p>

<h2>Which passages made it through?</h2>
<p>We compare the same tree of averaged E5 vectors. The search keeps groups of eight passages,
then groups of four, then pairs. The best passage it visits in each session determines the final ranking.</p>
<label>Count questions that kept<select id="metric">
<option value="1">Every required session</option>
<option value="2">A best passage from F617 per required session</option>
</select></label>
<div id="stages" class="panel"></div>
<p class="note">F617 scored all groups of four before narrowing the search. We track its best visited passage
for each required session, including ties. A different passage can still bring the session into the final four.</p>
<p>Of the eight F617 successes that A missed, six lost a best passage at the first cut.
On 46 questions, A still had every required session after choosing groups of four
but lost a session when selecting pairs. Choose either group to inspect its results.</p>
<div id="groups"></div>
<div class="controls">
<label>Inspect a group<select id="kind"></select></label>
<label>Question ID<select id="question"></select></label>
<nav aria-label="Browse questions"><button id="back">← Previous</button><button id="next">Next →</button></nav>
</div>
<p class="note" id="subset" aria-live="polite"></p>
<section id="example" aria-live="polite">
<h3 id="caption"></h3>
<div id="reference"></div>
<div class="grid" id="trace"></div>
</section>
<p class="note">Numbers identify sessions in one history. At each cut,
<span class="chips"><mark>7</mark></span> retains a best passage from F617,
<span class="chips"><span class="other">7</span></span> retains the session without such a passage, and
<span class="chips"><span class="missing">7</span></span> has no passage left.
The final list runs from highest to lowest score and highlights required sessions.</p>

<h2>Evidence and cost</h2>
<div id="primary" class="panel"></div>
<p class="note">All requires every supporting session. Any requires at least one.
Fourteen questions need more than four sessions and stay in the denominator.
We count work on all 500 requests, including 30 without supporting evidence.</p>
<div id="work" class="panel"></div>
<p class="note">Opening eight more groups of eight adds up to 16 scores for groups of four.
Opening eight more pairs adds up to 16 passage scores. Partial groups can reduce actual work.
Every search scans the entire top level. Diagnostic checks are separate.</p>
<details><summary>Break down retrieval by number of required sessions</summary>
<div id="sizes" class="panel"></div></details>
<details><summary>Inspect cached CPU times and returned bytes</summary>
<div id="cost" class="panel"></div>
<p class="note">Build time includes history preparation, ordering and summaries. Times are in milliseconds.
Embeddings were cached. These timings come from a single run.</p></details>
<details><summary>Compare the 25 open tests</summary>
<label>Test and archive size<select id="panel"></select></label>
<div id="extras" class="panel"></div>
<p class="note">First counts a supporting record at rank one. Only the synthetic copy task checks answer accuracy.
Copy counts exact answers. Copy + all also requires the full evidence.
Rotated counts complete retrievals on the fixed NoLiMa histories after changing which question was asked.</p>
</details>
<footer>Frozen E5-base-v2 · No training · <a href="../../exp_00622/001_middle/index.html">Previous study F622</a></footer>
</main>
<script>
const {records,memory,pairs,panels}=PAYLOAD
const arms=['A','Early','Late']
const names={A:'A · Reference',Early:'Early',Late:'Late'}
const widths={A:[32,16,8],Early:[40,16,8],Late:[32,16,16]}
const supported=records.filter(r=>r.support.length)
const $=id=>document.getElementById(id)
const num=x=>x.toLocaleString('en-US')
const sign=x=>(x>0?'+':'')+num(x)
const html=(items,fn)=>items.map(fn).join('')
const sum=(rows,test)=>rows.filter(test).length
function table(id,label,head,rows){
 $(id).innerHTML='<table aria-label="'+label+'"><thead><tr>'+html(head,h=>'<th scope="col">'+h+'</th>')+
 '</tr></thead><tbody>'+html(rows,([k,...cells])=>'<tr><th scope="row" class="'+(arms.includes(k)?k:'')+'">'+
 (names[k]||k)+'</th>'+html(cells,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function summary(){
 $('overview').innerHTML=html(arms,a=>{
   const m=memory[a], [top,mid,bottom]=widths[a]
   return '<article class="'+a+'"><h3>'+names[a]+'</h3><strong>'+m.all+'</strong> / 470 complete'+
    '<small>Keep '+top+' groups, '+mid+' quartets, '+bottom+' pairs</small>'+
    '<small>'+num(m.reads)+' comparisons · '+(a==='A'?'baseline':sign(m.reads-memory.A.reads)+' vs A')+'</small></article>'
 })
 const met=arms.slice(1).filter(a=>memory[a].all>=390&&memory[a].reads<=127185)
 $('goal').textContent=(met.length?met.join(' and ')+(met.length===1?' meets':' meet'):'Neither wider search meets')+
   ' the target of at least 390 complete returns within 127,185 comparisons. The earlier long-window scan used 133,692.'
 table('pairs','Complete retrieval changes',['Comparison','Gained','Lost','Net questions','95% interval'],
   pairs.map(([label,w,l,lo,hi])=>[label,w,l,sign(w-l),sign(lo)+' to '+sign(hi)]))
 table('primary','LongMemEval S evidence at four',['Method','All /470','One /170','Several /300','Any /470','Empty on unsupported /30'],
   arms.map(a=>{const m=memory[a];return [a,m.all,m.single,m.multi,m.any,m.empty_on_missing]}))
 table('work','Comparisons across 500 requests',['Method','Groups of 8','Groups of 4','Pairs','Passages','Total'],
   arms.map(a=>[a,...memory[a].counts.map(num),num(memory[a].reads)]))
 const sets=[1,2,3,4,5].map(n=>supported.filter(r=>Math.min(r.support.length,5)===n))
 table('sizes','Complete returns by required sessions',['Method','One','Two','Three','Four','Five or more'],
   arms.map(a=>[a,...sets.map(s=>sum(s,r=>r[a].win)+' / '+s.length)]))
 table('cost','Cached CPU times and mean bytes returned',['Method','Mean build','Lookup p50','Lookup p95','Bytes returned'],
   arms.map(a=>{const m=memory[a];return [a,m.mean_total_build_ms.toFixed(3),m.p50_ms.toFixed(3),
    m.p95_ms.toFixed(3),num(Math.round(m.mean_returned_bytes))]}))
}
function stages(){
 const target=Number($('metric').value)
 table('stages','Evidence remaining at each cut',['Method','Groups of 8','Groups of 4','Pairs','All in final four'],
   arms.map(a=>[a,...[0,1,2].map(i=>sum(supported,r=>r[a].paths[i].every(k=>k>=target))),memory[a].all]))
}
function tasks(){
 const panel=panels[$('panel').selectedIndex]
 const copy='em' in panel.arms.A, rotated='rotated' in panel.arms.A
 table('extras','Retrieval and copy by task',['Method','All /'+num(panel.n),'Any','First','Comparisons',
   ...(copy?['Copy','Copy + all']:[]),...(rotated?['Rotated']:[])],
   arms.map(a=>{const r=panel.arms[a];return [a,r.all,r.any,r.first,num(r.reads),
     ...(copy?[r.em,r.em_all]:[]),...(rotated?[r.rotated]:[])]}))
}

const early=supported.filter(r=>r.early),late=supported.filter(r=>r.late)
const filters=[
 ['Previous early losses',early,'Early kept a best passage for every required session at the first cut on '+
  sum(early,r=>r.Early.paths[0].every(k=>k===2))+' of '+early.length+' and returned all evidence on '+sum(early,r=>r.Early.win)+'.'],
 ['Sessions lost at the pair cut',late,'Late kept every session through pair selection on '+
  sum(late,r=>r.Late.paths[2].every(Boolean))+' of '+late.length+' and returned all evidence on '+sum(late,r=>r.Late.win)+'.'],
 ['Early gains over A',supported.filter(r=>r.Early.win&&!r.A.win)],
 ['Early losses against A',supported.filter(r=>r.A.win&&!r.Early.win)],
 ['Late gains over A',supported.filter(r=>r.Late.win&&!r.A.win)],
 ['Late losses against A',supported.filter(r=>r.A.win&&!r.Late.win)],
 ['Early and Late differ on success',supported.filter(r=>r.Early.win!==r.Late.win)],
 ['A wins displaced at final ranking',supported.filter(r=>r.A.win&&arms.slice(1).some(a=>!r[a].win&&r[a].paths[2].every(Boolean)))],
 ['More than four required',supported.filter(r=>r.support.length>4)],
 ['All supported questions',supported],['No supporting evidence',records.filter(r=>!r.support.length)]]
let rows=[],position=0
function groups(){
 filters.forEach(([label,list,note],i)=>{
   const option=new Option(label+' ('+list.length+')',i)
   option.disabled=!list.length
   $('kind').add(option)
   if(!note)return
   const button=document.createElement('button')
   button.innerHTML='<b>'+label+' · '+list.length+'</b>'+note
   button.onclick=()=>{$('kind').value=i;filter()}
   $('groups').append(button)
 })
}
function filter(){
 const k=Number($('kind').value)
 rows=filters[k][1]
 $('question').replaceChildren()
 rows.forEach((r,i)=>$('question').add(new Option((i+1)+' · '+r.case,i)))
 Array.from($('groups').children).forEach((el,i)=>el.setAttribute('aria-pressed',String(k===i)))
 $('subset').textContent=rows.length+(rows.length===1?' request':' requests')+' in this group. '+(rows[0].support.length?
    arms.map(a=>a+' found all evidence on '+sum(rows,r=>r[a].win)).join(' · ')+'.':
    'Only work and empty returns count here.')
 show(0)
}
function show(i){
 position=i
 const r=rows[i], support=r.support
 $('question').selectedIndex=i
 $('back').disabled=i===0
 $('next').disabled=i===rows.length-1
 $('caption').textContent=(i+1)+' of '+rows.length+' · '+r.case+' · '+(support.length?'Required '+support.join(', '):'No supporting evidence')
 const rank=items=>'<span class="chips">'+(html(items,k=>support.includes(k)?'<mark>'+k+'</mark>':'<span>'+k+'</span>')||'Empty')+'</span>'
 $('reference').innerHTML='Three-level ranking from F617 &nbsp;'+rank(r.three)
 $('trace').innerHTML=html(arms,a=>{
   const t=r[a], missing=support.filter(k=>!t.rank.includes(k))
   const steps=html(['Groups of 8','Groups of 4','Pairs'],(label,j)=>{
     const cells=html(t.paths[j],(flag,k)=>flag===2?'<mark>'+support[k]+'</mark>':
      '<span class="'+(flag?'other':'missing')+'">'+support[k]+'</span>')
     return '<div class="step">'+label+'<span class="chips">'+(cells||'—')+'</span></div>'
   })
   const first=t.paths.findIndex(path=>path.includes(0))
   const reason=!support.length?'No retrieval target':t.win?'Complete':
     'Missing '+missing.join(', ')+' · '+(support.length>4?'Over budget':first<0?'Final ranking':
       'First loss at '+['groups of 8','groups of 4','pairs'][first])
   return '<article class="'+a+'"><h3>'+names[a]+'</h3><small>'+t.counts.reduce((x,y)=>x+y)+
    ' comparisons · '+t.counts[3]+' passages</small>'+steps+'<div class="rank">Final &nbsp;'+rank(t.rank)+
    '</div><b>'+reason+'</b></article>'
 })
}
$('kind').onchange=filter
$('question').onchange=()=>show($('question').selectedIndex)
$('back').onclick=()=>show(position-1)
$('next').onclick=()=>show(position+1)
$('metric').onchange=stages
$('panel').onchange=tasks
panels.forEach((p,i)=>$('panel').add(new Option(p.label,i)))
summary()
stages()
groups()
filter()
tasks()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    folder = Path(sys.argv[1])
    raw = json.dumps(payload(folder), separators=(",",":"), allow_nan=False)
    (folder/"index.html").write_text(HTML.replace("PAYLOAD",raw.replace("<",r"\u003c")), encoding="utf-8")
