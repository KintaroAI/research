"""F624 offline explorer for a growing archive. Export no passage or cue text."""
from collections import Counter
import json
import math
from pathlib import Path
import sys


SIZES = [2**i for i in range(10, 18)]
METHODS = ("Flat", "Time", "Near")
GROUPS = {"old":638, "two":64, "three":32, "four":32, "newer":168}
COST = ("update_p50_us", "update_p95_us", "update_max_us", "merges",
        "comparisons", "total_vectors", "bytes")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def positions(ids, n, count):
    return len(ids) == len(set(ids)) == count and all(type(i) is int and 0 <= i < n for i in ids)


def lookup(record, n, method):
    """Retain final rankings and measured work, not the internal node lists."""
    rank, reads, ms = (record[key] for key in ("ranking", "reads", "ms"))
    require(positions(rank, n, 4) and type(reads) is int and reads >= 4
            and math.isfinite(ms) and ms >= 0, (n, method, "invalid lookup"))
    depth = 0
    if method == "Flat":
        require(reads == n, "incomplete flat scan")
    else:
        selected = record["selected"]
        depth = len(selected)
        require(0 < depth <= n.bit_length() and reads <= 95*depth
                and selected[0] == rank, (n, method, "depth or final selection"))
    return [rank, reads, ms, depth]


def payload(out):
    panel = json.loads((out/"panel.json").read_text())
    cues = [{k:q[k] for k in ("id", "support", "group")} for q in panel]
    require(Counter(q["group"] for q in cues) == GROUPS, "group coverage")
    lengths = {"old":1, "two":2, "three":3, "four":4, "newer":1}
    for q in cues:
        n = SIZES[-1] if q["group"] == "newer" else SIZES[0]
        require(positions(q["support"], n, lengths[q["group"]]), "invalid support")
    old = [q for q in panel if q["group"] == "old"]
    require(len({q["article"] for q in old}) == 43 and
            len({q["support"][0] for q in old}) == 192, "old article coverage")

    costs = {}
    for row in json.loads((out/"cost.json").read_text()):
        n = row["n"]
        require(n not in costs and n in SIZES, "invalid cost checkpoint")
        costs[n] = {}
        for method in METHODS[1:]:
            c = {k:row[method][k] for k in COST}
            for key in ("allocated_bytes", "max_merges", "max_comparisons"):
                if key in row[method]:
                    c[key] = row[method][key]
            require(all(math.isfinite(v) and v >= 0 for v in c.values())
                    and c["update_p50_us"] <= c["update_p95_us"] <= c["update_max_us"]
                    and c["total_vectors"] == n+c["merges"] < 2*n
                    and c.get("allocated_bytes", c["bytes"]) >= c["bytes"]
                    and c["comparisons"] <= 31*c["merges"], (n, method, "costs"))
            costs[n][method] = c
    require(sorted(costs) == SIZES, "missing cost checkpoint")

    series = {n:{} for n in SIZES}
    with (out/"results.jsonl").open() as f:
        for row in map(json.loads, f):
            n, i = row["n"], row["i"]
            require(n in series and type(i) is int and 0 <= i < len(cues)
                    and i not in series[n], (n, i, "invalid result identity"))
            series[n][i] = {name:lookup(row[name], n, name) for name in METHODS}
    for n, rows in series.items():
        expected = {i for i,q in enumerate(cues) if n == SIZES[-1] or q["group"] != "newer"}
        require(rows.keys() == expected, (n, "cue coverage"))
    # The scored run supplies the paired article bootstrap. A preview from
    # ranking logs alone must not imply that resampling has been done.
    interval = None
    if (out/"summary.json").is_file():
        summary = json.loads((out/"summary.json").read_text())
        final = summary["scales"][str(SIZES[-1])]["old"]
        endpoint = series[SIZES[-1]]
        supported = {a:{i for i,row in endpoint.items() if cues[i]["group"] == "old"
                        and cues[i]["support"][0] in row[a][0]} for a in METHODS}
        require(summary["draws"] == 20000 and summary["seed"] == 624 and all(
            len(supported[a]) == final[a]["all"] and
            len(supported[a] & supported["Flat"]) == final[a]["kept"] for a in METHODS),
            "unmatched endpoint summary")
        pair = final["bootstrap"]["delta_retained"]
        difference = (final["Near"]["kept"] - final["Time"]["kept"])/final["Flat"]["all"]
        require(math.isclose(pair["point"], difference), "unmatched retention difference")
        interval = [difference, *pair["ci95"]]
    return dict(cues=cues, sizes=SIZES, costs=costs, series=series, interval=interval)


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F624 · Retrieval as memory grows</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#192f3d;background:#f6f5ef;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(1130px,92%);margin:auto;padding:2.3rem 0 3rem}
h1,h2,h3{letter-spacing:-.034em;line-height:1.15}
h1{font-size:clamp(2rem,4.3vw,3.3rem);margin:.32em 0}
h2{font-size:clamp(1.38rem,3.6vw,2rem);margin:1.34em 0 .45em}
h3{font-size:1.12rem;margin:0 0 .45rem;letter-spacing:-.02em}
p{max-width:94ch;margin:.55em 0 .9em}
.tag{letter-spacing:.14em;font-size:.76rem;text-transform:uppercase;color:#066963;font-weight:750}
.note,footer,small{color:#506775;font-size:.9rem}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem;margin:1rem 0}
.Flat{--ink:#465f82}.Time{--ink:#a54716}.Near{--ink:#006c60}
article,.panel{background:white;border:1px solid #dce3e0;border-radius:.73rem}
article{padding:1rem;overflow-wrap:anywhere}
.outcome{border-top:4px solid var(--ink)}
.outcome h3,.outcome strong{color:var(--ink)}
.outcome strong{font-size:2.05rem;line-height:1.12}
small{display:block;margin-top:.46em}
.charts{grid-template-columns:repeat(2,minmax(0,1fr))}
.charts article{padding:.91rem}
.charts label{width:100%}
svg{display:block;width:100%;overflow:visible;margin:.5rem 0 0}
svg text{font:12px system-ui,sans-serif;fill:#476170}
svg rect.hit{fill:transparent;cursor:pointer}
svg rect.hit:hover{fill:#3969690b}
.legend{display:flex;gap:1.35em;flex-wrap:wrap;align-items:center;font-size:.94rem}
.legend b{color:var(--ink)}
.range{display:flex;align-items:center;gap:.8rem 1.35rem;flex-wrap:wrap;background:#e4edeb;padding:1rem;border-radius:.72rem}
.range label{display:flex;align-items:baseline;flex-wrap:wrap;gap:.4rem}
output{font-size:1.32rem;color:#006156}
input{flex:1 1 270px;width:100%;min-width:0;accent-color:#00695f;cursor:pointer}
.panel{overflow:auto;margin:.75rem 0}
table{border-collapse:collapse;white-space:nowrap;text-align:right;width:100%;font-size:.92rem}
td,th{padding:.63em .78em;border-bottom:1px solid #e1e8e5}
th:first-child{color:var(--ink);text-align:left;position:sticky;left:0;background:white}
thead th,thead th:first-child{background:#e4edeb}
tbody tr:last-child>*{border:0}
.controls{display:flex;align-items:end;gap:.75rem;flex-wrap:wrap;margin:.7rem 0}
label,summary{font-weight:665;font-size:.91rem}
label{display:grid;gap:.3rem;min-width:0;max-width:100%}
select,button{color:inherit;font:inherit;cursor:pointer;background:white;border:1px solid #a6b9bb;
 border-radius:.45rem;max-width:100%;min-width:0;padding:.55rem .68rem}
button:hover:enabled{border-color:#046a5e}
button:disabled{cursor:default;opacity:.48}
:focus-visible{outline:3px solid #b44b1b;outline-offset:3px}
nav{display:flex;gap:.42rem;font-size:.91rem;font-weight:620}
details{border-top:1px solid #cedbd7;margin-top:1rem}
summary,a{cursor:pointer;color:#00645a}
summary{padding:.7rem 0}
#case{background:#e8eeeb;border-radius:.82rem;padding:1rem;overflow-wrap:anywhere}
#trace{margin-bottom:0}
.rank{display:flex;flex-wrap:wrap;gap:.38rem;margin:.8rem 0}
.rank span,.rank mark{background:#eef1f4;border-radius:.3rem;padding:.12rem .39rem;font-size:.92rem}
.rank mark{background:#caede0;color:#0a5849;font-weight:700;box-shadow:inset 0 0 0 1px #348369}
.history{display:flex;gap:.33rem;margin:.45rem 0}
.history button{padding:0;flex:1 1 0;min-height:2rem;line-height:1;font-size:.9rem}
.history .pass{background:#d6f1e6;color:#075746}
.history .miss{background:#fae5d8;color:#8e341c}
.history button[aria-pressed=true]{outline:2px solid #23464c;outline-offset:1px}
footer{padding-top:1rem;margin-top:2rem;border-top:1px solid #cedbd7}
@media(max-width:930px){
 #trace{grid-template-columns:1fr}
 article,.charts article{padding:.8rem}
}
@media(max-width:780px){
 .charts{grid-template-columns:1fr}
 .controls label{flex:1 1 15rem}
}
@media(max-width:670px){
 main{padding-top:1.35rem}
 .grid{grid-template-columns:1fr;gap:.6rem}
 .range,#case{padding:.76rem}
 .outcome strong{font-size:1.7rem}
 th,td{font-size:.87rem;padding:.53em}
}
</style>
<main>
<div class="tag">F624 &nbsp; / &nbsp; Associative memory</div>
<h1>What survives as memory grows?</h1>
<p>We planted 192 article passages in the first 1,024 windows and asked the same 638 questions
after each doubling. <b>Flat</b> scores every original window. <b>Time</b> pairs the two oldest waiting
nodes. <b>Near</b> pairs the oldest with its closest match among the next 31.</p>
<div id="overview" class="grid"></div>
<p id="goal"></p>
<p id="interval" hidden></p>
<p class="note">At 131,072 windows, a tree must retain at least 90% of Flat’s successes using fewer than
half its comparisons. We require at least 100 distinct target windows among those successes.
The test measures evidence in the first four returns. No reader generated answers.</p>

<h2>Follow seven doublings</h2>
<div class="legend"><b class="Flat">◆ Flat</b><b class="Time">■ Time</b><b class="Near">● Near</b></div>
<div class="charts grid">
<article><label>Old SQuAD questions<select id="quality">
<option value="retained">Share of Flat successes kept</option>
<option value="all">All evidence returned</option>
</select></label><div id="qualityPlot"></div></article>
<article><label>Work per old SQuAD question<select id="work">
<option value="reads">Mean comparisons · log scale</option>
<option value="p50">Cached p50 in ms · log scale</option>
<option value="p95">Cached p95 in ms · log scale</option>
</select></label><div id="workPlot"></div></article>
</div>
<div class="range">
<label for="scale">Archive size <output id="size"></output></label>
<input aria-label="Archive size in doublings" type="range" min="0" max="7" step="1" value="7" id="scale">
</div>
<p class="note">Select a point or move the slider to inspect that size below.
Both plots use the original 638 questions. The retention plot marks the 90% target with a dotted line.
Time and Near overlap when they do the same amount of work.</p>
<details><summary>Read the plotted values at every size</summary>
<div id="values" class="panel"></div></details>

<h2>Which successes did each tree keep?</h2>
<div class="controls"><label>Question group<select id="group">
<option value="old">Original SQuAD targets</option>
<option value="two">MuSiQue · two required windows</option>
<option value="three">MuSiQue · three required windows</option>
<option value="four">MuSiQue · four required windows</option>
<option value="newer">Newer SQuAD targets · final size only</option>
</select></label></div>
<p id="scope" aria-live="polite"></p>
<div id="results" class="panel"></div>
<p class="note">All needs every supporting window. Any needs at least one. Kept and lost split the questions
where Flat returned all evidence. New counts successes on Flat misses, which do not count toward retention.</p>
<div id="lookup" class="panel"></div>
<p class="note">Work includes every summary and original window scored. Cached times exclude encoding and
verification. Levels include the original windows.</p>
<div class="controls">
<label>Filter questions<select id="subset"></select></label>
<label>Question ID<select id="question"></select></label>
<nav aria-label="Browse questions"><button id="back">← Previous</button><button id="next">Next →</button></nav>
</div>
<section id="case" aria-live="polite">
<h3 id="caption"></h3>
<div id="explain"></div>
<div id="trace" class="grid"></div>
</section>
<p class="note">Positions start at zero. Lists run from best to worst, with required windows outlined.
Each row of buttons shows the same question as the archive doubles, from 1,024 to 131,072 windows.
A check means all evidence was returned. A cross means at least one window was missing.
Select a button to follow this question to another size.</p>

<h2>What did it cost to add the windows?</h2>
<p id="costScope"></p>
<div id="updates" class="panel"></div>
<div id="storage" class="panel"></div>
<p class="note">At each height the tree waits for 32 nodes, joins two and passes the new parent up one level.
Earlier pairs stay fixed. Neighbor comparisons apply only to finding a partner.
The vector count includes originals and parents. Each node stores a 3,072-byte vector and 32 bytes of metadata.
Unused space comes from allocating storage in blocks of 128 nodes. These counts exclude Python objects.</p>
<footer>F624 · One constructed stream of open E5 windows ·
<a href="../../exp_00623/001_budget/index.html">F623 search budgets</a></footer>
</main>
<script>
const {cues,sizes,costs,series,interval}=PAYLOAD
const methods=['Flat','Time','Near'], trees=methods.slice(1)
const $=id=>document.getElementById(id)
const format=x=>x.toLocaleString('en-US',{maximumFractionDigits:2})
const percent=x=>x===null?'—':(100*x).toFixed(1)+'%'
const html=(items,fn)=>items.map(fn).join('')
const count=(items,test)=>items.filter(test).length
const groupIds=group=>cues.map((q,i)=>q.group===group?i:-1).filter(i=>i>=0)
function hits(n,i,a){
 const ranks=series[n][i][a][0]
 return cues[i].support.filter(p=>ranks.includes(p)).length
}
const win=(n,i,a)=>hits(n,i,a)===cues[i].support.length
function percentile(sorted,q){
 const pos=(sorted.length-1)*q, lo=Math.floor(pos), hi=Math.ceil(pos)
 return sorted[lo]+(sorted[hi]-sorted[lo])*(pos-lo)
}
function summarize(n,ids){
 const output={}
 for(const a of methods){
   const yes=ids.filter(i=>win(n,i,a))
   const kept=count(yes,i=>win(n,i,'Flat'))
   const flat=a==='Flat'?yes.length:output.Flat.all
   const records=ids.map(i=>series[n][i][a])
   const times=records.map(r=>r[2]).sort((x,y)=>x-y)
   const total=records.reduce((sum,r)=>sum+r[1],0)
   output[a]={all:yes.length,any:count(ids,i=>hits(n,i,a)>0),kept,lost:flat-kept,gained:yes.length-kept,
    retained:flat?kept/flat:null,reads:total/ids.length,total,levels:Math.max(...records.map(r=>r[3])),
    p50:percentile(times,.5),p95:percentile(times,.95)}
 }
 return output
}
const old=groupIds('old'),trend=sizes.map(n=>summarize(n,old))
let size=7, ids=[], rows=[], position=0
function table(id,label,headers,data){
 $(id).innerHTML='<table aria-label="'+label+'"><thead><tr>'+html(headers,h=>'<th scope="col">'+h+'</th>')+
  '</tr></thead><tbody>'+html(data,([k,...cells])=>'<tr><th scope="row" class="'+(methods.includes(k)?k:'')+'">'+
  k+'</th>'+html(cells,v=>'<td>'+v+'</td>')+'</tr>')+'</tbody></table>'
}
function overview(){
 const n=sizes[7], stats=trend[7], flat=stats.Flat
 const distinct=new Set(old.filter(i=>win(n,i,'Flat')).map(i=>cues[i].support[0])).size
 $('overview').innerHTML=html(methods,a=>{
   const s=stats[a]
   return '<article class="outcome '+a+'"><h3>'+a+' at '+format(n)+'</h3><strong>'+s.all+
    '</strong> / '+old.length+' complete<small>'+(a==='Flat'?distinct+' distinct targets found':
     s.kept+' / '+flat.all+' Flat hits kept · '+percent(s.retained))+'</small><small>'+
     format(s.reads)+' comparisons per question</small></article>'
 })
 const met=trees.filter(a=>stats[a].retained>=.9&&stats[a].total*2<flat.total)
 $('goal').textContent=distinct<100?'Too few distinct targets for a retention decision.':
   met.length===2?'Both trees met the retention and comparison targets.':
   met.length===1?met[0]+' met both targets.':'Neither tree met both targets.'
 if(interval){
   const points=v=>(v>0?'+':'')+(v*100).toFixed(2)
   const [d,lo,hi]=interval
   $('interval').hidden=false
   $('interval').textContent='At the final size the retention difference for Near minus Time was '+
    points(d)+' percentage points. The 95% interval was '+points(lo)+' to '+points(hi)+
    ' points across 20,000 paired resamples of whole articles.'+
    (lo<=0&&hi>=0?' The interval leaves the direction uncertain.':'')
 }
}
const colors={Flat:'#465f82',Time:'#a54716',Near:'#006c60'}
function metric(row,k){
 if(k==='all')return row.all/old.length
 return row[k]
}
const display=(v,rate)=>rate?percent(v):v===null?'—':format(v)
function plot(key){
 const host=$(key+'Plot'), rate=key==='quality', field=$(key).value
 const width=Math.max(236,host.clientWidth), L=49,R=width-28,T=18,B=198
 const values=trend.map(point=>methods.map(a=>metric(point[a],field)))
 const positive=values.flat().filter(v=>v>0)
 const low=rate||!positive.length?0:Math.floor(Math.log10(Math.min(...positive)))
 const high=rate||!positive.length?1:Math.max(low+1,Math.ceil(Math.log10(Math.max(...positive))))
 const step=(R-L)/7
 const x=i=>L+i*step
 const y=v=>B-(B-T)*((rate?v:Math.log10(v))-low)/(high-low)
 const ticks=rate?[0,.25,.5,.75,1]:Array.from({length:high-low+1},(_,i)=>10**(low+i))
 const visible=v=>v!==null&&(rate||v>0)
 let chart='<svg role="img" aria-label="'+$(key).selectedOptions[0].text+'" viewBox="0 0 '+width+' 238">'+
   '<rect x="'+(x(size)-step*.34)+'" y="7" height="200" width="'+step*.68+'" fill="#e9f2ed" rx="3"/>'
 for(const mark of ticks){
   const label=rate?percent(mark).replace('.0',''):mark>=1e6?(mark/1e6)+'M':mark>=1000?(mark/1000)+'k':String(mark)
   chart+='<path stroke="#dee5e3" d="M'+L+' '+y(mark)+'H'+R+'"/><text x="'+(L-6)+'" y="'+(y(mark)+4)+
    '" text-anchor="end">'+label+'</text>'
 }
 if(field==='retained')chart+='<path stroke="#687a83" stroke-dasharray="3 4" d="M'+L+' '+y(.9)+'H'+R+'"/>'
 for(const i of (width<395?[0,3,7]:[0,2,4,7])){
   chart+='<text x="'+x(i)+'" y="226" text-anchor="middle">'+format(sizes[i])+'</text>'
 }
 methods.forEach((a,j)=>{
   const path=values.map((arr,i)=>visible(arr[j])?((i&&visible(values[i-1][j])?'L':'M')+x(i)+' '+y(arr[j])):'').join('')
   chart+='<path d="'+path+'" fill="none" stroke="'+colors[a]+'" stroke-width="'+(j===1?4:2.3)+
     '" stroke-dasharray="'+['5 3','none','none'][j]+'"/>'
   values.forEach((arr,i)=>{
     if(!visible(arr[j]))return
     chart+='<g transform="translate('+x(i)+' '+y(arr[j])+')" fill="'+colors[a]+'">'+
       ['<path d="M0 -6L6 0L0 6L-6 0Z"/>','<rect x="-5" y="-5" width="10" height="10"/>',
        '<circle r="3.6" stroke="white" stroke-width="1"/>'][j]+'</g>'
   })
 })
 values.forEach((arr,i)=>{
   const hint=methods.map((a,j)=>a+' '+display(arr[j],rate)).join(' · ')
   chart+='<rect class="hit" data-index="'+i+'" x="'+(x(i)-step/2)+'" y="0" width="'+step+
     '" height="238"><title>'+format(sizes[i])+' windows · '+hint+'</title></rect>'
 })
 host.innerHTML=chart+'</svg>'
 host.querySelectorAll('.hit').forEach(rect=>rect.onclick=()=>choose(Number(rect.dataset.index)))
}
function plots(){
 plot('quality')
 plot('work')
 const rows=[]
 sizes.forEach((n,i)=>{
   for(const key of ['quality','work']){
     const entry=$(key)
     rows.push([format(n),entry.selectedOptions[0].text,...methods.map(a=>
       display(metric(trend[i][a],entry.value),key==='quality'))])
   }
 })
 table('values','Values from both plots',['Windows','Measure',...methods],rows)
}
function costsAt(n){
 const cost=costs[n]
 const space=trees.every(a=>'allocated_bytes' in cost[a])
 const tails=trees.every(a=>'max_merges' in cost[a]&&'max_comparisons' in cost[a])
 $('costScope').textContent='At '+format(n)+' windows. Merge and comparison totals are cumulative. Update times are in microseconds.'
 const fields=['update_p50_us','update_p95_us','update_max_us','merges','comparisons']
 if(tails)fields.push('max_merges','max_comparisons')
 table('updates','Time to append a window',['Method','p50 µs','p95 µs','Max µs','Merges','Neighbor comparisons',
   ...(tails?['Max merges per insert','Max comparisons per insert']:[])],
   trees.map(a=>[a,...fields.map(k=>format(cost[a][k]))]))
 table('storage','Space in use',['Method','Original windows','Vectors including parents','Used MiB',
   ...(space?['Allocated MiB','Unused MiB']:[])],
   trees.map(a=>[a,format(n),format(cost[a].total_vectors),format(cost[a].bytes/1048576),
    ...(space?[format(cost[a].allocated_bytes/1048576),format((cost[a].allocated_bytes-cost[a].bytes)/1048576)]:[])]))
}
function detail(n){
 ids=groupIds($('group').value)
 const s=summarize(n,ids)
 $('scope').textContent=format(ids.length)+' questions at '+format(n)+' windows. '+
   ($('group').value==='old'?'These questions cover 43 articles.':'This group is a separate diagnostic.')
 table('results','Recovery of all evidence',['Method','All /'+ids.length,'Any','Kept','Lost','New','Kept / Flat'],
   methods.map(a=>[a,s[a].all,s[a].any,...(a==='Flat'?['—','—','—','—']:
     [s[a].kept,s[a].lost,s[a].gained,percent(s[a].retained)])]))
 table('lookup','Measured lookup work and time',['Method','Mean comparisons','Share of Flat','p50 ms','p95 ms','Levels'],
   methods.map(a=>[a,format(s[a].reads),percent(s[a].reads/n),s[a].p50.toFixed(3),
     s[a].p95.toFixed(3),s[a].levels||'—']))
}
function filtersFor(n){
 const works=(i,a)=>win(n,i,a)
 return [
   ['All questions',ids],
   ['Near lost a Flat success',ids.filter(i=>works(i,'Flat')&&!works(i,'Near'))],
   ['Time lost a Flat success',ids.filter(i=>works(i,'Flat')&&!works(i,'Time'))],
   ['Near found evidence Flat missed',ids.filter(i=>!works(i,'Flat')&&works(i,'Near'))],
   ['Time found evidence Flat missed',ids.filter(i=>!works(i,'Flat')&&works(i,'Time'))],
   ['Near and Time disagree',ids.filter(i=>works(i,'Time')!==works(i,'Near'))],
   ['All three succeeded',ids.filter(i=>methods.every(a=>works(i,a)))],
   ['All three missed',ids.filter(i=>methods.every(a=>!works(i,a)))]
 ]
}
function filter(preserve){
 const groups=filtersFor(sizes[size])
 const chosen=Number($('subset').value)
 const index=groups[chosen][1].length&&(preserve===undefined||groups[chosen][1].includes(preserve))?chosen:0
 $('subset').replaceChildren()
 groups.forEach(([name,list],i)=>{
   const option=new Option(name+' ('+list.length+')',i)
   option.disabled=!list.length
   $('subset').add(option)
 })
 $('subset').value=index
 rows=groups[index][1]
 $('question').replaceChildren()
 rows.forEach((id,i)=>$('question').add(new Option((i+1)+' · '+cues[id].id,i)))
 show(Math.max(0,rows.indexOf(preserve)))
}
function show(j){
 position=j
 const i=rows[j], n=sizes[size], cue=cues[i]
 $('question').selectedIndex=j
 $('back').disabled=j===0
 $('next').disabled=j===rows.length-1
 $('caption').textContent=(j+1)+' of '+rows.length+' · '+cue.id+' · '+format(n)+' windows'
 $('explain').textContent=(cue.support.length===1?'Required position ':'Required positions ')+cue.support.join(', ')+'. '+
   (win(n,i,'Flat')?'Flat found every required window.':'Flat missed at least one required window.')
 $('trace').innerHTML=html(methods,a=>{
   const [rank,reads,ms,depth]=series[n][i][a]
   const missing=cue.support.filter(p=>!rank.includes(p))
   const outcome=a==='Flat'?'':win(n,i,a)?(win(n,i,'Flat')?' · Kept':' · New'):
     win(n,i,'Flat')?' · Lost':' · Shared miss'
   const sequence=html(sizes,(prefix,k)=>{
     if(!series[prefix][i])return '<button disabled aria-label="No query at this size">–</button>'
     const passed=win(prefix,i,a), label=format(prefix)+' windows · '+(passed?'Complete':'Miss')
     return '<button data-index="'+k+'" title="'+label+'" aria-label="'+label+'" aria-pressed="'+(size===k)+
       '" class="'+(passed?'pass':'miss')+'">'+(passed?'✓':'×')+'</button>'
   })
   return '<article class="outcome '+a+'"><h3>'+a+outcome+'</h3><small>'+format(reads)+
     ' comparisons · '+ms.toFixed(3)+' ms</small><div class="rank">'+
     html(rank,k=>cue.support.includes(k)?'<mark>'+k+'</mark>':'<span>'+k+'</span>')+
     '</div><b>'+(missing.length?'Missing '+missing.join(', '):'Complete')+'</b>'+
     '<div class="history">'+sequence+'</div></article>'
 })
 $('trace').querySelectorAll('button[data-index]').forEach(b=>b.onclick=()=>choose(Number(b.dataset.index)))
}
function choose(index){
 const previous=rows[position]
 size=index
 $('scale').value=index
 const n=sizes[size]
 $('size').textContent=format(n)+' windows'
 $('scale').setAttribute('aria-valuetext',$('size').textContent)
 if(size<7&&$('group').value==='newer')$('group').value='old'
 plots()
 detail(n)
 costsAt(n)
 filter(previous)
}
$('group').onchange=()=>{
 $('subset').value=0
 choose($('group').value==='newer'?7:size)
}
$('subset').onchange=()=>filter()
$('question').onchange=()=>show($('question').selectedIndex)
$('next').onclick=()=>show(position+1)
$('back').onclick=()=>show(position-1)
$('scale').oninput=()=>choose(Number($('scale').value))
$('quality').onchange=plots
$('work').onchange=plots
window.addEventListener('resize',plots)
overview()
choose(7)
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    raw = json.dumps(payload(out), separators=(",",":"), allow_nan=False)
    (out/"index.html").write_text(HTML.replace("PAYLOAD", raw.replace("<", r"\u003c")), encoding="utf-8")
