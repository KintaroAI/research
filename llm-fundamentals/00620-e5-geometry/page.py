"""F620 offline comparison of geometry and scores on frozen F619 summaries."""
import json
from pathlib import Path
import sys


def payload(out):
    """Expose only the first draw of the aggregate diagnostics."""
    panels = json.loads((out / "summary.json").read_text())["panels"]
    fields = ("energy rank entropy leading local_rank cosine aligned shuffled slot "
              "offset common corr winner sd score").split()
    expected = {f"{a}{i}" for a in ("A", "B", "C", "D0", "D") for i in range(1, 4)}
    result = {}
    for name, sizes in (("LongMemEval", (500, 500, 62492)), ("SQuAD", (8439, 3, 384))):
        panel = panels[name]
        counts = {k: panel[k] for k in ("queries", "histories", "paths")}
        rows = {str(r["arm"]) + str(r["depth"]): {k: r[k] for k in fields}
                for r in panel["rows"]}
        if tuple(counts.values()) != sizes or set(rows) != expected | {"raw0"} or len(panel["rows"]) != 16:
            raise ValueError(f"Incomplete {name} panel")
        result[name] = dict(**counts, rows=rows)
    return result


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F620 · How summaries change with depth</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f5f6f0;color:#163c40;font:16px/1.54 system-ui,sans-serif}
main{max-width:1160px;margin:auto;padding:2.8rem 3vw 4rem}
p{max-width:86ch;margin:.6rem 0 1rem}a{color:#006954}
.tag{font-size:.8rem;font-weight:750;letter-spacing:.13em;text-transform:uppercase;color:#26766a}
h1,h2,h3{letter-spacing:-.035em;line-height:1.12}
h1{font-size:clamp(2.05rem,4.4vw,3.3rem);max-width:20em;margin:.45em 0}
h2{font-size:clamp(1.4rem,3vw,1.86rem);margin:1.35em 0 .4em}
h3{font-size:1.08rem;margin:.18rem 0 .42rem;letter-spacing:-.01em}
label,.legend{font-size:.92rem;font-weight:650}
.note,footer{font-size:.92rem;color:#456063}
.controls,.legend{display:flex;gap:.8rem 1.6rem;flex-wrap:wrap}
.controls{margin:1.3rem 0 .5rem}
label{display:grid;gap:.24rem;max-width:100%}
select{font:inherit;color:inherit;min-width:0;padding:.56rem;background:#fff;border:1px solid #90afa4;border-radius:.43rem}
:focus-visible{outline:3px solid #b0601e;outline-offset:3px}
.legend{margin:1rem 0 .65rem;gap:.4rem 1.4rem}
.learned{color:#026953}.fixed{color:#9c431b}
#charts{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.85rem}
article{background:white;border-radius:.8rem;overflow:hidden}
header{background:#133f45;color:white;padding:.9rem 1rem 1rem;font-variant-numeric:tabular-nums}
header strong{color:#adf4d6;font-size:1.65rem}header span{color:#ffdfaf}
article p{font-size:.89rem;margin:.15rem 1rem 1.1rem}
svg{width:100%;display:block;color:#34585a;font:13px system-ui,sans-serif}
.panel{overflow:auto;border-radius:.72rem;background:white;margin:.7rem 0}
table{width:100%;font-size:.94rem;font-variant-numeric:tabular-nums;border-collapse:collapse;table-layout:fixed}
td,th{padding:.6rem .85rem;border-bottom:1px solid #dde9e3;text-align:right}
th:first-child{text-align:left;width:40%;overflow-wrap:anywhere}
thead th{background:#dfede7}thead th:last-child{background:#ffedc8}
tbody th{font-weight:560}td{white-space:nowrap}
details{margin:.8rem 0}summary{cursor:pointer;color:#006954;font-weight:630}
footer{margin-top:2rem;padding-top:1rem;border-top:1px solid #bcd1ca}
@media(max-width:915px){
 main{padding:1.8rem 4vw 3.5rem}#charts{grid-template-columns:1fr}
 article svg{max-width:415px;margin:auto}label{flex:1 0 15rem}
}
@media(max-width:530px){
 td,th{padding:.55rem .2rem}th:first-child{width:36%;padding-left:.4rem}
 table{font-size:clamp(.71rem,3.4vw,.9rem)}.legend{display:grid}
}
</style>
<main>
<div class="tag">F620 &nbsp; / &nbsp; Frozen memory</div>
<h1>Do summaries stay distinct as the tree grows?</h1>
<p>Follow the same passages through three merges. A model can still distinguish passages
even if its scores drift far from the original embedding scale. The models trained through
the first two merges. The third tests a new depth.</p>
<div class="controls">
<label>Dataset<select id="panel">
<option value="LongMemEval">LongMemEval S</option>
<option value="SQuAD">SQuAD · held-out articles</option></select></label>
<label>Learned method and fixed control<select id="arm">
<option value="C">C · Transformer vs mean</option><option value="B">B · Weighted vs mean</option>
<option value="D">D · Two vectors vs two means</option></select></label>
</div>
<p id="sample" aria-live="polite" class="note"></p>
<noscript>Enable JavaScript to view this offline comparison.</noscript>
<h2>From original passages to the third merge</h2>
<div class="legend"><span class="learned" id="method"></span><span class="fixed" id="control"></span></div>
<div id="charts"></div>
<p class="note">The figures above each chart compare the third merge. Shading marks that extra
depth. The first two charts use the same number of vectors at every level. The last chart scores
all complete groups. Each chart has its own vertical scale.</p>
<details><summary>Show chart values by level</summary><div class="panel" id="plotvalues"></div></details>
<h2>How many directions carry the variation?</h2>
<p>Subtract the mean vector within each history, then pool the remaining variation.
A constant embedding has zero spread. Even with substantial spread, a few directions can
carry most of it. The two rank measures give more weight to well-used directions.
Participation rank is more sensitive to the strongest ones.</p>
<div class="panel" id="ranks"></div>
<p class="note">The largest direction's share measures concentration. The local rank is the median
participation rank measured inside each history. Both the 768 features and the number of sampled
vectors limit measurable rank. Compare each learned method to its control at the same depth.</p>
<h2>Do matching passages still point the same way?</h2>
<p>Compare the cosine of each learned vector with its fixed counterpart for the same passage.
Centering removes each method’s average vector within a history. For the shifted comparison,
pair each centered vector with the control half a history away in similarity order.
Higher cosine indicates closer directions.</p>
<div class="panel" id="alignment"></div>
<p class="note" id="slotnote"></p>
<h2>Does a shift in scores change the winner?</h2>
<p>A constant offset for a given question preserves the order of the candidates but can affect
how they compete with a passage that skipped a merge. Compare the common share of the squared
score change with how often the winning group stays the same.</p>
<div class="panel" id="scores"></div>
<p class="note">The mean offset is the learned score minus the fixed score, averaged over
groups and questions. For score spread we take the standard deviation across groups and
average it over questions. Correlation measures how closely the scores vary together after
centering. Winner agreement measures whether the two methods picked the same top group. Neither
measure checks which group contained the answer.</p>
<footer>This diagnostic uses the first matched draw, seed 620, and the frozen models from
<a href="../../exp_00619/001_routing/index.html">F619</a>. The earlier comparison includes the
64 cases with a leftover passage. Here we omit incomplete groups of 16 from the geometry.
Overlapping histories and reused distractors limit generalization.</footer>
</main>
<script>
const panels=PAYLOAD, $=s=>document.getElementById(s)
const names={A:'A · Mean',B:'B · Weighted',C:'C · Transformer',D0:'D0 · Two means',D:'D · Two learned vectors'}
const count=n=>n.toLocaleString('en-US')
const value=(v,d=3)=>v==null?'—':v===0?'0':Math.abs(v)<.5*10**(-d)?v.toExponential(1):v.toFixed(d)
const percent=v=>v==null?'—':v>.9999&&v<1?'&gt;99.99%':value(100*v,2)+'%'
const cards=[
 ['energy','Spread',3,'Mean squared distance from the center. At or below 10⁻¹⁰ we flag numerical collapse.'],
 ['rank','Participation rank',1,'The effective number of directions sharing the variation. Uniform variation across ten directions gives ten.'],
 ['score','Mean query score',3,'Each question contributes its average score over candidate groups. A lower mean can coexist with useful ranking.']
]
function plot([key,title,digits,info],lr,ref){
 const series=[lr,ref].map(r=>r.map(z=>z[key]))
 const min=Math.min(0,...series.flat()),max=Math.max(.001,...series.flat())
 const step=(max-min)/4, x=i=>62+82*i,y=v=>26+129*(max-v)/(max-min)
 const points=[[0,"Raw"],[1,"First"],[2,"Second"],[3,"Third"]]
 let svg='<svg viewBox="0 0 350 198" role="img" aria-label="'+title+' at original and three merged levels. Values in chart table below.">'+
   '<rect fill="#fff2da" x="267" y="10" width="75" height="176" rx="9"/>'
 for(let j=0;j<=4;j++){
  const v=j===4?min:max-j*step
  svg+='<path stroke="#cdded8" d="M52 '+y(v)+'H337"/><text text-anchor="end" fill="currentColor" x="47" y="'+(y(v)+4)+'">'+value(v, digits===1?1:2)+'</text>'
 }
 for(const [i,label] of points)svg+='<text x="'+x(i)+'" y="177" fill="currentColor" text-anchor="middle">'+label+'</text>'
 for(const i of [1,0]){
  const color=i?'#a64b1f':'#006953', pts=series[i]
  svg+='<polyline points="'+pts.map((v,k)=>x(k)+','+y(v)).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.8" '+(i?'stroke-dasharray="6 5"':'')+'/>'
  pts.forEach((v,k)=>{
   svg+='<g transform="translate('+x(k)+' '+y(v)+')"><title>'+points[k][1]+' · '+(i?'Fixed':'Learned')+' '+value(v,digits)+'</title>'+
    (i?'<rect x="-5.6" y="-5.6" width="11.2" height="11.2" fill="white" stroke="'+color+'" stroke-width="2.4"/>':'<circle r="4.4" fill="'+color+'"/>')+'</g>'
  })
 }
 return '<article><header><h3>'+title+'</h3><strong>'+value(series[0][3],digits)+'</strong> vs <span>'+
   value(series[1][3],digits)+'</span></header>'+svg+'</svg><p>'+info+'</p></article>'
}
function table(id,caption,metrics,all=false){
 const headings=all?['Raw','First','Second','Third']:['First','Second','Third']
 const row=([label,series,key,fmt=value])=>'<tr><th scope="row">'+label+'</th>'+
   series.slice(all?0:1).map(x=>'<td>'+fmt(x[key])+'</td>').join('')+'</tr>'
 $(id).innerHTML='<table aria-label="'+caption+'"><thead><tr><th scope="col">Measure</th>'+
  headings.map(h=>'<th scope="col">'+h+'</th>').join('')+'</tr></thead><tbody>'+metrics.map(row).join('')+'</tbody></table>'
}
function update(){
 const arm=$('arm').value, base=arm==='D'?'D0':'A', p=panels[$('panel').value]
 const levels=k=>[p.rows.raw0,...[1,2,3].map(i=>p.rows[k+i])]
 const lr=levels(arm),ref=levels(base)
 const both=(label,k,fmt)=>[[arm+' · '+label,lr,k,fmt],[base+' · '+label,ref,k,fmt]]
 $('sample').textContent=count(p.queries)+' questions · '+count(p.histories)+
  ($('panel').value==='SQuAD'?' archives · ':' histories · ')+count(p.paths)+' matched paths per level'
 $('method').textContent='●  '+names[arm]+' · solid'
 $('control').textContent='□  '+names[base]+' · dashed'
 $('charts').innerHTML=cards.map(card=>plot(card,lr,ref)).join('')
 table('plotvalues','Spread, participation rank and mean score including originals',
  cards.flatMap(([k,t,d])=>both(t,k,v=>value(v,d))),true)
 const rank=v=>value(v,1)
 table('ranks','Rank and concentration by merge',[
  ...both('Participation rank','rank',rank),...both('Entropy rank','entropy',rank),
  ...both('Largest direction','leading',percent),...both('Local rank','local_rank',rank)])
 const align=[['Matching vectors',lr,'cosine'],['Centered match',lr,'aligned'],['Shifted rows',lr,'shuffled']]
 if(arm==='D')align.push(...both('Two slots','slot'))
 table('alignment','Cosine with the fixed control and within paired slots',align)
 $('slotnote').textContent=arm==='D'?'The last two rows compare the two slots inside the same node before centering. A cosine near one means nearly parallel slots. The larger of the two query scores sets the group score.':''
 table('scores','Within-question score changes by merge',[
  ['Mean offset',lr,'offset'],['Common share',lr,'common',percent],...both('Score spread','sd',v=>value(v,4)),
  ['Score correlation',lr,'corr'],['Winner agreement',lr,'winner',percent]])
}
$('arm').onchange=$('panel').onchange=update
update()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    data = json.dumps(payload(out), allow_nan=False, separators=(",", ":"))
    (out / "index.html").write_text(HTML.replace("PAYLOAD", data), encoding="utf-8")
