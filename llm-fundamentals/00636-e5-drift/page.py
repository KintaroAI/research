"""F636. Compare old and new owner decisions in one portable HTML file."""
from hashlib import sha256
import json
from pathlib import Path
import sys


STEPS = (0, 16, 64, 256, 1024, 4096)


def load(folder):
    audit = json.loads((folder / "audit.json").read_text())

    def checked(name):
        content = (folder / name).read_bytes()
        if sha256(content).hexdigest() != audit["files"][name]:
            raise ValueError(f"{name} changed since the audit")
        return json.loads(content)

    test, fit = checked("test.json"), checked("fit.json")
    decision = audit["decision"]
    if any(test[k] != decision[k] for k in ("acquired", "retained", "byte_pass")):
        raise ValueError("Decision differs from the audit")
    cells = {}
    for key in ("old", "names", "verbs", "new"):
        doc = test["cells"][key]
        check = audit["cells"][key]
        arms = ["Text", "Raw0", "Raw4096"]
        if key in ("old", "new"):
            arms += ["Byte0", "Byte4096"] + [f"Raw{i}" for i in STEPS[1:-1]]
        masks = {}
        for arm in arms:
            hits = [r["pred"][arm] == r["gold"] for r in doc["rows"]]
            masks[arm] = dict(rows=hits, panels=[all(hits[i:i+8]) for i in range(0, len(hits), 8)])
        cells[key] = {}
        for arm in arms:
            score = check["scores"][arm]
            result = {k: score[k] for k in ("panels", "rows", "role", "role_pairs", "ties", "other",
                                             "old_names", "new_names")}
            for unit, bits in masks[arm].items():
                if len(bits) != (128 if unit == "panels" else 1024) or sum(bits) != score[unit]:
                    raise ValueError(f"Wrong {unit} for {key} {arm}")
            for base in (("Raw0", "Byte0") if arm.startswith("Byte") else ("Raw0",)):
                result[base] = {k: sum(x and y for x, y in zip(v, masks[base][k], strict=True))
                                for k, v in masks[arm].items()}
                if arm != "Text" and result[base]["panels"] != check["pairs"][arm][base]["retained"]:
                    raise ValueError(f"Wrong retention for {key} {arm}")
            cells[key][arm] = result
    return dict(cells=cells, decision=decision, steps=STEPS, pairs=audit["cells"]["new"]["pairs"]["Raw4096"],
                train=fit["train_rows"], permanent=fit["permanent_bytes"])


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F636 · Reading old records after learning new names</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f6f2;color:#132e3a;font:16px/1.47 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{width:min(970px,93%);margin:auto;padding:2rem 0 3rem}
header{border-left:5px solid #186452;padding-left:1rem}
header small{color:#146454;letter-spacing:.1em;font-weight:720;text-transform:uppercase;font-size:.79rem}
h1,h2,h3{margin:.35em 0;letter-spacing:-.035em;line-height:1.15}
h1{font-size:clamp(1.92rem,4.4vw,2.65rem)}
h2{font-size:clamp(1.35rem,3vw,1.65rem);margin-top:1.35em}
h3{font-size:1.01rem;letter-spacing:0}
p{max-width:95ch;margin:.57rem 0}
#result{font-size:1.1rem;font-weight:650}
.note,footer,small{font-size:.92rem;color:#4a616a}
summary{cursor:pointer;color:#056452;font-weight:640;margin:.7rem 0}
:focus-visible{outline:3px solid #b75424;outline-offset:3px}
button{cursor:pointer;color:inherit;font:inherit;border:1px solid #abc0bf;border-radius:.55rem;background:white}
.controls,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:.55rem 1rem;margin:.9rem 0}
.controls button{font-size:.93rem;padding:.47rem .78rem;font-weight:660}
.controls button[aria-pressed=true]{color:white;background:#174959;border-color:#174959}
.legend{font-size:.9rem}
.legend i{display:inline-block;width:.88rem;height:.73rem;margin-right:.4rem;border-radius:.17rem}
.kept{background:#215a85}.gain{background:#94c8e2}.fresh{background:#bd5524}
article,.panel{background:white;border:1px solid #d6e1df;border-radius:.76rem}
#chart{display:grid;grid-template-columns:3rem repeat(6,minmax(0,1fr));gap:.3rem;
 background:repeating-linear-gradient(to top,#dce5e4 0 1px,transparent 1px 25%) 0 0/100% 210px no-repeat}
#plot{padding:.1rem 1rem .75rem;margin-top:.7rem}
#chart button{border:0;background:transparent;padding:0;border-radius:.3rem;font-size:.88rem;font-weight:580;min-width:0}
#chart button:hover,#chart button[aria-pressed=true]{background:#175f5c0d}
#chart button span{display:block;padding:.42rem .1rem;margin-top:.3rem}
#chart button[aria-pressed=true] span{background:#164f50;color:white;border-radius:.36rem;font-weight:700}
.bars{height:210px;display:flex;justify-content:center;gap:5%;align-items:end}
.bar{height:100%;width:34%;max-width:3.12rem;display:flex;flex-direction:column-reverse}
.bar i{display:block}
.bar i:last-child,.fresh{border-radius:.25rem .25rem 0 0}
#axis{display:flex;height:210px;flex-direction:column;justify-content:space-between;font-size:.8rem;color:#49636b}
#axis b{line-height:0;font-weight:500}
#cards{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin:1rem 0}
article{padding:.88rem 1rem}
article strong{font-size:1.75rem;display:inline-block;line-height:1.24}
article p{margin:.28rem 0;font-size:.95rem}
article:first-child h3{color:#174d79}article:last-child h3{color:#934323}
.panel{overflow:auto;margin:.7rem 0}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:.9rem;text-align:right}
td,th{padding:.56rem .72rem;border-bottom:1px solid #dce4e2}
th:first-child{position:sticky;left:0;background:white;text-align:left}
thead th,thead th:first-child{background:#e3ece9}
tbody tr:last-child>*{border-bottom:0}
footer{padding-top:1rem;border-top:1px solid #ccd8d7;margin-top:1.4rem}
@media(max-width:660px){
 main{padding-top:1.25rem}
 #plot{padding:.15rem .55rem .6rem}
 #chart{grid-template-columns:2rem repeat(6,minmax(0,1fr));gap:.1rem}
 #chart button,#axis{font-size:.72rem}
 #cards{grid-template-columns:1fr;gap:.55rem}
 .controls button{font-size:.86rem;padding:.42rem .57rem}
 .controls,.legend{gap:.42rem .65rem}
 .legend{font-size:.81rem}
 article{padding:.66rem .84rem}
 th,td{font-size:.85rem;padding:.46rem}
}
</style>
<main>
<header>
<small>F636 · Reader adaptation</small>
<h1>Can the reader still use old records?</h1>
<p id="result"></p>
<p id="scope" class="note"></p>
</header>
<details><summary>How the final decision was made</summary>
<p id="acquisition"></p>
<p id="survival"></p>
<p class="note">Only step 4,096 decides the result. The paired intervals resample the same 24 original name pairs 20,000 times.</p>
</details>

<h2>Follow the reader through training</h2>
<p>An owner panel requires eight correct answers across both actor orders, both verbs and the questions
about ownership before and after transfer. Each question asks for one name. A tied answer fails.</p>
<div class="controls" role="group" aria-label="Counting unit">
<button id="panels">Complete panels</button><button id="rows">Individual answers</button>
</div>
<div id="plot" class="panel">
<div class="legend"><span><i class="kept"></i>Old kept from step 0</span>
<span><i class="gain"></i>Old gains</span><span><i class="fresh"></i>New total</span></div>
<div id="chart" role="group" aria-label="Select a training checkpoint"></div>
</div>
<p class="note">Select a step to inspect the raw vectors. The blue sections add up to the Old total.
Checkpoints are evenly spaced for comparison. The training steps between them vary.</p>
<div id="cards" aria-live="polite"></div>
<details><summary>See the exact counts at all six checkpoints</summary><div class="panel" id="history"></div></details>

<h2 id="breakdown"></h2>
<div class="panel" id="roles"></div>
<p class="note">Before and after each cover 512 questions. Both requires two correct answers on the same transfer.
Wrong cast counts answers from the other set of 16 names. Other excludes ties and both sets of names.</p>

<h2>Change names and verbs separately</h2>
<p>Old uses the familiar names with “gave” and “received”. Names changes only the people.
Verbs changes only the wording to “handed” and “took”. New changes both. Only New supplied training examples.</p>
<div class="panel" id="cross"></div>
<p id="unitNote" class="note"></p>
<h2>Does compression change survival?</h2>
<div class="panel" id="byte"></div>
<p class="note">Byte stores 772 bytes per event instead of 3,072 for Raw. The two kept columns compare the
final Byte successes with each starting set separately. Byte was measured only at the start and end.</p>
<footer id="rollback"></footer>
</main>
<script>
const {cells,decision,steps,pairs,train,permanent}=DATA
const $=id=>document.getElementById(id)
const fmt=x=>x.toLocaleString('en-US')
const frac=(a,b)=>fmt(a)+' / '+fmt(b)
const join=(v,f)=>v.map(f).join('')
const labels={old:'Old',names:'Names',verbs:'Verbs',new:'New'}
const main=['old','new']
const {old,new:fresh}=cells
let unit='panels',step=4096
const verdict=x=>x?'met':'missed'
const final=old.Raw4096,byte=old.Byte4096
$('result').textContent='After 4,096 updates, the reader '+verdict(decision.acquired)+' the New learning target. It solved '+
 fresh.Raw4096.panels+' of 128 New panels and kept '+final.Raw0.panels+' of '+old.Raw0.panels+' previously solved Old panels on raw records.'
$('scope').textContent='Training used '+fmt(train)+' new transfer sentences. Only the adapter that converts E5 records into Qwen inputs changed. The stored events, E5 and Qwen stayed fixed.'
const gain=pairs.Raw0.gained-pairs.Raw0.lost
const bounds=['Raw0','Raw4096Fixed','Raw4096Unrelated'].map(k=>(100*pairs[k].diff.ci95[0]).toFixed(2))
$('acquisition').textContent='New required 70% correct answers ('+frac(fresh.Raw4096.rows,1024)+'), half of the text wins kept ('+
 frac(pairs.Text.retained,fresh.Text.panels)+') and at least 16 extra panels (net '+gain+'). The lower 95% bounds against step 0, fixed actor order and unrelated records had to exceed zero. They were '+bounds.join(', ')+' percentage points.'
$('survival').textContent=(decision.acquired?'Raw '+verdict(decision.retained)+' and Byte '+verdict(decision.byte_pass)+' the survival criteria. ':
 'Without acquisition the survival comparison is inconclusive. ')+
 'Both formats needed to keep at least 107 of the original 118 Raw panels. Byte kept '+byte.Raw0.panels+' of these and needed to keep 90% of its own starting wins ('+frac(byte.Byte0.panels,old.Byte0.panels)+').'
$('rollback').textContent='Reloading the original adapter reproduced the original Raw and Byte decisions. A saved adapter needs '+
 fmt(permanent)+' bytes including normalization. Using it for old records would require choosing the correct version.'
function table(id,label,headers,rows){
 $(id).innerHTML='<table aria-label="'+label+'"><thead><tr>'+join(headers,v=>'<th scope="col">'+v+'</th>')+
  '</tr></thead><tbody>'+join(rows,([k,...vals])=>'<tr><th scope="row">'+k+'</th>'+join(vals,x=>'<td>'+fmt(x)+'</td>')+'</tr>')+'</tbody></table>'
}
function select(t){
 step=t
 for(const b of $('chart').querySelectorAll('button'))b.setAttribute('aria-pressed',+b.dataset.step===step)
 const max=unit==='panels'?128:1024
 $('cards').innerHTML=join(main,k=>{
  const c=cells[k],v=c['Raw'+step],kept=v.Raw0[unit],start=c.Raw0[unit]
  return '<article><h3>'+labels[k]+' · Step '+fmt(step)+'</h3><strong>'+fmt(v[unit])+'</strong> / '+fmt(max)+' '+unit+
   ' correct<p>Kept '+fmt(kept)+' of '+fmt(start)+' initial wins · Lost '+fmt(start-kept)+' · Gained '+fmt(v[unit]-kept)+'</p></article>'
 })
 $('breakdown').textContent='Whose name came back at step '+fmt(step)+'?'
 table('roles','Individual responses',['Raw','Before','After','Both','Wrong cast','Same cast, wrong','Other','Ties'],main.map(k=>{
   const s=cells[k]['Raw'+step],wrong=k==='old'?s.new_names:s.old_names
   return [labels[k],...s.role,s.role_pairs,wrong,s.old_names+s.new_names-wrong-s.rows,s.other,s.ties]
 }))
}
function draw(){
 const max=unit==='panels'?128:1024
 const bar=(key,value)=>'<i class="'+key+'" style="height:'+100*value/max+'%"></i>'
 for(const k of ['panels','rows'])$(k).setAttribute('aria-pressed',k===unit)
 $('chart').innerHTML='<div id="axis">'+join([4,3,2,1,0],i=>'<b>'+fmt(i*max/4)+'</b>')+'</div>'+join(steps,t=>{
   const a=old['Raw'+t],kept=a.Raw0[unit],b=fresh['Raw'+t][unit]
   const title='Step '+fmt(t)+' · Old '+a[unit]+' ('+kept+' kept) · New '+b
   return '<button data-step="'+t+'" title="'+title+'" aria-label="'+title+'"><div class="bars"><div class="bar">'+
    bar('kept',kept)+bar('gain',a[unit]-kept)+'</div><div class="bar">'+bar('fresh',b)+'</div></div><span>'+fmt(t)+'</span></button>'
 })
 table('history','Raw checkpoint results',['Step','Old total','Old kept','Old lost','Old gained','New total','New kept','New gained'],steps.map(t=>{
  const a=old['Raw'+t],b=fresh['Raw'+t],k=a.Raw0[unit],j=b.Raw0[unit]
  return [fmt(t),a[unit],k,old.Raw0[unit]-k,a[unit]-k,b[unit],j,b[unit]-j]
 }))
 table('cross','Four groups',['Group','Text','Raw start','Raw end','Kept','Lost','Gained'],Object.keys(labels).map(k=>{
   const c=cells[k],a=c.Raw4096,t=a.Raw0[unit]
   return [labels[k],c.Text[unit],c.Raw0[unit],a[unit],t,c.Raw0[unit]-t,a[unit]-t]
 }))
 $('unitNote').textContent='Counts out of '+fmt(max)+(unit==='panels'?' complete panels':' answers')+
  ' per group. Kept, lost and gained compare step 4,096 with step 0 on Raw. Text gives Qwen the original sentence.'
 table('byte','Compressed records',['Group','Raw start','Raw end','Byte start','Byte end','Kept vs Byte start','Kept vs Raw start'],
  main.map(k=>{const c=cells[k],v=c.Byte4096
   return [labels[k],c.Raw0[unit],c.Raw4096[unit],c.Byte0[unit],v[unit],v.Byte0[unit],v.Raw0[unit]]}))
 select(step)
}
for(const k of ['panels','rows'])$(k).onclick=()=>{unit=k;draw()}
$('chart').onclick=e=>{const b=e.target.closest('button');if(b)select(+b.dataset.step)}
draw()
</script></html>"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python page.py OUT")
    out = Path(sys.argv[1])
    raw = json.dumps(load(out), separators=(",", ":"), allow_nan=False)
    (out / "index.html").write_text(HTML.replace("DATA", raw.replace("<", r"\u003c")), encoding="utf-8")
