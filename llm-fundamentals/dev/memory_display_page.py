"""Inspect a reader's response to the same stored roles shown four ways."""
import json
from pathlib import Path
import sys

from memory_display_text import ARMS, KINDS, extract, metrics


def page(src, out, path):
    def rows(p):
        return [json.loads(s) for s in (p/"run/rows.jsonl").read_text().splitlines()]
    cases, responses = rows(src), rows(out)
    stats = metrics(cases,responses)
    assert stats == json.loads((out/"run/scores.json").read_text())
    sample = []
    for c,a in zip(cases,responses,strict=True):
        sample.append([c["activity"],c["item"],c["kind"],c["gold"],c["question"],
             [[extract(c,k).split("\n",1)[1].rsplit("\n",1)[0],a[k]["answer"]] for k in ARMS]])
    data = json.dumps([stats["cells"],list(ARMS),list(KINDS),sample],ensure_ascii=False,separators=(",",":"))
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(HTML.replace("%%DATA%%",data.replace("<","\\u003c")))
    print(path, path.stat().st_size, "bytes")


HTML = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F605 · What did the reader see?</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f6f2;color:#142c39;font:16px/1.5 system-ui}
main{margin:auto;width:min(1110px,94%);padding:36px 0}h1,h2{font:normal 37px Georgia;margin:.3em 0}
h2{font-size:25px}p{margin:.4em 0 1em}section,article{background:white;border:1px solid #d5dedc;border-radius:12px;padding:18px;margin-bottom:15px}
.k{font:600 13px monospace;letter-spacing:.08em;color:#14675a}button,select,input{border:1px solid #a9c1bc;color:inherit;background:white;padding:10px;border-radius:7px;font:inherit}
button{cursor:pointer;background:#122f40;color:white}input{width:104px}nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center}
.row{display:grid;grid-template-columns:100px repeat(3,1fr);gap:6px;align-items:center;padding:4px 0}
.cell{position:relative;padding:.35em;background:#f0f3f1;text-align:center;font-weight:500}
.bar{position:absolute;top:0;left:0;height:100%;background:#d3ece4}b{position:relative}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:14px}pre{white-space:pre-wrap;font:15px/1.55 ui-monospace,monospace;overflow-wrap:anywhere}
small{color:#526877}a{color:#14675a}article{margin:0;min-width:0}strong{display:inline-block;background:#e3f3ee;color:#126350;padding:4px 12px;border-radius:6px}
strong.bad{background:#fff0e9;color:#ad400f}strong.alt{color:#64499a;background:#f1eafa}
@media(max-width:670px){main{padding-top:18px}.grid{grid-template-columns:auto}h1{font-size:30px}section{padding:10px}
.row{grid-template-columns:65px repeat(3,1fr);font-size:12px;gap:3px}.cell{padding:.3em 0}button,select,input{font-size:14px}}
</style>
<main>
<div class=k>F605 &nbsp; / &nbsp; CONTINUOUS MEMORY</div>
<h1>What did the reader see?</h1>
<p>Keep the question and retrieved records fixed. Give the same reader a sentence or two labeled lines. Check whether it follows the names when their positions change.</p>
<section><div class=row><b>Question</b><b>Sentence</b><b>Labels</b><b>Reversed</b></div><div id=counts></div>
<small>Each row shows correct responses out of 512. A city record gives away the city. Missing and conflicting cases require Unknown.</small></section>
<section><nav><label>Case <input id=idx type=number min=1></label><select id=kind aria-label="Question type"></select><button id=prev>Previous</button><button id=next>Next</button><button id=diff>Order changes answer</button><button id=error>Labels fail</button></nav>
<h2 id=q></h2><p id=truth></p>
<small>Each call starts with “Use only the following evidence. Reply with just the name or city. Reply Unknown if necessary evidence is missing, unreadable or conflicting.”</small>
</section>
<div class=grid id=cards></div>
<p><small>Reversing lines keeps both facts intact. Swapping values changes the facts and can break the chain. The purple answer is a diagnostic and is never marked against the original reference. Ties count as failures.</small></p>
<a href="choices.html">View the request policy</a> · <a href="transfers.html">View the journal</a>
</main><script>
const [cells,arms,kinds,rows]=%%DATA%%, el=id=>document.getElementById(id);
el("idx").max=rows.length;
for (const k of kinds) {
  el("kind").add(new Option(k,k));
  const r=document.createElement("div");r.className="row";r.append(k);
  for(const a of arms.slice(0,3)){
    const x=cells[a+"-"+k],c=document.createElement("div");c.className="cell";
    c.innerHTML='<div class="bar" style="width:'+100*x.right/x.n+'%"></div><b>'+x.right+' / '+x.n+'</b>';
    r.append(c)
  }
  el("counts").append(r)
}
let active=0;
function render(i){
  active=i; const [d,item,k,truth,q,variants]=rows[i];
  el('idx').value=i+1;el("kind").value=k;el("q").textContent=q;
  el('truth').textContent=d+' · '+item+' · Reference answer '+truth;
  el("cards").replaceChildren();
  variants.forEach(([s,answer],n)=>{
    const card=document.createElement("article"),title=document.createElement("div"),text=document.createElement("pre"),output=document.createElement("strong");
    title.className="k";title.textContent=["SENTENCE","LABELED FIELDS","REVERSED LINES","SWAPPED VALUES"][n];
    text.textContent=s;output.textContent="Reader → "+(answer||"tie");
    output.className=n===3?"alt":answer===truth?"":"bad";
    card.append(title,text,output); el("cards").append(card)
  })
}
function seek(pred,step=1){
 for(let offset=1;offset<=rows.length;offset++){
  const i=(active+rows.length+step*offset)%rows.length;
  if(pred(rows[i]))return render(i)
 }
}
el("prev").onclick=()=>seek(()=>true,-1);el("next").onclick=()=>seek(()=>true);
el("kind").onchange=()=>seek(r=>r[2]===el("kind").value);
el("idx").onchange=()=>render(Math.max(0,Math.min(rows.length-1,Math.trunc(+el("idx").value)-1)));
el("diff").onclick=()=>seek(r=>r[5][1][1]!==r[5][2][1]);
el("error").onclick=()=>seek(r=>r[5][1][1]!==r[3]);
render(2);
</script></html>"""


if __name__ == "__main__":
    page(*map(Path,sys.argv[1:]))
