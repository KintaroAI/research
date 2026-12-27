"""Self-contained viewer. Replays saved forecasts and the first-call intervention."""
import json


def render(rows):
    examples = []
    for d in rows:
        for name, probes in (("base", ("BAC", "AAC")), ("extended", ("MAC", "AMC"))):
            if not d.get(name, {}).get("tests"):
                continue
            stage = d[name]
            for route in probes:
                test = stage["tests"][route]
                examples.append(dict(seed=d["seed"], route=route, symbols=test["query"],
                                     blocks=test["blocks"], scores=test["scores"],
                                     answer=test["answers"], tiles=stage["tiles"],
                                     skills=d["skills"], buttons=d["buttons"],
                                     nearest=test["nearest"]))
    return PAGE.replace("__DATA__", json.dumps(examples, separators=(",", ":")))


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Frozen tiles · Column 33</title>
<style>
*{box-sizing:border-box}
body{margin:auto;padding:clamp(14px,4vw,55px);max-width:1140px;background:#f4f2ee;color:#1e302f;font:17px/1.45 system-ui,sans-serif}
h1{font-size:clamp(27px,4vw,49px);line-height:1.15;letter-spacing:-.035em;margin:10px 0}
h2{font-size:18px;margin:0 0 12px}p{max-width:76ch}
small{font-weight:700;letter-spacing:.1em;color:#466962}
input,select,button{font:inherit;accent-color:#10796e}
select,button{border:1px solid #adbcb7;border-radius:7px;background:white;color:inherit;padding:7px 12px;cursor:pointer}
button:hover{background:#e4f4f1}
.controls,.trace,.scores{display:flex;flex-wrap:wrap;gap:16px;align-items:center}
.controls{margin:24px 0}.trace{gap:10px;align-items:stretch}.trace>div{flex:1 1 134px;max-width:225px}
.card{background:white;border:1px solid #d4dcd8;border-radius:14px;padding:18px;margin:14px 0}
.scores>div{flex:1;min-width:125px}.scores strong{font-size:26px;display:block}
.grid{display:grid;grid-template-columns:repeat(6,1fr);gap:2px;margin-top:8px}
.grid i{display:block;aspect-ratio:1;background:#edf0ec;border-radius:3px}
.grid i.b{background:#9faeab}.grid i.m{background:#eb7739;border-radius:50%}
.trace b{display:block;font-size:15px}.note{font-size:15px;color:#405954}
#out{color:#126a60;font-weight:600}#out.bad{color:#9e2f13}
[hidden]{display:none}
</style>
<small>COLUMN 33 &nbsp; / &nbsp; FROZEN SKILLS</small>
<h1>What happens if we replace a tile?</h1>
<p>Follow the orange mark. A turns the tile clockwise. B mirrors it left to right.
C names the position with a button. M calls A then B as a single frozen pair.
The selector sees a string of symbols and learned the connections from success on earlier strings.</p>
<main id="app">
<div class="controls">
<label>Test <select id="probe"></select></label>
<button id="prev" aria-label="Previous tile">←</button>
<label>Tile <input type="range" id="tile" min="1" max="192" value="1"></label>
<output id="number">1</output>
<button id="next" aria-label="Next tile">→</button>
</div>
<div class="card">
<h2 id="path"></h2>
<div class="trace" id="trace"></div>
<p><label><input type="checkbox" id="swap"> Replace the first result with another tile’s result</label></p>
<div class="trace" id="donor" hidden></div>
<p id="out" aria-live="polite"></p>
<div class="note">Positions count from the top left, starting at row 1 and column 1.
The last step maps the position to a button by a hidden permutation.</div>
</div>
<div class="card">
<h2>All 192 tiles for this route and seed</h2>
<div id="scores" class="scores"></div>
<p class="note" id="compare"></p>
</div>
</main>
<script>
const cases=__DATA__, el=id=>document.getElementById(id);
function execute(d,block,x) {
 for (const op of block) {
   const f=x+[...x].map(s=>s==="2"?"1":"0").join("");
   x=d.skills[op].map(j=>f[j]).join("");
 }
 return x;
}
function grid(x,label) {
 const i=x.indexOf("2");
 return '<div><b>'+label+'</b>Row '+(Math.floor(i/6)+1)+' · Col '+(i%6+1)+
   '<div class="grid">'+[...x].map(s=>'<i class="'+["","b","m"][Number(s)]+'"></i>').join("")+'</div></div>';
}
function refresh(){
 const d=cases[el('probe').selectedIndex], i=+el('tile').value-1, j=(i+1)%192;
 const changed=el('swap').checked;
 el('number').textContent=(i+1)+' / 192';
 el('path').textContent='Input '+d.symbols+'   →   '+d.blocks.join(' → ');
 let x=d.tiles[i], html=grid(x,"Original"), y=execute(d,d.blocks[0],d.tiles[j]);
 el('donor').hidden=!changed;
 el('donor').innerHTML=grid(d.tiles[j],"Donor input")+grid(y,"Donor result");
 for (let k=0;k<d.blocks.length-1;k++) {
   x=execute(d,d.blocks[k],x);
   html+=grid(x,"After "+d.blocks[k]);
   if (k===0 && changed) {x=y;html+=grid(x,"Replaced result");}
 }
 el('trace').innerHTML=html;
 const target=d.buttons[x.indexOf("2")], original=d.answer[i][0].indexOf("1");
 const actual=d.answer[i][changed?3:0].indexOf("1");
 el('out').textContent=(changed?'Original button '+(original+1)+'. After replacement, ':'')+
   'C chose button '+(actual+1)+'. The displayed mark calls for button '+(target+1)+'.';
 el('out').className=target===actual?"":"bad";
 el('scores').innerHTML=[["learned","Selector"],["direct","Whole strings"],["shuffled","Shuffled links"],
  ["follow","Followed donor"]].map(([key,label])=>'<div>'+label+'<strong>'+d.scores[key]+' / 192</strong></div>').join("");
 el('compare').textContent='The direct control votes among '+d.nearest.join(', ')+
 '. Shuffling swaps the two transforms on short routes or swaps the two frozen pairs on longer routes.';
}
if(cases.length){
 for (const d of cases) el("probe").add(new Option(d.route+" · Seed "+d.seed));
 for(const key of ["probe","tile","swap"]) el(key).oninput=refresh;
 for(const [name,k] of [["prev",-1],["next",1]]) el(name).onclick=()=>{
   el("tile").value=(+el("tile").value-1+k+192)%192+1;refresh();
 };
 refresh();
}else{el('app').textContent="The initial checks failed. See summary.json.";}
</script>
</html>"""
