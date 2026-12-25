"""Task 00450. Offline atlas of obstacle choices in practice and earlier autonomous play."""
import base64
import json

import numpy as np

from cursor_train import digest
from cursorgrow import START, END, PARENT
from ratecontrol_check import manifest, verified


def route(c, g):
    while c % 6 != g % 6:
        yield c
        c += 1 if c % 6 < g % 6 else -1
    while c != g:
        yield c
        c += 6 if c < g else -6


def pack(data):
    assert data.max() < 256 and data.min() >= 0
    return base64.b64encode(data.astype('uint8').tobytes()).decode()


def starts(fresh, hit):
    """Count the initial target of an episode and successors that received an action."""
    return fresh.astype(bool) | np.r_[False, hit[:-1]]


def exposures(out, parent):
    files = manifest(parent, PARENT)

    def src(key):
        return verified(parent, files, key)

    with np.load(out/"demos.npz", allow_pickle=False) as f:
        t, block = f["teach"], f["blocks"]
    with np.load(src("demos.npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(t[:START], f["teach"], strict=True)
        np.testing.assert_array_equal(block[:START], f["blocks"], strict=True)
    info = json.loads((out/"demos/Ramp/info.json").read_text())
    assert info["teach"] == digest(t) and info["blocks"] == digest(block)
    with np.load(src("arms/Ramp/stream.npz"), allow_pickle=False) as f:
        before, after, reset = f["before"], f["after"], f["reset"]
    with np.load(src("demos/Ramp/forecasts/500000.npz"), allow_pickle=False) as f:
        held = set(map(tuple, f["starts"][:180, :2]))
    # Compute the mask before splitting to avoid inventing a start at decision 500001.
    first = starts(t[:, 3], t[:, 1] != t[:, 2])
    demo = np.c_[t[:, :2], block[:, 0]]
    play = before[starts(reset, before[:, 1] != after[:, 1])]
    counts = np.zeros((3, 36, 36, 36), dtype=int)
    for i, rows in enumerate((demo[:START][first[:START]], demo[START:][first[START:]], play)):
        np.add.at(counts[i], tuple(rows.T), 1)
    eligible = np.zeros_like(counts, dtype=bool)
    paths = np.zeros_like(counts[0], dtype=bool)
    for c in range(36):
        for g in range(36):
            if c == g:
                continue
            path = tuple(route(c, g))
            paths[c, g, path[1:]] = True
            reserved = {g ^ 1, g + (6 if g//6 % 2 == 0 else -6)}
            demo_pair = not any((a, g) in held for a in path)
            for b in set(range(36)) - {c, g} - reserved:
                eligible[2, c, g, b] = True
                eligible[:2, c, g, b] = demo_pair and b not in path
    assert not counts[~eligible].any()
    assert len(held) == 180 and len(t) == END and len(before) == START
    assert eligible.sum(axis=(1, 2, 3)).tolist() == [20291, 20291, 40392]
    assert np.count_nonzero(counts, axis=(1, 2, 3)).tolist() == [20137, 20096, 25907]
    assert counts.sum(axis=(1, 2, 3)).tolist() == [113527, 113365, 71277]
    assert np.count_nonzero(counts[:2].sum(0)) == 20289
    assert (paths & eligible[2]).sum() == 3096 and counts[2][paths].sum() == 35801
    return json.dumps(dict(counts=pack(counts), held=[int(c*36+g) for c, g in sorted(held)]),
                      separators=(',', ':'))


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Which boards did Ramp see? · vm-00435</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#162d36;font:15px/1.48 system-ui,-apple-system,sans-serif;font-variant-numeric:tabular-nums}main{max-width:1010px;margin:auto;padding:26px 28px}h1,h2,p{margin:0}h1{font-size:clamp(26px,4vw,36px);line-height:1.18;letter-spacing:-1.2px;margin:4px 0 9px}h2{font-size:18px;letter-spacing:-.25px}small,.eyebrow{font-size:12px;font-weight:750;letter-spacing:.9px;text-transform:uppercase;color:#416352}p{color:#496069}button,select{font:inherit;cursor:pointer;outline-offset:3px;color:inherit}button:focus-visible,select:focus-visible{outline:3px solid #3778ce}button:hover,select:hover{border-color:#0b7c73}button,select{padding:7px 11px;border-radius:8px;background:#fff;border:1px solid #c8d6d4;font-weight:630}select{width:100%;margin-top:4px;min-height:40px}.phases,.controls,.columns,.facts{display:grid;gap:12px}.phases{grid-template-columns:repeat(4,1fr);margin:21px 0 14px}.phases button{text-align:left;padding:11px 15px;font-size:15px;line-height:1.35;border-radius:12px}.phases button[aria-pressed=true]{background:#133f48;color:white;border-color:#133f48}.phases span{display:block;font-size:13px;font-weight:470;opacity:.86;margin-top:3px}.columns{grid-template-columns:1.02fr 1fr;gap:16px;align-items:start}.panel{background:white;border-radius:15px;padding:18px;border:1px solid #d8e2e0}.controls{grid-template-columns:1fr 1fr 1.52fr;gap:10px}label{font-size:13px;font-weight:620}#board{display:grid;grid-template-columns:repeat(6,1fr);gap:5px;margin:17px 0 12px}.tile{position:relative;aspect-ratio:1;min-width:0;min-height:0;display:flex;align-items:center;justify-content:center;padding:10px 0 0;border:1px solid transparent;background:#f0f3f4;color:#445b67;font-size:19px;line-height:1;border-radius:8px}.tile b{font-size:11px;font-weight:540;position:absolute;top:5px;left:6px}.tile.chosen{outline:3px solid #173b67;outline-offset:0}.tile:hover{outline:2px solid #173b67;outline-offset:0}.tile:focus-visible{outline:3px solid #3778ce}.tile.route:after{content:"";position:absolute;top:4px;right:4px;width:7px;height:7px;border-radius:50%;background:#963873;border:1.5px solid white}.tile.fixed{background:#1b3151;color:white;opacity:1;cursor:default}.icon{display:inline-block;width:22px;height:22px;position:relative}.cross:before,.cross:after{content:"";position:absolute;background:currentColor;inset:0 43%}.cross:after{transform:rotate(90deg)}.ring{border:3px solid currentColor;border-radius:50%}.seen1{background:#cdf0e5;color:#104d49}.seen2{background:#7fd1bd;color:#103f3b}.seen3{background:#166e67;color:white}.seen4{background:#044948;color:white}.reserve{background:repeating-linear-gradient(135deg,#fff0cc,#fff0cc 5px,#f9e6b6 5px,#f9e6b6 8px);color:#815700}.excluded{background:#e2e7eb;color:#61717e}.key{display:flex;gap:5px 15px;flex-wrap:wrap;font-size:12px;color:#506572}.key span{display:flex;align-items:center;gap:5px}.key i{display:inline-block;width:13px;height:13px;border-radius:3px;border:1px solid #1232;font-style:normal}.key .dot{width:9px;height:9px;border-radius:50%;background:#963873}.key .ramp{width:37px;background:linear-gradient(90deg,#cdf0e5,#044948)}.key .empty{background:#f0f3f4}.hint{font-size:13px;margin-top:12px}.col{display:grid;gap:13px}.sectiontitle{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:10px}.tag{background:#e6f2ef;color:#0d655d;border-radius:99px;font-size:12px;font-weight:650;padding:4px 9px}.facts{grid-template-columns:1fr 1fr;gap:14px}.facts strong{display:block;font-size:24px;line-height:1.2;letter-spacing:-.5px}.facts span,.mini{font-size:13px;color:#496069}.facts{margin-bottom:10px}.detail{font-size:14px;min-height:42px}.bar{height:7px;background:#dbe6e7;border-radius:5px;overflow:hidden;margin:13px 0 6px}.bar b{display:block;background:#13877c;height:100%}#pairtext{font-size:13px;margin-bottom:13px}.samples{display:grid;grid-template-columns:1fr 1fr;gap:9px;margin:10px 0}.samples div{border-radius:8px;background:#f2f6f6;padding:8px 10px;font-size:13px;color:#45606b}.samples strong{display:block;color:#173e49;font-size:17px}#rule{font-size:14px}details{margin-top:15px;padding:11px 0;border-top:1px solid #d2dddb;font-size:13px}summary{font-weight:630;cursor:pointer}details p{margin:8px 0}footer{color:#546971;font-size:12px}#pairtext:empty{display:none}
@media(max-width:795px){main{max-width:550px;padding:19px 12px}.columns{grid-template-columns:1fr}.phases{gap:6px}.phases button{padding:9px 6px;font-size:13px;text-align:center}.phases span{font-size:11px}.panel{padding:14px}.controls{gap:6px}select{padding:5px 4px}#board{gap:4px}.tile{font-size:17px}.tile b{font-size:10px;top:4px;left:4px}.tile.route:after{height:5px;width:5px}.icon{width:17px;height:17px}.col{gap:12px}.key{gap:6px 11px}}@media(max-width:600px){.phases{grid-template-columns:1fr 1fr}}@media(max-width:380px){main{padding:14px 9px}.panel{padding:10px}.tile{font-size:15px}.tile b{font-size:9px}.phases button{font-size:12px;padding:9px 2px}.controls{grid-template-columns:1fr 1fr 1.35fr}.facts strong{font-size:21px}.sectiontitle{gap:6px}h2{font-size:16px}}
</style>
<main>
<div class="eyebrow">vm-00435 &nbsp; / &nbsp; Ramp &nbsp; · &nbsp; Training history</div>
<h1>Which boards did Ramp see?</h1>
<p>Each number counts how often a new target started with the obstacle in that square. The cursor and target stay fixed while you compare cells.</p>
<div class="phases" role="group" aria-label="Training phase">
<button data-phase="0">First 500k<span>Before growth</span></button>
<button data-phase="1" aria-pressed="true">Next 500k<span>After growth</span></button>
<button data-phase="2">Full million<span>Demonstrations</span></button>
<button data-phase="3">Autonomous<span>Earlier vm-00432</span></button></div>
<div class="columns">
<section class="panel">
<div class="controls">
<label>＋ Cursor<select id="cursor"></select></label><label>◯ Target<select id="goal"></select></label>
<label>Example<select id="preset"><option value="35,5,11">Vertical</option><option value="0,5,4">Horizontal</option><option value="0,11,7">Held pair</option><option value="0,18,6">Crossing</option><option value="custom" disabled>Custom</option></select></label>
</div>
<div id="board" role="group" aria-label="Select an obstacle location"></div>
<div class="key"><span><i class="ramp"></i>Seen</span><span><i class="empty"></i>0 Eligible, unseen</span><span><i class="reserve"></i>R Reserved</span><span><i class="excluded"></i>× Excluded</span><span><i class="dot"></i>Teacher route</span></div>
<p class="hint">Select any obstacle square to compare phases. Small numbers identify cells from 0 to 35.</p>
</section>
<div class="col" aria-live="polite">
<section class="panel">
<div class="sectiontitle"><h2 id="layouttitle"></h2><span class="tag" id="paircount"></span></div>
<p id="pairtext"></p>
<div class="sectiontitle"><h2 id="obstacle"></h2><span class="tag" id="where"></span></div>
<div class="samples"><div>First 500k<strong id="demos"></strong></div><div>Next 500k<strong id="later"></strong></div><div>Full million<strong id="both"></strong></div><div>Earlier play<strong id="play"></strong></div></div>
<p class="detail" id="reason"></p>
</section>
<section class="panel">
<div class="sectiontitle"><h2>All starting layouts</h2><span id="label" class="tag"></span></div>
<div class="facts"><div><strong id="attempts"></strong><span>Target starts</span></div><div><strong id="unique"></strong><span>Distinct layouts</span></div></div>
<div class="bar"><b id="fill"></b></div>
<p id="coverage" class="mini"></p>
<p id="rule" style="margin-top:13px"></p>
</section>
</div>
</div>
<details><summary>What counts as a layout, and how did sampling work?</summary>
<p>The 6 × 6 board allows 36 × 35 × 34 = <b>42,840</b> ordered starting layouts. The cursor, target and obstacle occupy distinct cells. Two neighbors per target, one horizontal and one vertical, are reserved for open tests. This excludes 2,448 layouts. A reserved neighbor can coincide with the cursor, which already rules out an obstacle there.</p>
<p>Demonstrations consist of two successive targets per episode. The teacher moves horizontally and then vertically. A set of 180 cursor–target pairs was withheld, and the teacher also excludes starts whose route crosses a withheld pair. This leaves 672 of 1,260 ordered pairs. The obstacle cannot block that route. No demonstration starts with a forced detour.</p>
<p>The autonomous tab shows the original six-block student in the separate vm-00432 experiment. It shares the first 500k demonstrations. That earlier play can draw any of the 1,260 cursor–target pairs. A hit keeps the cursor where it clicked. A timeout resets it to a random cell. The simulator first flips a fair coin for on-route or off-route, then samples a target and obstacle from that group. It excludes the previous obstacle cell at refresh. All 336 eligible straight-line detours occurred, while 144 stayed reserved. Board choice uses seeded random draws, so the same actions reproduce the same stream.</p>
<p>Each half contains 500,000 decisions. A target already in progress at the split counts only in the first half. Intermediate positions, outcome-only boards discarded at a reset, command lighting and repeated frames do not add starts. “Full million” counts each distinct layout once across the union and shows the sum of its starts.</p>
</details>
<footer>Source · vm-00435 Ramp &nbsp; / &nbsp; demonstrations and earlier vm-00432 play &nbsp; / &nbsp; offline viewer</footer>
</main>
<script>
"use strict";
const source=__SOURCE__;
const data=Uint8Array.from(atob(source.counts),c=>c.charCodeAt(0)),held=new Set(source.held);
const $=id=>document.getElementById(id),fmt=n=>n.toLocaleString("en-US");
const cells=Array.from({length:36},(_,i)=>i),size=36**3;
let phase=1,c=35,g=5,b=11;
function route(start,target){
 const path=[];
 while(start%6!==target%6){path.push(start); start+=start%6<target%6?1:-1}
 while(start!==target){path.push(start); start+=start<target?6:-6}
 return path
}
const counts=(i,p)=>p===2?data[i]+data[size+i]:data[(p===3?2:p)*size+i];
const totals=[0,1,2,3].map(p=>{
 let n=0,k=0;
 for(let i=0;i<size;i++){const f=counts(i,p);n+=f;k+=f>0}
 return [n,k,[20291,20291,20291,40392][p]]
});
function reserved(goal,square){
 return square===(goal^1)||square===goal+(Math.floor(goal/6)%2?-6:6)
}
function render(){
 for(const button of document.querySelectorAll("[data-phase]"))button.setAttribute("aria-pressed",+button.dataset.phase===phase);
 for(const [id,val,other] of [["cursor",c,g],["goal",g,c]]){
  $(id).value=String(val); for(const opt of $(id).options)opt.disabled=+opt.value===other
 }
 const path=route(c,g),crossing=path.find(i=>held.has(i*36+g)),blocked=crossing!==undefined;
 const index=i=>(c*36+g)*36+i,valid=i=>i!==c&&i!==g;
 const allowed=(i,p)=>valid(i)&&!reserved(g,i)&&(p===3||(!blocked&&!path.includes(i)));
 const count=(i,p=phase)=>counts(index(i),p);
 const state=(i,p=phase)=>reserved(g,i)?"Reserved":!allowed(i,p)?"Excluded":fmt(count(i,p))+(count(i,p)===1?" start":" starts");
 if(!valid(b))b=cells.find(i=>valid(i)&&path.includes(i))??cells.find(valid);
 const square=i=>$("board").children[i];
 for(const i of cells){
  const btn=square(i),n=count(i);
  const cls=!valid(i)?"fixed":reserved(g,i)?"reserve":!allowed(i,phase)?"excluded":n>11?"seen4":n>5?"seen3":n>1?"seen2":n?"seen1":"";
  const text=!valid(i)?'<span class="icon '+(i===c?"cross":"ring")+'"></span>':cls==="reserve"?"R":cls==="excluded"?"×":String(n);
  btn.className="tile "+cls+(i===b?" chosen":"")+(valid(i)&&path.includes(i)?" route":"");
  btn.innerHTML="<b>"+i+"</b>"+text;
  btn.disabled=!valid(i);btn.setAttribute("aria-pressed",i===b);
  btn.title="Cell "+i+" · "+(i===c?"Cursor":i===g?"Target":state(i)+(path.includes(i)?" · On teacher route":" · Off teacher route"));
  btn.setAttribute("aria-label",btn.title);
 }
 const all=cells.filter(i=>allowed(i,phase)),seen=all.filter(i=>count(i)),starts=seen.reduce((s,i)=>s+count(i),0);
 $("layouttitle").textContent="Cursor "+c+" → target "+g;
 $("paircount").textContent=fmt(starts)+(starts===1?" start":" starts");
 const pairRule=!blocked?"This pair is eligible in practice and in play.":crossing===c?"This pair was held out of demonstrations.":"The route crosses the held pair "+crossing+" → "+g+", so demonstrations exclude it.";
 $("pairtext").textContent=(all.length?seen.length+" of "+all.length+" eligible obstacle positions appeared. ":"")+pairRule;
 $("obstacle").textContent="Obstacle in cell "+b;
 $("where").textContent=path.includes(b)?"On route":"Off route";
 $("demos").textContent=state(b,0);$("later").textContent=state(b,1);$("both").textContent=state(b,2);$("play").textContent=state(b,3);
 let reason=reserved(g,b)?"This target and obstacle are reserved together. Neither practice nor play could draw them.":path.includes(b)?"This obstacle blocks the teacher’s route. Only autonomous play can draw this layout.":blocked?"This obstacle is off the route. The pair restriction still rules it out of demonstrations.":"Practice and play allow this obstacle here. A zero means it was eligible but never drawn.";
 if(!reserved(g,b)&&path.includes(b)&&(c%6===g%6||Math.floor(c/6)===Math.floor(g/6)))reason+=" A detour is required.";
 $("reason").textContent=reason;
 const [n,k,m]=totals[phase];
 $("label").textContent=["First 500k","Next 500k","Full million","Earlier play"][phase];
 $("attempts").textContent=fmt(n);$("unique").textContent=fmt(k);
 $("fill").style.width=100*k/m+"%";
 $("coverage").textContent=(100*k/m).toFixed(2)+"% of "+fmt(m)+" eligible layouts across the board.";
 $("rule").textContent=["The teacher avoids blocked routes. Only 672 of 1,260 cursor–target pairs qualify.","The second half adds 152 starting layouts. It continues the same random sequence and keeps the same exclusions.","Only two eligible starting layouts never appeared in one million decisions. The teacher never demonstrates a forced detour.","This separate six-block run used a different rule. Only 7.7% of eligible layouts block the usual route, yet the simulator sampled them on 50.2% of starts."][phase]
}
for(const i of cells){
 for(const id of ["cursor","goal"])$(id).add(new Option(String(i),String(i)));
 const btn=document.createElement("button");btn.onclick=()=>{b=i;$("preset").value="custom";render()};$("board").append(btn)
}
for(const id of ["cursor","goal"])$(id).onchange=()=>{c=+$("cursor").value;g=+$("goal").value;$("preset").value="custom";render()};
$("preset").onchange=()=>{[c,g,b]=$("preset").value.split(",").map(Number);render()};
for(const button of document.querySelectorAll("[data-phase]"))button.onclick=()=>{phase=+button.dataset.phase;render()};
render();
</script></html>'''


def render_layouts(out, parent):
    page = PAGE.replace("__SOURCE__", exposures(out, parent))
    (out/"layouts.html").write_text(page, encoding="utf-8")
