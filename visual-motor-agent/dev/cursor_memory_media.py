"""Task 00501. Explore the saved cursor histories and the slots that reconstructed them."""
import json

import numpy as np

from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_media import png
from cursortemp_media import video
import cursor_memory as study
from priming_audit import require

NAMES = ("Source", *study.ARMS)
WORDS = ("Up", "Down", "Left", "Right", "Click", "Tie")
MINT, AMBER, BLUE, ERROR, GRID = "#66e8c1", "#fbc677", "#8cbffd", "#ff9b92", "#394b59"


def collect(out):
    summary = json.loads((out / "verified.json").read_text())
    require(summary == json.loads((out / "summary.json").read_text()), "Verify the recorded scores first")
    data = study.read_arrays(out / "source.npz")
    cases = list(study.EXAMPLES)
    original = data["frames"][cases, :, 8:64]
    frames = dict(Source=np.repeat(original[:, :, None], 2, axis=2))
    traces = dict(Source=np.repeat(study.truth(data)[cases, :, None], 2, axis=2))
    maps = {}
    for arm, slots in study.ARMS.items():
        row = study.read_arrays(out / (arm + ".npz"))
        path = out / (arm + ".bin")
        meta = json.loads((out / (arm + ".json")).read_text())
        require(study.digest(path) == meta["record_sha256"], "Changed memory packet")
        maps[arm] = study.restore(path, slots)[0][cases]
        frames[arm] = row["clips"]
        traces[arm] = row["readings"][cases]
    for name in NAMES:
        np.testing.assert_array_equal(study.read_frames(frames[name]), traces[name])
    return dict(frame=frames, trace=traces, maps=maps, scores=summary["results"])


def status(source, seen):
    if np.array_equal(source, seen):
        return "Exact"
    if seen[3] != source[3]:
        return "Lamp + board" if (seen[:3] != source[:3]).any() else "Lamp"
    return "Board"


def event(rows, i, order, align, time):
    pair = time // 2
    x, y = rows["trace"]["Source"][i, order, align, 2*pair:2*pair+2]
    return "Idle click" if x[3] == 4 else "Wall contact" if x[0] == y[0] else "Legal move"


def scene(rows, i, order, align, t):
    p = sheet((1280, 720))
    maze = study.EXAMPLES[i]
    q = (t + (4, 7)[align]) // 4
    stamp = event(rows, i, order, align, t)
    key = i, order, align, t
    src = rows["trace"]["Source"][key]
    p.text(25, 34, "VM 00486    /    CURSOR MEMORY", 16, MINT, True)
    layout = "Spread" if maze % 2 else "Crowded"
    clock = f"Maze {maze+1}    ·    {layout}    ·    {study.ALIGN[align].title()}    ·    Frame {t+1} / 56"
    p.text(1255, 34, clock, 17, NOTE, True, "rm")
    title = f"{stamp}    ·    {WORDS[src[3]]}    ·    " + ("Result" if t % 2 else "Command")
    p.text(25, 81, title, 28, TEXT, True)
    p.text(1255, 81, "Wall first" if order else "Move first", 20, AMBER, True, "rm")
    for j, arm in enumerate(NAMES):
        x = 20 + j*180
        answer = rows["trace"][arm][key]
        match = status(src, answer)
        edge = BLUE if not j else MINT if match == "Exact" else ERROR
        p.text(x+80, 136, arm, 19, TEXT, True, "mm")
        p.box(x-2, 159, 163, 163, edge)
        p.tile(x, 161, 160, rows["frame"][arm][key])
        p.text(x+80, 348, WORDS[answer[3]], 19, TEXT, True, "mm")
        caption = "Observation" if not j else "Exact" if match == "Exact" else match + " error"
        p.text(x+80, 377, caption, 16, edge, True, "mm")
    p.box(24, 407, 1232, 1, GRID)
    p.text(25, 437, "Six stored grids per reader", 20, TEXT, True)
    p.text(1255, 437, "Mint = retained alone     ·     Amber border = current group", 16, NOTE, False, "rm")
    for j, name in enumerate(("Time", "Random", "Fixed", "Adaptive")):
        y = 469 + j*43
        p.text(25, y+14, name, 17, TEXT, True)
        ids = rows["maps"][name][i, order, align]
        for k, ix in enumerate(ids):
            x = 180 + 66*k + 20*(k//8)
            exact = (ids == ix).sum() == 1
            if k == q:
                p.box(x-3, y-3, 62, 34, AMBER, 6)
            p.box(x, y, 56, 28, MINT if exact else GRID, 4)
            p.text(x+28, y+14, str(int(ix)+1), 16, "#14242b" if exact else TEXT, True, "mm")
    p.text(25, 661, "The number shows which memory slot supplies each four-frame group. Repeated numbers share a mean.", 17, TEXT)
    p.text(25, 692, "The top lamps show Up, Down, Left, Right and Click. Every method reads the same observed history.", 16, NOTE)
    return p


def chart(rows):
    p = sheet((960, 605))
    p.text(28, 28, "VM 00486    /    CURSOR MEMORY", 15, MINT, True)
    p.text(28, 77, "Which memories preserve both event orders?", 27, TEXT, True)
    p.text(28, 117, "One point requires all 56 frames correct in both orders and both temporal alignments.", 16, NOTE)
    p.text(28, 168, "Reader", 16, TEXT, True)
    p.text(156, 168, "Slots", 16, TEXT, True)
    for j, group in enumerate(("Crowded", "Spread")):
        p.text(258+346*j, 168, group + "   /   144 mazes", 16, TEXT, True)
    for k, (arm, slots) in enumerate(study.ARMS.items()):
        y = 214 + 48*k
        p.text(28, y, arm, 17, TEXT, True)
        p.text(181, y, str(slots), 17, NOTE, False, "mm")
        for j, group in enumerate(study.LAYOUTS):
            x = 258+346*j
            n, total = rows["scores"][arm][group]["complete"]
            p.box(x, y-8, 231, 16, GRID, 4)
            color = (MINT, BLUE)[j]
            if n:
                p.box(x, y-8, round(231*n/total), 16, color, 4)
            p.text(x+294, y, str(n), 18, TEXT, True, "rm")
    p.box(28, 496, 904, 1, GRID)
    p.text(28, 535, "Crowded puts both bursts in one half. Spread puts one burst in each half.", 17, TEXT)
    p.text(28, 572, "The score tests a stored observation. It measures neither prediction nor navigation.", 16, NOTE)
    return p


def atlas(frames):
    return png(frames.reshape(4, 14, 64, 64).transpose(0, 2, 1, 3).reshape(256, 896))


def dashboard(rows):
    examples = []
    for i, maze in enumerate(study.EXAMPLES):
        for order in range(2):
            for align in range(2):
                key = (i, order, align)
                gold = rows["trace"]["Source"][key]
                arms = []
                for arm in NAMES:
                    seen = rows["trace"][arm][key]
                    ix = [] if arm == "Source" else rows["maps"][arm][key].tolist()
                    arms.append(dict(name=arm, atlas=atlas(rows["frame"][arm][key]), slots=ix,
                                     command=[WORDS[a] for a in seen[:, 3]],
                                     status=[status(x, y) for x, y in zip(gold, seen, strict=True)]))
                examples.append(dict(maze=maze+1, order=order, align=align, arms=arms,
                                     event=[event(rows, i, order, align, t) for t in range(56)]))
    data = dict(cases=[i+1 for i in study.EXAMPLES], examples=examples, scores=rows["scores"])
    return HTML.replace("DATA_HERE", json.dumps(data, allow_nan=False, separators=(",", ":")))


def render(out):
    rows = collect(out)
    (out / "videos").mkdir(exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    save_chart(chart(rows).image, out / "images/accuracy.png")
    (out / "comparison.html").write_text(dashboard(rows))
    # Keep the same mazes and time intervals across all readers, including failures.
    sequence = ((0, 0, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 1))
    video(out, ((scene(rows, i, o, a, t), 7 if t in (0, 55) else
                 2 if event(rows, i, o, a, t) == "Idle click" else 6)
                for i, o, a in sequence for t in range(56)))


HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Two events in a quiet maze · Cursor memory</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10151c;color:#f1f5f8;font:16px/1.48 system-ui,sans-serif}
main{max-width:1340px;margin:auto;padding:clamp(14px,3vw,46px)}h1,h2,p{margin:0 0 12px}
h1{font-size:clamp(28px,4vw,46px);line-height:1.13;letter-spacing:-.03em}h2{font-size:22px}
p{color:#c4d0db;max-width:85ch}.eyebrow{color:#66e8c1;font-size:13px;letter-spacing:.12em;font-weight:750}
button,select{background:#23303e;color:inherit;padding:8px 12px;border:1px solid #4f657a;border-radius:7px;
font:inherit;cursor:pointer;max-width:100%}select:hover,button:hover{background:#374b60}
button:focus-visible,select:focus-visible,input:focus-visible{outline:2px solid #fbc677;outline-offset:2px}
.controls{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin:17px 0}strong{color:white}
.panel{padding:clamp(10px,2vw,25px);background:#182330;border:1px solid #2c4054;border-radius:14px;margin:22px 0}
#status{font-size:18px;font-weight:700;color:#fbc677}input{accent-color:#66e8c1;flex:1;min-width:100px}
#boards{display:grid;grid-template-columns:repeat(7,1fr);gap:10px}
article{text-align:center;min-width:0;padding:7px;border-radius:9px;background:#111b26}
.tile{margin:8px 0;aspect-ratio:1;background-size:1400% 400%;image-rendering:pixelated;border-radius:2px}
.read{font-size:14px;line-height:1.4;min-height:2.8em;color:#66e8c1}.bad{color:#ff9b92}
#maps{margin:15px 0}.row{display:grid;align-items:center;grid-template-columns:90px repeat(16,1fr);gap:4px;
padding:6px 0}.row span{font-size:14px;font-weight:650}.box{text-align:center;color:#c9d4dd;font-weight:650;
background:#354758;border-radius:4px;font-size:14px;padding:3px 0}.box.single{background:#66e8c1;color:#15262c}
.box:nth-child(9){margin-right:5px}.box.current{outline:2px solid #fbc677;outline-offset:1px}
table{width:100%;border-collapse:collapse;max-width:750px}th,td{padding:7px;text-align:right;border-bottom:1px solid #344354}
th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#bdcbd8}.note{font-size:14px}
@media(max-width:950px){#boards{grid-template-columns:repeat(4,1fr)}}
@media(max-width:620px){#boards{grid-template-columns:repeat(2,1fr)}.row{grid-template-columns:repeat(16,1fr);gap:3px}
.row span{grid-column:1/-1}.box{font-size:12px}.box:nth-child(9){margin-right:0}th,td{padding:5px 2px;font-size:13px}}
</style>
<main>
<p class="eyebrow">VISUAL MOTOR &nbsp; / &nbsp; 00486</p>
<h1>Two events in a quiet maze</h1>
<p>The cursor moves out and back, and pushes twice against a wall. The other commands are missed
clicks. Reverse the order or shift the four-frame groups to see which stored observations survive.</p>
<section class="panel">
<div class="controls">
<select aria-label="Maze" id="maze"></select>
<select aria-label="Event order" id="order"><option value="0">Move first</option><option value="1">Wall first</option></select>
<select aria-label="Temporal packing" id="pack"><option value="1">Shifted</option><option value="0">Aligned</option></select>
<button id="first">First event</button><button id="next">Second event</button></div>
<div id="status" aria-live="polite"></div>
<div class="controls"><button id="prev" aria-label="Previous frame">←</button><button id="play">Play</button>
<input id="time" aria-label="Frame" type="range" min="0" max="55" value="0">
<button id="step" aria-label="Next frame">→</button></div>
<div id="boards"></div>
<p class="note" style="margin-top:15px">Lamps from left to right show Up, Down, Left, Right and Click.
Exact requires the correct command and all 36 tiles. The same command stays lit for two frames.</p>
</section>
<h2>Where each reader spends its six slots</h2>
<p>Each row spans 16 groups of four frames. A number identifies the stored slot used at that time.
Mint marks a group stored alone. Repeated indices share an average. The amber border follows the current frame.</p>
<div id="maps"></div>
<p class="note">Time averages groups in spans of 3, 3 and 2 per half. Random retains two random groups per half.
Fixed retains the two farthest from each half’s mean. Adaptive lets all groups compete for four places.
All three keep one remainder mean per half. Full retains all 16 groups and Mean uses one mean per half.</p>
<section class="panel"><h2>Exact histories out of 144 mazes per column</h2>
<table><thead><tr><th>Reader</th><th>Slots</th><th>Crowded</th><th>Spread</th></tr></thead><tbody id="scores"></tbody></table>
<p class="note" style="margin-top:14px">One point requires both orders in both packings and all 56 frames.
Crowded puts both events in one half. Spread puts one in each half. Each slot holds 1,024 FP32 numbers.
Each reader also stores 16 index bytes. The example mazes are the first two in each distance band.</p></section>
</main>
<script>
const data=DATA_HERE;
const $=k=>document.getElementById(k);
let example, timer=null, events=[];
data.cases.forEach((n,i)=>$('maze').add(new Option('Maze '+n+' · '+(n%2?'Crowded':'Spread'),i)));
for(const [name,s] of Object.entries(data.scores)){
 const slots=name==='Full'?16:name==='Mean'?2:6;
 $('scores').insertAdjacentHTML('beforeend','<tr><td>'+name+'</td><td>'+slots+'</td><td>'+s.crowded.complete[0]+'</td><td>'+s.spread.complete[0]+'</td></tr>');
}
function display(){
 const t=+$('time').value,q=Math.floor((t+(example.align?7:4))/4);
 $('status').textContent='Frame '+(t+1)+' / 56 · '+example.event[t]+' · '+(t%2?'Result':'Command');
 example.arms.forEach((a,i)=>{
  const tile=$('tile'+i),lab=$('lab'+i),status=i?a.status[t]:'Original';
  tile.style.backgroundPosition=((t%14)*100/13)+'% '+(Math.floor(t/14)*100/3)+'%';
  tile.setAttribute('aria-label',a.name+' '+a.command[t]+' '+status);
  lab.className='read'+(i&&status!=='Exact'?' bad':'');
  lab.innerHTML=a.command[t]+'<br>'+status;
 });
 document.querySelectorAll('.row .box').forEach(x=>x.classList.toggle('current',+x.dataset.index===q));
}
function show(){
 const idx=+$('maze').value*4 + +$('order').value*2 + +$('pack').value;
 example=data.examples[idx];
 $('boards').innerHTML=''; $('maps').innerHTML='';
 example.arms.forEach((a,i)=>{
  $('boards').insertAdjacentHTML('beforeend','<article><strong>'+a.name+'</strong><div class="tile" role="img" id="tile'+i+'"></div><div class="read" id="lab'+i+'"></div></article>');
  $('tile'+i).style.backgroundImage='url(data:image/png;base64,'+a.atlas+')';
  if(i<3)return;
  let cells=a.slots.map((s,j)=>'<div data-index="'+j+'" class="box'+(a.slots.filter(k=>k===s).length===1?' single':'')+'">'+(s+1)+'</div>');
  $('maps').insertAdjacentHTML('beforeend','<div class="row"><span>'+a.name+'</span>'+cells.join('')+'</div>');
 });
 events=example.event.map((v,j)=>v!=='Idle click'&&(j===0||example.event[j-1]==='Idle click')?j:-1).filter(j=>j>=0);
 jump(events[0]+1);
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play';}
function jump(t){stop();$('time').value=(t+56)%56;display();}
for(const id of ['maze','order','pack'])$(id).onchange=show;
$('first').onclick=()=>jump(events[0]+1);
$('next').onclick=()=>jump(events[1]+1);
$('prev').onclick=()=>jump(+$('time').value-1);
$('step').onclick=()=>jump(+$('time').value+1);
$('time').oninput=()=>jump(+$('time').value);
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';
timer=setInterval(()=>{$('time').value=(+$('time').value+1)%56;display();},260);};
show();
</script></html>"""


if __name__ == "__main__":
    args = study.arguments(None)
    render(args.out)
