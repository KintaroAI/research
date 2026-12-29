"""Task 00503. Compare identical cursor events under three lighting schedules."""
import json

import numpy as np

import cursor_flash as study
import cursor_memory as memory
import cursor_memory_media as media
from boardvision_media import NOTE, TEXT, save_chart, sheet
from cursor_memory_media import AMBER, BLUE, ERROR, GRID, MINT, WORDS
from cursortemp_media import video
from priming_audit import require

NAMES = ("Source", "Full", *study.ARMS)
CAPTIONS = dict(Clean="No flashes", Single="One-frame flashes", Paired="Two-frame flashes")


def collect(out, source):
    study.admitted(out, source)
    summary = json.loads((out / "verified.json").read_text())
    require(summary == json.loads((out / "summary.json").read_text()), "Verify the scores before viewing")
    data = memory.read_arrays(source)
    cases = list(memory.EXAMPLES)
    traces = np.repeat(memory.truth(data)[cases, :, None], 2, axis=2)
    groups = {}
    for label, width in study.WIDTH.items():
        lit = study.illuminate(data["frames"], width)[cases, :, 8:64]
        rows = dict(frame=dict(Source=np.repeat(lit[:, :, None], 2, axis=2)), trace=dict(Source=traces),
                    maps={}, scores=summary["results"][label])
        for name in NAMES[1:]:
            folder = out / label
            path = folder / (name + ".bin")
            meta = json.loads((folder / (name + ".json")).read_text())
            require(memory.digest(path) == meta["record_sha256"], "Changed record")
            raw = np.memmap(path, "u1", "r", shape=(memory.N, 2, 2, meta["bytes"]))
            rows["maps"][name] = np.array(raw[cases, :, :, :16])
            archive = memory.read_arrays(folder / (name + ".npz"))
            rows["frame"][name], rows["trace"][name] = archive["clips"], archive["readings"][cases]
        np.testing.assert_array_equal(rows["frame"]["Source"], rows["frame"]["Full"])
        for name in NAMES:
            np.testing.assert_array_equal(memory.read_frames(rows["frame"][name]), rows["trace"][name])
        groups[label] = rows
    return groups


def chart(groups):
    p = sheet((960, 598))
    p.text(28, 30, "VM 00488    /    CURSOR FLASHES", 15, MINT, True)
    p.text(28, 77, "Which events survive a distracting light?", 27, TEXT, True)
    p.text(28, 114, "Each bar counts complete mazes out of 144 in both orders and both temporal alignments.", 16, NOTE)
    p.text(28, 181, "Reader", 16, TEXT, True)
    for k, name in enumerate(NAMES[1:]):
        p.text(28, 224 + 46*k, name, 17, TEXT, True)
    for j, label in enumerate(CAPTIONS):
        x = 153 + 263*j
        p.text(x, 156, CAPTIONS[label], 17, TEXT, True)
        for i, layout in enumerate(memory.LAYOUTS):
            left = x + 128*i
            color = (MINT, BLUE)[i]
            p.text(left, 184, layout.title(), 15, color, True)
            for k, name in enumerate(NAMES[1:]):
                good, total = groups[label]["scores"][name][layout]["complete"]
                y = 224 + 46*k
                p.box(left, y-7, 76, 14, GRID, 3)
                if good:
                    p.box(left, y-7, max(1, round(76*good/total)), 14, color, 3)
                p.text(left+114, y, str(good), 16, TEXT, True, "rm")
    p.box(28, 492, 904, 1, GRID)
    p.text(28, 526, "Full stores all 16 groups. Each other reader keeps four groups plus two averages.", 17, TEXT)
    p.text(28, 561, "The score checks every command and board. The light above the controls is irrelevant to the game.", 16, NOTE)
    return p


def illuminated(frame):
    return bool((frame[:4, 8:56] == 255).all())


def scene(rows, label, i, order, align, t):
    p = sheet((1280, 720))
    maze = memory.EXAMPLES[i]
    key = i, order, align, t
    q = (t + (4, 7)[align]) // 4
    src = rows["trace"]["Source"][key]
    p.text(25, 33, "VM 00488    /    CURSOR FLASHES", 16, MINT, True)
    layout = "Spread" if maze % 2 else "Crowded"
    stamp = f"Maze {maze+1}    ·    {layout}    ·    {memory.ALIGN[align].title()}    ·    Frame {t+1} / 56"
    p.text(1255, 33, stamp, 17, NOTE, True, "rm")
    phase = "Result" if t % 2 else "Command"
    title = f"{media.event(rows, *key)}    ·    {WORDS[src[3]]}    ·    {phase}"
    p.text(25, 80, title, 27, TEXT, True)
    flash = "    ·    Flash on" if illuminated(rows["frame"]["Source"][key]) else ""
    ordering = "Wall first" if order else "Move first"
    p.text(1255, 80, ordering + "    ·    " + CAPTIONS[label] + flash, 19, AMBER, True, "rm")
    for j, name in enumerate(NAMES):
        x = 20 + j*180
        answer = rows["trace"][name][key]
        status = media.status(src, answer)
        edge = BLUE if not j else MINT if status == "Exact" else ERROR
        p.text(x+80, 129, name, 19, TEXT, True, "mm")
        p.box(x-2, 148, 164, 164, edge)
        p.tile(x, 150, 160, rows["frame"][name][key])
        p.text(x+80, 334, WORDS[answer[3]], 18, TEXT, True, "mm")
        caption = "Observation" if not j else status if status == "Exact" else status + " error"
        p.text(x+80, 363, caption, 16, edge, True, "mm")
    p.box(24, 390, 1232, 1, GRID)
    p.text(25, 419, "Six slots per reader", 20, TEXT, True)
    p.text(1255, 419, "Mint = kept alone     ·     Amber border = current group", 16, NOTE, False, "rm")
    for j, name in enumerate(study.ARMS):
        y = 447 + j*39
        p.text(25, y+13, name, 17, TEXT, True)
        for k, slot in enumerate(rows["maps"][name][i, order, align]):
            x = 180 + 66*k + 20*(k//8)
            if k == q:
                p.box(x-3, y-3, 62, 32, AMBER, 6)
            p.box(x, y, 56, 26, MINT if slot >= 2 else GRID, 4)
            p.text(x+28, y+13, str(int(slot)+1), 16, "#14242b" if slot >= 2 else TEXT, True, "mm")
    p.text(25, 661, "Numbers show the stored slot read for each four-frame group. Repeated numbers share an average.", 17, TEXT)
    p.text(25, 691, "The thin white bar above the five commands does not affect the board or the score.", 16, NOTE)
    return p


def dashboard(groups):
    cases = {}
    for label, rows in groups.items():
        examples = []
        for i in range(len(memory.EXAMPLES)):
            for order in range(2):
                for align in range(2):
                    key = i, order, align
                    source = rows["trace"]["Source"][key]
                    arms = []
                    for name in NAMES:
                        seen = rows["trace"][name][key]
                        ids = [] if name == "Source" else rows["maps"][name][key].tolist()
                        arms.append(dict(name=name, atlas=media.atlas(rows["frame"][name][key]), ids=ids,
                                         command=[WORDS[x] for x in seen[:, 3]],
                                         status=[media.status(a, b) for a, b in zip(source, seen, strict=True)]))
                    examples.append(dict(arms=arms, shift=align,
                                         events=[media.event(rows, *key, t) for t in range(56)],
                                         lit=[illuminated(f) for f in rows["frame"]["Source"][key]]))
        cases[label] = dict(examples=examples, scores=rows["scores"])
    content = dict(cases=cases, mazes=[i+1 for i in memory.EXAMPLES])
    head = media.HTML.split("<main>")[0].replace("Two events in a quiet maze · Cursor memory", "Cursor memory under flashes")
    return head + HTML.replace("DATA_HERE", json.dumps(content, allow_nan=False, separators=(",", ":")))


def render(out, source):
    groups = collect(out, source)
    (out / "videos").mkdir(exist_ok=True)
    (out / "images").mkdir(exist_ok=True)
    save_chart(chart(groups).image, out / "images/accuracy.png")
    (out / "comparison.html").write_text(dashboard(groups))
    sequence = (("Clean", 0, 0, 1), ("Single", 0, 0, 1), ("Single", 0, 1, 0),
                ("Paired", 0, 0, 1), ("Single", 1, 1, 1), ("Paired", 1, 1, 1))
    video(out, ((scene(groups[label], label, i, o, a, t), 7 if t in (0, 55) else
                 2 if media.event(groups[label], i, o, a, t) == "Idle click" else 6)
                for label, i, o, a in sequence for t in range(56)))


HTML = """<main>
<p class="eyebrow">VISUAL MOTOR &nbsp; / &nbsp; 00488</p>
<h1>Can a flash displace a memory?</h1>
<p>A cursor moves out and back and pushes twice into a wall. An unrelated bar flashes above
the five controls. Change the lighting at the same frame to see how each reader spends its slots.</p>
<section class="panel">
<div class="controls">
<select aria-label="Illumination" id="light"><option value="Single">One-frame flashes</option>
<option value="Paired">Two-frame flashes</option><option value="Clean">No flashes</option></select>
<select aria-label="Maze" id="maze"></select>
<select aria-label="Event order" id="order"><option value="0">Move first</option><option value="1">Wall first</option></select>
<select aria-label="Temporal packing" id="pack"><option value="1">Shifted</option><option value="0">Aligned</option></select>
<button id="first">First event</button><button id="next">Second event</button><button id="flash">Next flash</button>
</div>
<div id="status" aria-live="polite"></div>
<div class="controls"><button id="prev" aria-label="Previous frame">←</button><button id="play">Play</button>
<input id="time" aria-label="Frame" type="range" min="0" max="55" value="0">
<button id="step" aria-label="Next frame">→</button></div>
<div id="boards"></div>
<p class="note" style="margin-top:15px">Lamps show Up, Down, Left, Right and Click. Exact requires
the command and all 36 board tiles. The thin bar above the lamps is outside the score.</p></section>
<h2>Where the six slots go</h2>
<p>Each row covers 16 groups of four frames. Mint groups are stored alone. Repeated numbers share a mean.
The amber border follows the current frame.</p>
<div id="maps"></div>
<p class="note">Raw ranks changes in brightness across all pixels. Median smooths each pixel over three
frames before ranking. Balanced gives each changing patch the same total weight. Mask knows where the
bar is and ignores it. Random draws four groups uniformly. All store the original pixels in selected groups.</p>
<section class="panel"><h2>Complete mazes out of 144 per column</h2>
<table><thead><tr><th>Reader</th><th>Slots</th><th>Crowded</th><th>Spread</th></tr></thead><tbody id="scores"></tbody></table>
<p class="note" style="margin-top:14px">The table follows the lighting setting. One point requires both
orders in both packings and all 56 frames. Crowded puts both events in one half. Spread puts one in each.
The six-slot readers each reserve 24,592 bytes including addresses and padding. Full keeps all groups.
The examples show the first two mazes in each distance band.</p></section>
</main>
<script>
const data=DATA_HERE;
const $=id=>document.getElementById(id);
let timer=null, sample, events;
data.mazes.forEach((n,i)=>$('maze').add(new Option('Maze '+n+' · '+(n%2?'Crowded':'Spread'),i)));
function display(){
 const t=+$('time').value,q=Math.floor((t+(sample.shift?7:4))/4);
 $('status').textContent='Frame '+(t+1)+' / 56 · '+sample.events[t]+' · '+(t%2?'Result':'Command')+(sample.lit[t]?' · Flash on':'');
 sample.arms.forEach((a,i)=>{
  const tile=$('tile'+i),lab=$('lab'+i),status=i?a.status[t]:'Original';
  tile.style.backgroundPosition=((t%14)*100/13)+'% '+(Math.floor(t/14)*100/3)+'%';
  tile.setAttribute('aria-label',a.name+' '+a.command[t]+' '+status);
  lab.className='read'+(i&&status!=='Exact'?' bad':'');
  lab.innerHTML=a.command[t]+'<br>'+status;
 });
 document.querySelectorAll('.row .box').forEach(x=>x.classList.toggle('current',+x.dataset.index===q));
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play';}
function jump(t){stop();$('time').value=(t+56)%56;display();}
function show(preserve){
 const row=data.cases[$('light').value];
 sample=row.examples[+$('maze').value*4 + +$('order').value*2 + +$('pack').value];
 $('boards').innerHTML='';$('maps').innerHTML='';$('scores').innerHTML='';
 for(const [name,s] of Object.entries(row.scores)){
  $('scores').insertAdjacentHTML('beforeend','<tr><td>'+name+'</td><td>'+(name==='Full'?16:6)+'</td><td>'+s.crowded.complete[0]+'</td><td>'+s.spread.complete[0]+'</td></tr>');
 }
 sample.arms.forEach((a,i)=>{
  $('boards').insertAdjacentHTML('beforeend','<article><strong>'+a.name+'</strong><div class="tile" role="img" id="tile'+i+'"></div><div class="read" id="lab'+i+'"></div></article>');
  $('tile'+i).style.backgroundImage='url(data:image/png;base64,'+a.atlas+')';
  if(i<2)return;
  const cells=a.ids.map((s,j)=>'<div data-index="'+j+'" class="box'+(s>=2?' single':'')+'">'+(s+1)+'</div>');
  $('maps').insertAdjacentHTML('beforeend','<div class="row"><span>'+a.name+'</span>'+cells.join('')+'</div>');
 });
 events=sample.events.map((v,j)=>v!=='Idle click'&&(j===0||sample.events[j-1]==='Idle click')?j:-1).filter(j=>j>=0);
 $('flash').disabled=!sample.lit.some(Boolean);
 jump(preserve?+$('time').value:events[0]+1);
}
for(const id of ['maze','order','pack','light'])$(id).onchange=()=>show(id!=='maze');
$('first').onclick=()=>jump(events[0]+1);
$('next').onclick=()=>jump(events[1]+1);
$('flash').onclick=()=>{
 const next=sample.lit.findIndex((b,i)=>b&&i>+$('time').value);
 jump(next<0?sample.lit.indexOf(true):next);
};
$('prev').onclick=()=>jump(+$('time').value-1);
$('step').onclick=()=>jump(+$('time').value+1);
$('time').oninput=()=>jump(+$('time').value);
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';
timer=setInterval(()=>{$('time').value=(+$('time').value+1)%56;display();},260);};
show(false);
</script></html>"""


if __name__ == "__main__":
    render(**vars(study.patch.arguments(None)))
