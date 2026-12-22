"""Build the offline video and figure index for the full-router experiments."""
import argparse
import json
from pathlib import Path

STUDIES = """Refusal at capacity
A spare slot for motion
Importance masks
Refusing similar letters
An overly selective slot
Tolerance for a new rule
Choosing which slot to reuse
Returning to four worlds
Provisional weight updates
Two keys sharing weights
Competition between layers
Synthetic rehearsal
Recruiting from identical weights
Changing visit lengths
Falling back to the base
Earlier confirmation
Releasing an occupied slot
Competition for writing
Five returning worlds
Three conflicting letters
Funding a sixth skill
Two optimizer histories
What a child inherits
Delaying key changes
Protecting D without learning F
Smaller steps on cold starts
The inherited step counter
Shuffled pages waste a slot
Waiting for agreement
Uneven visits
A longer shuffled arrival
Six worlds in one life
The motion rejection problem
A distance exception
Very short visits
Shuffling the same images
Local continuity
Protecting keys before recruitment
The largest jump
Two consecutive blocks
Learning after a disturbance
Eight paired arrivals
Earlier admission on the same movie""".splitlines()

PAGE = """<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>What stays learned? · Visual–motor agent</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#102b39;background:#f4f5f1;font:16px/1.5 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:28px 4vw 48px}
header,.tools,.tabs,.jump{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
header{justify-content:space-between;border-bottom:1px solid #a9babb;padding-bottom:12px}
small,.label{color:#38636a;letter-spacing:.09em;font:600 12px/1.4 ui-monospace,monospace}
h1{font:500 clamp(36px,5vw,66px)/1.06 Georgia,serif;margin:24px 0 12px;letter-spacing:-.035em}
h2{font-size:clamp(20px,2.2vw,30px);line-height:1.25;margin:6px 0 14px;letter-spacing:-.015em}
p{margin:0 0 18px;max-width:78ch}a{color:#00675f;text-underline-offset:.2em}
button,select{border:1px solid #b6c7c8;background:#fff;border-radius:7px;color:inherit;padding:9px 14px;font:500 14px/1.3 system-ui;cursor:pointer}
button:hover,select:hover{border-color:#007568}button[aria-pressed=true]{color:white;background:#085a57;border-color:#085a57}
button:focus-visible,select:focus-visible,a:focus-visible{outline:3px solid #df9328;outline-offset:3px}
button:disabled{opacity:.5;cursor:default}.jump{margin:22px 0}.tools{justify-content:space-between}
.layout{display:grid;grid-template-columns:minmax(225px,28%) 1fr;gap:28px;margin-top:20px}
aside{padding-top:8px}.tabs{gap:6px}section{min-width:0}
select{display:block;width:100%;margin:.5rem 0 .7rem;text-overflow:ellipsis}
#hint{font-size:15px;color:#3a515b;margin:19px 0}
.stage{margin:12px 0;border:1px solid #bccbce;border-radius:9px;background:white;overflow:hidden}
img,video{display:block;width:100%;height:auto}video{aspect-ratio:8 / 5;background:#0e1c26;max-height:74vh}
[hidden]{display:none!important}
.links{display:flex;gap:18px;flex-wrap:wrap;font-size:14px}
.foot{font-size:13px;color:#445e66;margin-top:24px;padding-top:18px;border-top:1px solid #c9d4d5}
@media(max-width:730px){main{padding-top:16px}.layout{grid-template-columns:1fr;gap:10px}h1{font-size:40px}
.jump{margin:12px 0}button,select{padding:8px 10px}.jump button{font-size:13px}#hint{margin:10px 0}}
</style></head>
<body><main>
<header><span class="label">VISUAL–MOTOR AGENT</span><small>22 DEC 2026 &nbsp; / &nbsp; VM 320–362</small></header>
<h1>What stays learned?</h1>
<p>Watch a shared predictor protect older skills, make room for a new rule and decide when a moving scene deserves a slot.</p>
<nav class="jump" aria-label="Highlights">
<button data-id="351">Six worlds</button><button data-id="320">Refusal</button>
<button data-id="328">Weight protection</button><button data-id="357">Key protection</button>
<button data-id="361">Shuffled clips</button><button data-id="362">Motion recovery</button></nav>
<div class="layout">
<aside>
<label for="study" class="label">ALL 43 EXPERIMENTS</label>
<select id="study"></select>
<div class="tools"><button id="prev">← Previous</button><button id="next">Next →</button></div>
<p id="hint" aria-live="polite"></p>
</aside>
<section>
<small id="number"></small><h2 id="name"></h2>
<div class="tools"><div class="tabs"><button id="videoTab">Video</button><button id="figureTab">Chart</button></div>
<div class="links"><a id="mp4">Open MP4</a><a id="png">Full chart</a><a id="json">Data</a></div></div>
<div class="stage"><video controls playsinline preload="metadata" id="movie"></video><img id="chart" alt="" hidden></div>
<p id="error" hidden>Playback unavailable. Use Open MP4 to view the file in your video player.</p>
</section></div>
<div class="foot">Open results only. Some studies test routing decisions without updating weights. Keep this page in exp_00362 alongside the other experiment folders. All media are local.</div>
</main><script>
const titles=__TITLES__;
const notes={
320:"Watch what happens when a full router can decline a write. It keeps predicting, but without spare capacity it cannot learn the paddle.",
328:"A temporary writer changes immediately. Its first 32 steps become permanent only after the next 32 uninterrupted steps.",
351:"Start here. The last slot survives 4,096 scrambled ticks. The model gets 500 ticks with the new letter rule before all six worlds take turns.",
357:"Decision check only. The router reuses the same temporary sum to protect familiar keys before allocating a new slot.",
361:"Decision check only. Each pair contains identical images. Watch how the order changes the decision to allocate a specialist.",
362:"A full training comparison. Watch how soon the paddle becomes predictable after the clips return to chronological order. Check the ball separately."
};
const el=id=>document.getElementById(id), selector=el("study"), movie=el("movie"), chart=el("chart");
titles.forEach((title,i)=>selector.add(new Option((i+320)+" · "+title,String(i+320))));
function showChart(yes){
  if(yes) movie.pause();
  movie.hidden=yes;chart.hidden=!yes;
  el("videoTab").setAttribute("aria-pressed",!yes);
  el("figureTab").setAttribute("aria-pressed",yes);
}
function choose(){
  const hash=Number(location.hash.slice(1));
  const id=Number.isInteger(hash)&&hash>=320&&hash<=362?hash:351;
  const title=titles[id-320], root=id===362?"./":"../exp_00"+id+"/";
  selector.value=String(id);
  el("prev").disabled=id===320;el("next").disabled=id===362;
  el("number").textContent="VM–00"+id;
  el("name").textContent=title;
  el("hint").textContent=notes[id]||"Use the chart for the full comparison and the video for the order of events. The data file contains the recorded measurements.";
  document.querySelectorAll("[data-id]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.id)===id));
  movie.pause();el("error").hidden=true;
  el("mp4").href=movie.src=root+"videos/forecast.mp4";
  el("png").href=chart.src=root+"images/accuracy.png";
  el("json").href=root+"summary.json";
  chart.alt="Results for vm-00"+id+" · "+title;
}
window.addEventListener("hashchange",choose);
selector.onchange=()=>location.hash=selector.value;
document.querySelectorAll("[data-id]").forEach(b=>b.onclick=()=>location.hash=b.dataset.id);
el("prev").onclick=()=>location.hash=Number(selector.value)-1;
el("next").onclick=()=>location.hash=Number(selector.value)+1;
el("videoTab").onclick=()=>showChart(false);
el("figureTab").onclick=()=>showChart(true);
movie.onerror=()=>el("error").hidden=false;
choose();showChart(false);
</script></body></html>
"""


def render(out):
    (out/"router-v1.html").write_text(PAGE.replace("__TITLES__",json.dumps(STUDIES)),encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    render(**vars(p.parse_args()))
