"""Offline interface for subword_rate_guide.py. Use text nodes for every decoded value."""
from html import escape


STYLE = r"""
:root{
 color-scheme:light;--ink:#17293c;--deep:#142940;--sub:#465e70;--page:#f8f8f3;--paper:#fffefa;
 --line:#cdd8db;--sea:#00675e;--mist:#dff3eb;--blue:#365698;--rust:#9c371f;--sky:#e2ebfe;
 --sand:#f9e8dc;--lemon:#f8e77d;--sans:"Avenir Next",Avenir,system-ui,-apple-system,"Segoe UI",sans-serif;
 --serif:Charter,"Bitstream Charter",Georgia,serif;--mono:"SFMono-Regular",Consolas,"Liberation Mono",monospace;
}
*{box-sizing:border-box}
html{scroll-padding-top:1.1rem}
body{margin:0;background:var(--page);color:var(--ink);font:1rem/1.57 var(--sans);font-variant-numeric:tabular-nums}
.frame{width:min(100% - clamp(2rem,8vw,7rem),66rem);margin-inline:auto}
a{color:var(--sea);text-underline-offset:.23em;text-decoration-thickness:1px}
a:hover{color:var(--rust)}:focus-visible{outline:3px solid #4675d1;outline-offset:3px;border-radius:.22rem}
.skip{position:absolute;left:-1000px;top:.5em;background:white;padding:.7em;z-index:1}.skip:focus{left:1em}
header{background:var(--deep);color:#fbfcfa;padding-bottom:clamp(1.35rem,3vw,2.2rem)}
.topbar,.brand,nav,.control,.spread,.jumps,.actions,.codes,.label,.counter,.swatches,.capsule{display:flex;align-items:center;flex-wrap:wrap}
.topbar,.spread{justify-content:space-between;gap:.55rem}.topbar{padding:1.14rem 0;border-bottom:1px solid #405366}
.brand{gap:.7rem;font-size:1.06rem;letter-spacing:.01em;font-weight:750}
.seal{display:inline-flex;gap:4px;transform:skewX(-12deg)}
.seal i{width:10px;height:22px;border-radius:2px;background:#93e5c7}.seal i+i{background:var(--lemon)}
header a{color:#d4e4ed;font-size:.9rem}header a:hover{color:var(--lemon)}
header p{color:#dce9f1;font-size:1.13rem;margin:.7rem 0 0;max-width:65ch}
h1,h2{font-family:var(--serif);font-weight:500;line-height:1.065;letter-spacing:-.033em}
h1{margin:1.25rem 0 .7rem;font-size:clamp(2.5rem,6vw,4.55rem)}
h2{font-size:clamp(2rem,4.2vw,3rem);margin:.55rem 0 .9rem}
h3{margin:1.5rem 0 .55rem;line-height:1.35;font-size:1.14rem}
p{max-width:75ch;margin:.65rem 0 1.15rem}header p{margin:.65rem 0 0}
nav{padding:.75rem 0;gap:.35rem 1.3rem;border-bottom:1px solid var(--line)}
nav a{font-weight:680;font-size:.92rem;text-decoration:none;padding:.27em 0}nav a:hover{text-decoration:underline}
section{padding:clamp(2rem,4.5vw,3rem) 0;border-bottom:1px solid var(--line)}
.kicker{font-size:.77rem;color:var(--sea);font-weight:760;letter-spacing:.105em;text-transform:uppercase}
.bookmark{font-size:.87rem;font-weight:645}
.note,small{font-size:.87rem;color:var(--sub)}.note{max-width:94ch}.note:last-child{margin-bottom:0}
.callout{margin:1rem 0 0;max-width:none;border-left:.26rem solid var(--sea);padding:1rem 1.1rem;background:#e7f3ed;color:#173e36}
.guide,.card,.paper{background:var(--paper);border:1px solid var(--line);border-radius:.8rem}
.guide,.card,.paper{padding:clamp(.9rem,1.9vw,1.3rem);min-width:0}
.guide{margin:.9rem 0}
.paper{background:#eaf3ef;border-color:#c2d9d4;margin:.6rem 0}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:.9rem;margin:.85rem 0}
.case-label{font-size:.83rem;color:var(--sub);font-weight:670}
.phrase,.story{font-family:var(--serif);overflow-wrap:anywhere;white-space:pre-wrap;color:var(--ink);margin:.32rem 0}
.phrase{font-size:clamp(1.25rem,2vw,1.55rem);line-height:1.32}
.story{font-size:1.18rem;line-height:1.52}
.token.bad{background:#fbe3d8;color:var(--rust);text-decoration:underline .08em;text-underline-offset:.13em}
.token.diff{background:#f8e77d;color:var(--ink)}
code{font:.94em/1.5 var(--mono);overflow-wrap:anywhere}
.good{color:var(--sea)}.bad{color:var(--rust)}.dim{color:var(--sub)}
legend{padding:0}label,.control-label{display:grid;gap:.32rem;font-size:.84rem;font-weight:680;color:var(--sub);min-width:0}
select,button,input{font:620 .96rem/1.3 var(--sans);border-radius:.5rem;min-height:2.76rem;max-width:100%;min-width:0;
 background:var(--paper);border:1px solid #91a6ae;color:var(--ink);padding:.48rem .68rem}
select,button{cursor:pointer}
input[type=number]{width:7rem}
button:hover,select:hover{border-color:var(--sea);background:var(--mist)}
button[aria-pressed=true]{color:white;background:var(--deep);border-color:var(--deep)}
button[aria-pressed=true] small{color:#d4e4ed}
.jumps,.actions,.control,.counter{gap:.5rem}
.control{margin:.9rem 0;gap:.8rem 1rem;align-items:end}
.control label{flex:1 1 11.5rem}.control .tight{flex:0 1 auto}
.jumps{margin:.55rem 0 1rem}.jumps button{border-radius:1.6rem;min-height:2.35rem;font-size:.86rem;padding:.35rem .8rem}
.actions{margin:.65rem 0}
.actions button{flex:1 1 6rem;min-width:0}
.actions b,.actions small{display:block}.actions small{font-size:.8rem;font-weight:550;margin-top:.2rem}
.headline{display:flex;gap:.55rem;flex-wrap:wrap;align-items:baseline;justify-content:space-between}
.counter{flex-wrap:nowrap}.counter button{width:2.8rem;font-size:1.24rem;line-height:1}
.counter label{display:flex;gap:.25rem;align-items:center;max-width:100%;flex-wrap:wrap}
.counter label input{text-align:center}
.label{gap:.45rem;font-size:.82rem;font-weight:650;color:var(--sub)}
.pill{padding:.18rem .45rem;border-radius:.28rem;font-size:.81rem;font-weight:690;display:inline-block}
.pill.left,.pill.ok{background:var(--mist);color:var(--sea)}.pill.right{background:var(--sky);color:var(--blue)}
.pill.miss{background:var(--sand);color:var(--rust)}.pill.same{background:var(--lemon);color:var(--ink)}
.codes{gap:.28rem;max-width:100%}
.codes span{display:inline-block;font:650 .87rem/1.3 var(--mono);border-radius:.32rem;background:#ddf1ea;color:#00594f;padding:.33rem .46rem}
.codes span.slot1{background:#e3ecff;color:#234888}
.codes span.ok{outline:2px solid var(--sea);outline-offset:-2px}
.codes span.wrong{background:#f6dfd3;color:var(--rust);text-decoration:underline .08em}
.packets{display:grid;gap:.36rem;margin:.85rem 0}
.flow{display:grid;gap:.35rem;border-block:1px solid var(--line);margin:.75rem 0;padding:.75rem 0}
.peek{display:grid;grid-template-columns:3.8rem minmax(0,1fr);align-items:center;gap:.4rem}
.peek>small{font-size:.77rem;font-weight:660}
#read-pair{margin-top:.7rem}
.physical{font:.85rem/1.7 var(--mono);overflow-wrap:anywhere;color:var(--sub)}
.ribbon{font-size:.92rem;font-weight:650;background:#edf3f5;border-radius:.45rem;padding:.75rem .9rem}
.matrix{background:var(--paper);border:1px solid var(--line);border-radius:.75rem;overflow:auto;max-width:100%;margin:1rem 0}
table{border-collapse:collapse;width:100%;font-size:.91rem;text-align:right;white-space:nowrap}
thead th{font-weight:630;color:var(--sub);font-size:.8rem}
tr>*{border-bottom:1px solid #dfe5e4;padding:.69rem .8rem}
th:first-child{text-align:left}tbody th{font-weight:645}
tbody tr:last-child>*{border:0}tbody tr:hover{background:#f4f5ef}
tbody tr.active{background:#e0f4ec}tbody tr.marked{background:#e6edfd}
tbody th small{display:block;font-weight:500;font-size:.77rem}
.block-legend{font-size:.87rem;display:flex;align-items:center;gap:1rem;flex-wrap:wrap;margin:.9rem 0}
.block-legend span{display:inline-flex;align-items:center;gap:.48rem}
.block-legend i{display:inline-block;width:.68rem;height:.68rem;border-radius:.16rem}
.block-legend span:first-child i{background:#148277}.block-legend span:nth-child(2) i{background:#748ec8}
.screen{display:grid;gap:.32rem}
.screen button{display:grid;grid-template-columns:6rem minmax(0,1fr) 5.65rem;gap:.75rem;align-items:center;border-color:var(--line);
 text-align:left;min-height:3.15rem;font-size:.9rem}
.screen button[aria-pressed=true]{border-color:var(--deep)}
.screen button>span:last-child{text-align:right}
.nodes{display:grid;gap:.36rem}
.nodes span{display:block;font-weight:660;border-radius:.28rem;text-align:center;padding:.24rem .03rem;
 background:#e3ecea;color:#074536;font-size:.84rem}
.nodes span.medium{background:#f8e77d;color:#423614}
.nodes span.low{background:#ffd9c4;color:#752609}
.nodes span.complete{background:#81d6b6;color:#063f32}
.nodes span.chosen{outline:2px solid #1754b0;outline-offset:-2px}
.changes{display:grid;gap:.35rem}
.changes div{display:grid;grid-template-columns:2rem minmax(0,1fr) 1rem minmax(0,1fr);
 align-items:baseline;gap:.3rem;padding:.28rem .18rem;border-top:1px solid #dfe5e4;
 font:.86rem/1.4 var(--mono);color:var(--sub);overflow-wrap:anywhere}
.changes span{white-space:pre-wrap;color:#15344e}
.changes span:last-child{color:var(--rust)}
.changes small{font:inherit;color:var(--sub)}
.changes div:first-child{font:600 .83rem var(--sans);border-top:none}
.meta{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:.6rem;margin:.85rem 0 .45rem}
.meta strong{font-size:1.07rem}
#branch{border-top:1px solid var(--line);margin-top:1.1rem;padding-top:1rem}
#branch h3{margin:0}
.edge{display:grid;grid-template-columns:6rem 1fr 1fr;gap:.7rem;border-top:1px solid var(--line);padding:.8rem 0;align-items:center}
.edge small{display:block;font-size:.8rem}
.edge .packets{margin:.45rem 0}.edge b{font-size:.95rem}
.route{border-left:.24rem solid var(--sea);padding-left:.7rem}
#tree-edge{margin-top:.6rem}
.price{height:1rem;position:relative;background:#e0e7e8;border-radius:.3rem;margin:.5rem 0}
.price span{display:block;height:100%;background:#087569;border-radius:.3rem}
#compare-b .price span{background:#5878bf}
.price i{transform:translateX(-100%);position:absolute;top:-.27rem;bottom:-.27rem;width:2px;background:#13283f;z-index:1}
.cap{font-weight:700;color:var(--sea)}#compare-b .cap{color:var(--blue)}
.bill{display:grid;grid-template-columns:1fr 1fr;gap:.65rem;margin:1.15rem 0 0;padding-top:.9rem;border-top:1px solid var(--line)}
.bill strong{font:1.8rem/1.15 var(--serif);display:block}.bill small{font-size:.82rem}
.trajectory{margin-top:.9rem}.trajectory .row{display:grid;grid-template-columns:8.8rem minmax(4rem,1fr) 11rem 8rem;
  padding:.44rem 0;gap:.8rem;align-items:center;font-size:.92rem}
.trajectory .row .bar{background:#e6eded;height:.86rem;position:relative;overflow:hidden;border-radius:.27rem}
.trajectory .row i{height:100%;min-width:2px;background:var(--sea);display:block}
.trajectory .row:first-child i{background:var(--rust)}
.trajectory .row span{display:block;text-align:right}.trajectory .row small{display:block}
@media(max-width:670px){
 .trajectory .row{grid-template-columns:1fr 1.18fr 1fr;gap:.3rem;font-size:.8rem}
 .trajectory .row .bar{grid-column:1/-1;grid-row:2}.trajectory .row small{font-size:.74rem}
 #steps button{padding:.32rem .16rem;font-size:.84rem}
}
.keycard{border-width:2px}
.quiz{display:flex;gap:.5rem;align-items:center;margin:.9rem 0;font-size:.95rem;cursor:pointer}
.quiz input{accent-color:var(--sea);width:1.15rem;min-height:1.15rem;margin:0}
.guess{margin-top:.6rem}
#key-bytes{padding:.6rem 1rem;background:#eef3f2;border-radius:.6rem}
#key-bytes .example{border-top:1px solid var(--line);padding:.85rem 0}
#key-bytes .example:first-child{border-top:none}
#key-bytes .peek{grid-template-columns:3.5rem minmax(0,1fr)}
#key-bytes .codes span{padding:.3rem .36rem}
#key-bytes .physical{margin:.4rem 0 0}
.keycard.best{border-color:var(--sea)}
.keycard .meter{background:#e9efee;height:.76rem;border-radius:.2rem;margin:.6rem 0;position:relative}
.meter>i{border-radius:.2rem;display:block;height:100%;background:#7391be}
.keycard.best .meter>i{background:#128071}
.meter::before{position:absolute;content:"";top:0;bottom:0;left:50%;width:1px;background:#fff}
#lookup-cost{margin-top:1.5rem}
.distribution{display:grid;grid-template-columns:9rem minmax(0,1fr) 9.5rem;align-items:center;gap:.55rem;font-size:.89rem;padding:.33rem 0}
.distribution strong{text-align:right}.distbar{height:1rem;background:#e7ebed;display:flex;overflow:hidden;border-radius:.23rem}
.distbar span{height:100%;display:inline-block;background:#00675e}
.distbar span+span{background:#829ad1}
details{margin-top:1rem}summary{font-weight:680;color:var(--sea);cursor:pointer;padding:.34rem 0}
#provenance code{overflow-wrap:anywhere}
footer p{color:var(--sub);font-size:.88rem}footer{padding:1.5rem 0 3rem}
[hidden]{display:none!important}
@media(max-width:880px){
 .edge{grid-template-columns:1fr 1fr}.edge .route{grid-column:1/-1}.edge .route small{display:inline;margin-left:.6rem}
 .edge .peek{grid-template-columns:1fr}.edge .peek>small{display:none}.edge .codes{flex-wrap:nowrap}.edge .codes span{font-size:.77rem;padding:.28rem .34rem}
 .actions{display:grid;grid-template-columns:repeat(3,minmax(0,1fr))}#rates,#readers{grid-template-columns:repeat(2,minmax(0,1fr))}
}
@media(max-width:825px){
 table,tbody{display:block}thead{position:absolute;clip-path:inset(50%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));align-items:stretch;gap:.45rem;padding:.85rem .8rem;border-bottom:1px solid var(--line)}
 tbody tr th:first-child{grid-column:1/-1;padding:0 0 .22rem;border:0;white-space:normal}
 tbody td{font-size:.88rem;background:#f1f4ef;border:0;border-radius:.25rem;text-align:center;white-space:normal;overflow-wrap:anywhere;padding:.25rem .15rem}
 tbody tr.active td{background:#f6fcf9}tbody tr.marked td{background:#f6f8fe}
 tbody td::before{content:attr(data-label);display:block;font-size:.73rem;color:var(--sub)}
 tbody th small{display:inline;margin-left:.6rem}
}
@media(max-width:735px){
 .frame{width:calc(100% - 1.7rem)}
 .pair{grid-template-columns:1fr;gap:.68rem}.pair .card{padding:.95rem}
 .topbar{padding:.86rem 0}.brand{font-size:.96rem}header a{font-size:.83rem}header p{font-size:1rem}
 nav{gap:.3rem 1rem;font-size:.86rem}.kicker{font-size:.73rem}
 .actions button{padding:.42rem .24rem}.actions{gap:.42rem}
 .actions b{font-size:.93rem}.actions small{font-size:.78rem}
 .screen button{grid-template-columns:4.3rem minmax(0,1fr) 4.6rem;gap:.5rem;padding:.44rem .4rem;font-size:.82rem}
 .nodes{gap:.2rem}.nodes span{font-size:.73rem}
 .control .tight{flex:1 1 auto}.control label{flex-basis:10.5rem}
 .jumps button{font-size:.84rem;padding:.38rem .68rem}
 .jumps{gap:.38rem}
 .edge .codes{flex-wrap:wrap}
 .edge .codes span{font-size:.77rem}
 .distribution{grid-template-columns:1fr 1fr;gap:.22rem}.distribution .distbar{grid-column:1/-1;grid-row:2}
 .distribution strong{grid-column:2;grid-row:1}
 .card,.guide,.paper{padding:.9rem}
}
@media(max-width:500px){
 .edge{grid-template-columns:1fr}.edge .peek{grid-template-columns:3rem 1fr}.edge .peek>small{display:block}.edge .packets{gap:.26rem}
 .screen button{grid-template-columns:1fr 1fr;gap:.22rem .6rem}
 .screen button .nodes{grid-column:1/-1;grid-row:2}
 .nodes span{font-size:.77rem}.screen button>span:first-child{width:100%}
 .control .counter{flex:1 1 auto}
}
@media(max-width:365px){
 .codes span{font-size:.77rem;padding:.3rem .34rem}.peek{grid-template-columns:3.1rem 1fr}
 .actions small{font-size:.72rem}.actions b{font-size:.84rem}.actions button{padding:.42rem .14rem}
 .counter{gap:.34rem}.counter button{width:2.4rem}.counter input{width:5.6rem}
}
@media print{
 header,body,header p{color:var(--ink);background:white}nav,.bookmark,.jumps,header a,.actions{display:none}
 .matrix{overflow:visible}td,th{font-size:7pt;padding:.24rem}.card,.matrix{break-inside:avoid}
}
"""


TEMPLATE = """<!doctype html>
<html lang="en" id="top"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>TinyStories · What fits in a packet?</title>
<style>__STYLE__</style><noscript><style>.live{display:none}</style></noscript></head>
<body><a class="skip" href="#leaf">Skip to the first example</a>
<header><div class="frame">
<div class="topbar"><div class="brand"><span class="seal"><i></i><i></i></span>TinyStories</div><a href="__MAIN__">← Main guide</a></div>
<h1>What fits in a packet?</h1>
<p>A writer turns text into a short message. Can the reader recover the details,
build a longer memory from it, or use it to find the right story?</p>
</div></header>
<main class="frame">
<nav aria-label="In this guide"><a href="#leaf">01 · Two stories</a><a href="#tree">02 · Climb the tree</a>
<a href="#budget">03 · Count the bytes</a><a href="#search">04 · Find a story</a></nav>
<noscript>Interactive examples need JavaScript. The main results appear below.</noscript>

<section id="leaf">
<div class="spread"><span class="kicker">01 · F259 &amp; F264 · Eight subwords</span><a class="bookmark live" id="leaf-link" href="#leaf">Link to this pair</a></div>
<h2>Did Timmy love candy or airplanes?</h2>
<p>In one test, two different snippets produced exactly the same three bytes. The reader returned “toys” both times.
Change the way the message is stored to see when the two inputs become distinguishable.</p>
<div class="live">
<div class="jumps" id="leaf-jumps">
<button data-leaf="G1-0">Candy vs airplanes</button><button data-leaf="G2-0">Its vs his</button><button data-leaf="start">First two snippets</button>
</div>
<div class="actions" id="writers" role="group" aria-label="Leaf writer"></div>
<div class="pair" id="read-pair" aria-live="polite"></div>
<div class="ribbon" id="leaf-status"></div>
<div class="control"><label>Another pair<select id="conflict"></select></label>
<div class="counter"><button data-step="-1" data-counter="conflict" aria-label="Previous pair">←</button>
<button data-step="1" data-counter="conflict" aria-label="Next pair">→</button></div></div>
<div id="open-below" hidden><a id="link-below" href="#tree">Read the first opening in its longer passage ↓</a></div>
<p class="note">A token is a piece of text, often a word or punctuation. Yellow marks where the sources differ. Underlining marks a wrong token in a reading. Each packet has two slots.
B means bytes. The numbered fields are dictionary choices. A number only has meaning within its own field and model.</p>
<details><summary>How were the examples selected?</summary>
<p>Use the shared pair to compare the openings of two passages from the next section. The second opening follows the first in the shared sample and wraps around at its end.
We also show the first two open examples and one pair for each packet that G1 or G2 assigned to
more than one distinct source. Each pair uses the first two different inputs in report order.
These cases deliberately expose conflicts. All scores below use all 16,384 examples.</p>
<p>The continuous models store 256 numbers per slot, each in 16-bit floating point.
Mean averages contextual vectors over each half. Vector uses learned requests.
Hard and G1 store one dictionary choice per slot. G2 and G4 split a slot into two and four groups.
Each choice takes 12 bits and selects from 4,096 rows. The reader sees only the stored bytes.</p>
</details>
<h3>How many messages carried distinct information?</h3>
<div class="matrix" tabindex="0" role="region" aria-label="Eight-subword results">
<table><thead><tr><th>Writer</th><th>Bytes</th><th>Packets used</th><th>With conflicts</th><th>Token match</th><th>Exact 8</th><th>Lookup limit</th></tr></thead>
<tbody id="leaf-stats"></tbody></table></div>
<p class="note">There were 15,829 distinct inputs in 16,384 trials. The lookup limit gives each packet the most common full input that produced it in this sample. This is an optimistic ceiling for this panel. Storing the actual eight IDs costs 14 bytes at 14 bits each.</p>
</div>
<p class="callout"><b>Two different failures.</b> F259 Hard collapsed to a single packet and decoded every snippet as eight periods.
F264 G4 gave each distinct input its own packet, yet read only 67.59% of snippets perfectly.
Preserving differences in the message is one step. Teaching the reader to recover them is another.</p>
<p class="note">F259 Hard stopped at 5,000 updates. F264 used a different training procedure and 40,000 updates.
Within F264, adding groups also increases the byte budget.</p>
<details class="live" open><summary>Does a three-byte message always collapse?</summary>
<p>F262 changed how the writer learned its choices. Compare four runs with the same three bytes, training batches and learning rates through update 5,000.
The bars count distinct packets among 2,048 separate validation examples. “Largest” is the share using the single most popular packet.</p>
<div class="guide">
<div id="steps" class="jumps" role="group" aria-label="Validation checkpoint"></div>
<div class="trajectory" id="course"></div>
<div class="ribbon" aria-live="polite" id="course-caption"></div>
</div>
<p class="note">Direct let the reader’s error update the selected rows and removed two auxiliary losses.
Spread also discouraged overuse of the same choices. Bits used twelve binary choices per slot and a different way of passing gradients.
Wrong packet gives token accuracy after replacing both slots with an unrelated message.</p></details>
</section>

<section id="tree">
<div class="spread"><span class="kicker">02 · F263, F272 &amp; F274 · Recursive reading</span>
<a class="bookmark live" id="tree-link" href="#tree">Link to this tree</a></div>
<h2>Can a parent recover its children?</h2>
<p>Split a 64-token passage into eight leaves. Combine pairs of leaves, then pairs of parents, until one root covers everything.
Open a level to see how much the reader can recover using only the packets on that row.
Try the continuous Mean model at the root. It restored 98.28% of all tokens, yet only 1,023 of 2,048 passages were perfect.</p>
<div class="live">
<div class="control">
<div class="counter"><button data-step="-1" data-counter="tree-row" aria-label="Previous shared passage">←</button>
<label>Passage <input type="number" min="1" max="410" value="1" id="tree-row"> of 410</label>
<button data-step="1" data-counter="tree-row" aria-label="Next shared passage">→</button></div>
<label>Jump to a passage<select id="tree-jump"></select></label>
<a href="#budget" id="to-budget">Compare at equal bytes ↓</a>
</div>
<div class="actions" id="readers" role="group" aria-label="Recursive reader"></div>
<p id="tree-method" class="note"></p>
<div class="guide">
<div class="headline"><b>Choose a level</b><small>Correct tokens in each packet · total bytes</small></div>
<div class="screen" id="levels" role="group" aria-label="Which packets to save"></div>
<small>Choose a cell to trace it down to one leaf. Blue outlines mark that path. You can change the destination below.</small>
<div class="meta" aria-live="polite"><strong id="tree-score"></strong><span id="tree-cost"></span></div>
<div class="pair">
<article><span class="case-label">Original · 64 subwords</span><div id="tree-source" class="story"></div></article>
<article><span class="case-label">Read from the selected level</span><div id="tree-pred" class="story"></div></article>
</div>
<div class="ribbon" id="depth-info"></div>
<p class="note"><a id="to-leaf" href="#leaf">Check the first eight tokens with the original writers ↑</a></p>
<div id="branch">
<div class="spread"><h3>Trace one branch</h3><label>Destination leaf<select id="destination"></select></label></div>
<p class="note" id="branch-label"></p>
<div id="tree-edge"></div>
</div>
<div id="branch-empty" class="note"></div>
</div>
<h3>All 2,048 passages</h3>
<div class="matrix" tabindex="0" role="region" aria-label="Results for the selected tree reader">
<table><thead><tr><th>Start from</th><th>Bytes for 64</th><th>Token match</th><th>Exact 8</th><th>Exact 64</th><th>Packets used</th><th>Wrong packets</th></tr></thead>
<tbody id="tree-stats"></tbody></table></div>
<p class="note">Exact 8 counts perfect eight-token leaves. Exact 64 counts perfect 64-token passages, even for rows that use several packets.
The last column substitutes an unrelated passage’s messages and counts token matches. Counts use the full report. The browser offers the 410 starting offsets shared with the eight-token test.</p>
<details><summary>What changed in each tree?</summary>
<p>F263 continued the continuous F259 models through three merges. Every message contained two FP16 vectors and occupied 1,024 bytes.
F272 began with the F264 G4 leaf and used eight dictionary fields at every level.
The same network and dictionary changed throughout training. Reading at the leaf weakened enough to stop at 10,000 updates.</p>
<p>F274 froze the original G4 writer, vocabulary and leaf reader. A separate set of blocks spent 30,000 updates learning to write and read parents.
The web guide checks that the F274 first leaf agrees exactly in packet and output with F264 G4 at all 410 common offsets.
The protected leaf had 93.90% token accuracy over F274’s blocks. F264 measured 93.88% on its different panel.</p>
</details>
</div>
<p class="callout"><b>A working leaf did not make a working tree.</b> The protected reader recovered 93.90% of tokens when it opened eight real leaves.
From the four parents just above them it recovered 17.00%. From a single 12-byte root it recovered 8.00%.
All 2,048 roots were distinct. The loss came despite that variety.</p>
</section>

<section id="budget">
<div class="spread"><span class="kicker">03 · F270 &amp; F280 · Store just the root</span>
<a class="bookmark live" id="budget-link" href="#budget">Link to this comparison</a></div>
<h2>What would you buy with 96 bytes?</h2>
<p>Keep eight independent 12-byte leaves, or merge everything into one message and round only that last message.
Both fit the same budget. Compare what each reader retained in the same passage.</p>
<div class="live">
<div class="jumps">
<button data-a="Protected8" data-b="F280Hybrid">Same 96 bytes</button>
<button data-a="F270Sign" data-b="F270Two">One vs two bits</button>
<button data-a="F280Hybrid" data-b="F280Trit">Seven more bytes</button>
<button data-a="Mean64" data-b="Protected64">Two roots</button>
<button data-a="F291Fixed" data-b="F291Learned" hidden id="dictionary-pair">Fixed vs learned</button>
</div>
<div class="control">
<div class="counter"><button data-step="-1" data-counter="cost-row" aria-label="Previous shared passage">←</button>
<label>Passage <input type="number" min="1" max="410" value="1" id="cost-row"> of 410</label>
<button data-step="1" data-counter="cost-row" aria-label="Next shared passage">→</button></div>
<a href="#tree" id="to-tree">Inspect this passage in the tree ↑</a></div>
<div class="paper">
<div class="spread"><b>Original</b><small id="price-source"></small></div><div class="story" id="cost-source"></div></div>
<div class="pair">
<article class="card" id="compare-a"><label>Reader A<select id="reader-a"></select></label><div id="demo-a"></div></article>
<article class="card" id="compare-b"><label>Reader B<select id="reader-b"></select></label><div id="demo-b"></div></article>
</div>
<div id="cost-message" class="ribbon"></div>
<p class="note">Both bars share a scale. The vertical mark is the size of an exact 14-bit copy.
The figures count the messages needed to read the passage. They exclude the trained model, shared dictionaries, indexing and any repairs.
Keeping every tree level would require more storage. The <a href="depth.html#storage">Storage chapter</a> counts the costs of correcting wrong tokens and compares with Huffman coding.</p>
<h3>Reading 64 tokens with different budgets</h3>
<div class="matrix" tabindex="0" role="region" aria-label="Storage cost and complete recovery">
<table><thead><tr><th>What was stored</th><th>Bytes</th><th>Token match</th><th>Exact 8</th><th>Exact 64</th><th>Perfect out of 2,048</th></tr></thead>
<tbody id="price-table"></tbody></table></div>
<details><summary>How much did training help?</summary>
<p>Each of these readers started from the continuous F263 Mean tree.
The internal messages remained 16-bit vectors. Training for 40,000 updates taught the model to use the low-precision root.
The comparison bypasses this final rounding in the trained model and tests an unrelated root too.</p>
<div class="matrix" tabindex="0" role="region" aria-label="Root before and after training">
<table><thead><tr><th>Root</th><th>Before</th><th>Trained</th><th>Bypass rounding</th><th>Wrong root</th><th>Packets used</th><th>Constant fields</th></tr></thead>
<tbody id="training"></tbody></table></div>
<p class="note">Sign uses one bit per number immediately. Ramp gradually introduces the same channel. Two gradually introduces two bits.
Hybrid alternates one-bit signs with four-value fields. Trit packs five three-way choices per byte with a partly filled final byte.
Before training, Sign and Ramp share the same F266 one-bit reference. Two uses the F266 two-bit reference. Other rows use their own frozen controls.</p>
</details>
<p class="note" id="dictionary-note" hidden></p>
</div>
<p class="callout"><b>Exact text remains cheap.</b> The 96-byte Hybrid root restored only 6 of 2,048 passages perfectly.
The eight independent leaves restored 150. The two models have different training histories and structure.
With 10,000 possible token IDs, an ordinary fixed-width copy costs 112 bytes and preserves all 2,048 passages.</p>
</section>

<section id="search">
<div class="spread"><span class="kicker">04 · F286 · A separate job</span>
<a class="bookmark live" id="search-link" href="#search">Link to this search</a></div>
<h2>Find the story, then fetch it</h2>
<p>What if we keep the original stories elsewhere? Now a short message only needs to point to the right passage.
The query contains the first 16 tokens of a supplied synopsis. Each candidate comes from tokens 33–96 of a story.</p>
<div class="live">
<div class="jumps"><button data-query="1">Hide and seek</button><button data-query="4">The necklace</button>
<button data-query="7">Ice cream</button><button id="changed">First loss at 3 bytes</button></div>
<div class="control">
<div class="counter"><button data-counter="query" data-step="-1" aria-label="Previous query">←</button>
<label>Query <input type="number" min="1" max="512" value="1" id="query"> of 512</label>
<button data-counter="query" data-step="1" aria-label="Next query">→</button></div>
<label>Prior training<select id="task"><option value="Synopsis">Match supplied summaries</option>
<option value="Next">Match the next text</option></select></label>
<label>Storage rule<select id="rule"><option value="Fit">Fitted dictionary</option>
<option value="Sample">Sampled dictionary</option><option value="Sketch">Random signs</option></select></label>
</div>
<div class="actions" id="rates" role="group" aria-label="Bytes per search key"></div>
<label class="quiz"><input type="checkbox" id="quiz">Let me choose before showing the answer</label>
<article class="paper"><span class="case-label">Query · Original synopsis fragment</span><div class="phrase" id="question"></div></article>
<div class="pair" id="candidates"></div>
<div class="ribbon" id="search-status" tabindex="-1" aria-live="polite"></div>
<p class="note">These excerpts come from a separate text store. The search keys yield similarity scores.
The higher cosine wins. Bars run from −1 to +1 with a line at zero.
The hard rivals have the same shared word stems as the source passage. Either passage can still sound plausible.</p>
<details id="key-inspect"><summary>What did the search actually store?</summary>
<p class="note" id="key-note"></p><div id="key-bytes"></div>
</details>
<h3>Did the smaller keys keep the same decisions?</h3>
<div class="matrix" tabindex="0" role="region" aria-label="Two-way and four-way search accuracy">
<table><thead><tr><th>Bytes per key</th><th>Hard pair</th><th>Hard four</th><th>Random four</th><th>Vote overlap</th><th>Distinct keys</th><th>Hard change</th></tr></thead>
<tbody id="lookup-table"></tbody></table></div>
<p class="note">The example shows one forward lookup. These rates average both directions across 128 hard and 512 random galleries of four.
The hard pair compares only the true match and a close rival. Vote overlap compares hard-pair choices with the original key.
Ties share credit. Distinct keys counts hard passages out of 512. Hard change gives the paired 95% interval in percentage points versus the original key.</p>
<p class="note" id="search-fidelity"></p>
<div class="guide" id="lookup-cost">
<div class="spread"><b>What does the index cost?</b>
<label>Passages stored<select id="scale"><option value="2560">2,560 · test collection</option><option value="10000">10,000</option>
<option value="1000000">1,000,000 · illustration</option></select></label></div>
<div class="block-legend"><span><i></i>Keys</span><span><i></i>Dictionary or projection</span></div>
<div id="index-bars"></div><p id="index-note" class="note"></p>
</div>
<details><summary>What did the search models learn?</summary>
<p>F284 trained one reader to match passages with supplied synopses and another to match continuations.
F286 froze both, centered and normalized the projected vectors, then shortened keys on both sides.
The fitted dictionaries use 32,768 unpaired training vectors and eight rounds of clustering.
The sampled control uses the initial representatives. Random signs use binary tests along random directions.
Both dictionary fits included unpaired synopsis examples. “Next” describes the earlier training step.</p>
<p>The primary test looked for the shortest fitted key that kept hard-pair and random four-way scores within a five-point tolerance using paired confidence bounds.
It also required similarity correlation of at least 0.80 on each panel, meaningful hard-rival accuracy and no collapse.
The continuation reader started below the required accuracy. This small-gallery test does not establish performance in a large index.</p>
</details>
</div>
<p class="callout"><b>48 bytes worked for search.</b> Fitted keys from the synopsis model reached 65.23% on hard pairs, compared with 67.29% for the original 1,024-byte keys.
Random signs reached 66.94% at 48 bytes. The test did not establish a dictionary advantage.
The fitted keys need another 4 MiB for the shared dictionary, plus a separate source of details.</p>
</section>
</main>
<footer class="frame">
<div class="spread"><b>TinyStories · Open examples</b><a href="#top">Back to top ↑</a></div>
<p>The guide replays saved choices. It does not run a model. Recovery matches compare token IDs. Search tests the original story identity. Visible excerpts can start or end inside words and can cross a story boundary.
Symbols in different dictionaries need not mean the same thing. All examples use open data. The closed exam stayed sealed.</p>
<details><summary>Verified inputs and counting rules</summary>
<p>Each short trial begins every 120 tokens in the open stream. Each long trial begins every 768.
The 410 aligned long examples are the intersection of these starting offsets. Whole-passage and packet statistics were recounted from the original full panels.
Hashes below identify each study’s verified.json. All browser controls and examples are embedded in this file.</p>
<ul id="provenance"></ul></details>
</footer>
<script type="application/json" id="data">__DATA__</script><script>__SCRIPT__</script>
</body></html>
"""


SCRIPT = r"""
"use strict";
(()=>{
 const $=name=>document.getElementById(name);
 const {pieces,leaf:L,tree:T,roots:R,search:S,pins,dictionary,matched}=JSON.parse($('data').textContent);
 function el(tag,content,style){
   const node=document.createElement(tag);
   if(content!=null)node.textContent=content;
   if(style)node.className=style;
   return node;
 }
 function binary(s,size=2){
   const bytes=Uint8Array.from(atob(s),c=>c.charCodeAt(0));
   if(size===1)return bytes;
   const view=new DataView(bytes.buffer);
   if(size===2)return Uint16Array.from({length:bytes.length/2},(_,j)=>view.getUint16(2*j,true));
   return Float64Array.from({length:bytes.length/8},(_,j)=>view.getFloat64(8*j,true));
 }
 L.ids=binary(L.ids);T.ids=binary(T.ids);
 for(const item of Object.values(L.arms)){
   item.pred=binary(item.pred);item.wire=binary(item.wire,1);
 }
 for(const a of Object.values(T.arms))for(const d of a.levels){
   d.pred=binary(d.pred);
   if(d.wire)d.wire=binary(d.wire,1);
   for(const step of d.steps){
     if(step.wire)step.wire=binary(step.wire,1);
     if(step.pair)step.pair=binary(step.pair,8);
   }
 }
 for(const item of Object.values(R)){item.pred=binary(item.pred);item.wire=binary(item.wire,1)}
 S.query=binary(S.query);S.passage=binary(S.passage);
 for(const a of Object.values(S.views))for(const d of Object.values(a)){
   d.scores=binary(d.scores,8);
   for(const side of ['q','p'])d.keys[side]=binary(d.keys[side],1);
 }
 const fmt=n=>n.toLocaleString('en-US'), pct=n=>(100*n).toFixed(2)+'%';
 const money=n=>fmt(n)+' B';
 const sign=n=>(n>0?'+':'')+(100*n).toFixed(2);
 const ids=(array,row,width)=>array.subarray(row*width,(row+1)*width);
 const count=(x,y)=>x.reduce((n,t,i)=>n+(t===y[i]),0);
 const isSame=(x,y)=>x.length===y.length&&count(x,y)===x.length;
 const on=(id,event,fn)=>$(id).addEventListener(event,fn);
 const label=(id,x)=>{$(id).textContent=x};
 const entries=(id,items)=>$(id).replaceChildren(...items.map(([k,v])=>new Option(v,k)));
 const choose=(id,key)=>{if([...$(id).options].some(o=>o.value===key))$(id).value=key};
 const bookmark=(id,params)=>$(id+'-link').setAttribute('href','#'+id+'?'+new URLSearchParams(params));
 const inRange=(n,limit)=>Number.isInteger(n)&&n>=1&&n<=limit;
 function tableRow(id,caption,columns,style='',hint=''){
   const tr=el('tr',null,style);
   const heading=el('th',caption);
   heading.scope='row';
   if(hint)heading.append(el('small',hint));
   tr.append(heading);
   const heads=$(id).parentElement.tHead.rows[0].cells;
   columns.forEach((v,i)=>{
     const cell=el('td',v);
     cell.dataset.label=heads[i+1].textContent;
     tr.append(cell);
   });
   $(id).append(tr);
 }
 function text(node,line,answer=null,diff=false){
   node.replaceChildren();
   line.forEach((v,j)=>{
     const hit=!answer||v===answer[j];
     const span=el('span',pieces[v],hit?'token':'token '+(diff?'diff':'bad'));
     span.title='Token '+(j+1)+' · ID '+v+((hit||diff)?'':' · expected '+pieces[answer[j]]+' (ID '+answer[j]+')');
     node.append(span);
   });
   return node;
 }
 function prose(tokens,truth=null,style='phrase',diff=false){
   return text(el('div',null,style),tokens,truth,diff);
 }
 function actions(id,choices,select){
   for(const [key,title,hint] of choices){
     const button=el('button');
     button.dataset.key=String(key);
     button.append(el('b',title),el('small',hint));
     button.addEventListener('click',()=>select(key));
     $(id).append(button);
   }
 }
 function press(id,value){
   for(const button of $(id).children)button.setAttribute('aria-pressed',String(button.dataset.key===String(value)));
 }
 // The two symbols from each three-byte group occupy the low and high twelve bits.
 function fields(wire){
   const left=[],right=[];
   for(let i=0;i<wire.length;i+=3){
     left.push(wire[i]+256*(wire[i+1]&15));
     right.push((wire[i+1]>>4)+16*wire[i+2]);
   }
   return [left,right];
 }
 function half(w,i){
   const bits=w[2*i]+256*w[2*i+1], sign=bits&32768?-1:1, power=bits>>10&31, fract=bits&1023;
   return sign*(power?1+fract/1024:fract/1024)*2**((power||1)-15);
 }
 function packet(wire,original=null,search=false){
   const box=el('div',null,'packets'),numeric=wire.length===1024||search&&width===1024;
   // Tree packets pair corresponding fields in the two slots. F286 instead packs
   // consecutive fields from one slot and then the next one.
   let values=numeric?null:fields(wire);
   if(search&&!numeric){
     const ordered=values[0].flatMap((v,j)=>[v,values[1][j]]);
     const cut=ordered.length/2;
     values=[ordered.slice(0,cut),ordered.slice(cut)];
   }
   const check=original?fields(original):null;
   for(let slot=0;slot<2;slot++){
     const row=el('div',null,'peek');
     row.append(el('small','Slot '+(slot+1)));
     if(numeric){
       const preview=Array.from({length:3},(_,j)=>half(wire,(search?3:256)*slot+j).toFixed(3));
       row.append(el('span',preview.join('  ')+'  …','physical'));
     }else{
       const codes=el('div',null,'codes');
       values[slot].forEach((v,j)=>{
         const state=check?(check[slot][j]===v?' ok':' wrong'):'';
         const node=el('span',v,'slot'+slot+state);
         node.title='Slot '+(slot+1)+' · group '+(j+1)+(check?' · original ID '+check[slot][j]:'');
         codes.append(node);
       });
       row.append(codes);
     }
     box.append(row);
   }
   return box;
 }

 // The report-order example list separates literal packet collisions from decoder errors.
 const leafNames={
   G1:['F264 G1','1 per slot'],G2:['F264 G2','2 per slot'],G4:['F264 G4','4 per slot'],
   Hard:['F259 Hard','1 per slot'],Mean:['F259 Mean','Continuous'],Vector:['F259 Vector','Continuous']
 };
 const cases=[{key:'shared',rows:[0,32],title:'Shared openings 1 & 2'},
              {key:'start',rows:[0,1],title:'First two report examples'}];
 for(const [k,pairs] of Object.entries(L.examples))pairs.forEach((rows,i)=>{
   cases.push({key:k+'-'+i,rows,title:k+' conflict '+(i+1)+' · rows '+rows.map(r=>fmt(r+1)).join(' and ')});
 });
 const leafMap=new Map(L.rows.map((r,j)=>[r,j]));
 entries('conflict',cases.map(c=>[c.key,c.title]));
 let writer='G1',checkpoint='500';
 function showCourse(){
   press('steps',checkpoint);
   $('course').replaceChildren();
   for(const [arm,history] of Object.entries(matched)){
     const s=history[checkpoint];
     const line=el('div',null,'row');
     const who=el('b',(arm==='Hard'?'F259 ':'F262 ')+arm);
     const track=el('div',null,'bar'), fill=el('i');
     fill.style.width=100*s.pairs/2048+'%';track.append(fill);
     const packets=el('span',fmt(s.pairs)+(s.pairs===1?' packet':' packets'));
     packets.append(el('small','Largest '+pct(s.top)));
     const rate=el('span',pct(s.acc)+' correct');
     rate.append(el('small','Wrong packet '+pct(s.shuffle)));
     line.append(who,track,packets,rate);$('course').append(line);
   }
   label('course-caption',checkpoint==='0'?'Before training, Hard and Spread made the same number of different packets. Neither could read the text yet.':
      'At update '+fmt(+checkpoint)+', Hard used a single packet. Spread used '+fmt(matched.Spread[checkpoint].pairs)+
      ' and copied '+pct(matched.Spread[checkpoint].acc)+' of the tokens.');
 }
 for(const step of ['0','500','2000','5000']){
   const b=el('button',step==='0'?'Before training':fmt(+step));
   b.dataset.key=step;
   b.addEventListener('click',()=>{checkpoint=step;showPair()});
   $('steps').append(b);
 }
 function showPair(){
   const a=L.arms[writer], current=cases[$('conflict').selectedIndex];
   const rows=current.rows.map(r=>leafMap.get(r));
   const words=rows.map(j=>ids(L.ids,j,8)), wires=rows.map(j=>ids(a.wire,j,a.width));
   const reads=rows.map(j=>ids(a.pred,j,8));
   const sameWire=isSame(...wires), sameText=isSame(...reads);
   $('read-pair').replaceChildren();
   rows.forEach((j,k)=>{
     const article=el('article',null,'card');
     const title=el('div',null,'spread');
     title.append(el('b','Source '+(k?'B':'A')),el('small','Row '+fmt(current.rows[k]+1)));
     article.append(title,prose(words[k],words[1-k],'phrase',true));
     const sent=el('div',null,'flow');
     sent.append(el('span',a.width===1024?'Two vectors · first 3 of 256 values each':'Dictionary IDs · '+money(a.width),'case-label'),
                 packet(wires[k]));
     article.append(sent);
     const status=el('div',null,'spread');
     const n=count(words[k],reads[k]);
     status.append(el('b','Reader output'),el('span',n+'/8 correct','pill '+(n===8?'ok':'miss')));
     article.append(status,prose(reads[k],words[k]));
     $('read-pair').append(article);
   });
   const comment=sameWire?'Identical bytes. The reader has no way to distinguish these inputs.':
      sameText?'Different bytes, identical output. The reader did not recover the distinction.':
      'The messages and readings both differ. Check each output against its own input.';
   label('leaf-status',money(a.width)+' per snippet · '+comment);
   $('leaf-stats').replaceChildren();
   for(const key of ['Hard','G1','G2','G4','Mean','Vector']){
     const stat=L.arms[key];
     tableRow('leaf-stats',leafNames[key][0],[money(stat.width),fmt(stat.unique),fmt(stat.clashes),
              pct(stat.count/131072),pct(stat.exact/16384),pct(stat.lookup/16384)],key===writer?'active':'');
   }
   press('writers',writer);
   const args={pair:current.key,reader:writer,update:checkpoint};
   $('open-below').hidden=current.key!=='shared';
   if(current.key==='shared'){
     args.passage=T.leaves.indexOf(current.rows[0])+1;
     $('link-below').setAttribute('href','#tree?reader=Protected&span=8&passage='+args.passage+'&leaf=1');
   }
   showCourse();bookmark('leaf',args);
 }
 actions('writers',Object.entries(leafNames).map(([k,v])=>[k,v[0],money(L.arms[k].width)+' · '+v[1]]),
   key=>{writer=key;showPair()});
 for(const button of $('leaf-jumps').children)button.addEventListener('click',()=>{
   const v=button.dataset.leaf;
   writer=v==='start'?'Hard':v.split('-')[0];
   $('conflict').value=v;
   showPair();
 });
 on('conflict','change',showPair);
 $('conflict').value='G1-0';showPair();

 // At every depth the unrolled blocks represent the very same 64 ID positions.
 const readers={
   Mean:['F263 Mean','Averaged vectors','Each message is two continuous vectors. The model averages contextual values within each half.'],
   Vector:['F263 Vector','Learned requests','Each message is two continuous vectors written by learned requests.'],
   Joint:['F272 Joint','All levels change','Every level stores 12 bytes. The leaf and dictionary kept changing as the same model learned the parent task.'],
   Protected:['F274 Protected','Leaf frozen','Every level stores 12 bytes. The original G4 leaf and its dictionary stayed fixed while a second model learned the upper levels.']
 };
 const spans=[8,16,32,64];
 let block=0, reader='Protected', depth=1;
 entries('destination',Array.from({length:8},(_,i)=>[i,'Leaf '+(i+1)+' · tokens '+(8*i+1)+'–'+(8*i+8)]));
 const jumpRows=[0,1,2,3,12,16,24,111,222,409];
 entries('tree-jump',[['','Choose an example'],...jumpRows.map(j=>{
   const title=Array.from(ids(T.ids,j,64).slice(0,8),v=>pieces[v]).join('').trim();
   return [j,(j+1)+' · '+title.slice(0,32)+'…'];
 })]);
 function traceBranch(){
   const terminal=+$('destination').value, arm=T.arms[reader];
   const entry=arm.levels[depth];
   const base=block*8+terminal;
   const src=ids(T.ids,base,8), predicted=ids(entry.pred,base,8);
   const discrete=Boolean(entry.wire);
   for(let j=0;j<4;j++){
     const nodes=$('level-'+j).querySelectorAll('.nodes span');
     nodes.forEach((node,i)=>node.classList.toggle('chosen',j<=depth&&i===Math.floor(terminal/2**j)));
   }
   $('branch').hidden=depth===0;$('branch-empty').hidden=depth!==0;
   if(depth===0){
     label('branch-empty','These are genuine leaves. Select a parent above to see what happens when the reader has to predict its children.');
   }else{
     const spot=j=>Math.floor(base/2**j);
     const out=$('tree-edge');out.replaceChildren();
     const parent=entry.span;
     const explanation=discrete?
       'Each child has eight dictionary choices. Underlining marks a wrong symbol. Compare the child the writer stored with the one the reader predicted.':
       'We compare each predicted child vector with the real child and its sibling. A cosine closer to 1 means a closer match.';
     label('branch-label','Start at '+parent+' tokens and follow the selected branch. '+explanation);
     if(discrete){
       const origin=el('div',null,'paper');
       origin.append(el('span','Only this '+parent+'-token packet is available for this branch.','case-label'),
                     packet(ids(entry.wire,spot(depth),12)));
       out.append(origin);
     }
     for(let j=depth-1;j>=0;j--){
       const width=spans[j], spotIndex=spot(j), child=arm.levels[j], step=entry.steps[j];
       const edge=el('div',null,'edge'),route=el('div',null,'route');
       const start=(spotIndex%child.packets)*width;
       route.append(el('b',width+' tokens'),el('small',' · '+(start+1)+'–'+(start+width)));
       const left=el('div'),right=el('div');
       if(discrete){
         const actual=ids(child.wire,spotIndex,12), guess=ids(step.wire,spotIndex,12);
         const hit=count(fields(actual).flat(),fields(guess).flat());
         route.append(el('small',hit+'/8 correct'));
         left.append(el('small','Original · reference only'),packet(actual));
         right.append(el('small','Predicted from above'),packet(guess,actual));
       }else{
         const [own,other]=ids(step.pair,spotIndex,2);
         for(const [panel,title,score,average] of [[left,'To original',own,step.hit],[right,'To sibling',other,step.sibling]]){
           panel.append(el('small',title),el('b',score.toFixed(4)),el('small','Report mean '+average.toFixed(4)));
         }
       }
       edge.append(route,left,right);
       out.append(edge);
     }
     const pair=el('div',null,'pair'),original=el('div'),decoded=el('div');
     original.append(el('small','Leaf '+(terminal+1)+' · source'),prose(src));
     decoded.append(el('small','Decoded · '+count(src,predicted)+'/8 correct'),prose(predicted,src));
     pair.append(original,decoded);out.append(pair);
     const last=entry.steps[0];
     if(discrete)out.append(el('div','From this level across all report branches, '+pct(last.hit)+
       ' of leaf symbols and '+pct(last.whole)+' of whole leaf packets came back exactly.','note'));
   }
   bookmark('tree',{passage:block+1,reader,span:entry.span,leaf:terminal+1});
   $('to-tree').setAttribute('href',$('tree-link').getAttribute('href'));
   $('to-leaf').setAttribute('href','#leaf?reader=G4&pair=shared&passage='+(block+1));
 }
 function showTree(){
   $('tree-row').value=$('cost-row').value=block+1;
   $('tree-jump').value=jumpRows.includes(block)?String(block):'';
   press('readers',reader);
   const arm=T.arms[reader],item=arm.levels[depth];
   const src=ids(T.ids,block,64);
   const decoded=ids(item.pred,block,64);
   label('tree-method',readers[reader][2]);
   $('tree-stats').replaceChildren();
   for(let j=3;j>=0;j--){
     const d=arm.levels[j], b=$('level-'+j);
     b.setAttribute('aria-pressed',j===depth);
     const nodes=el('div',null,'nodes');
     nodes.style.gridTemplateColumns='repeat('+d.packets+',minmax(0,1fr))';
     const values=ids(d.pred,block,64), scores=[];
     for(let q=0;q<d.packets;q++){
       const right=count(ids(src,q,d.span),ids(values,q,d.span));
       scores.push(right);
       const shade=right===d.span?'complete':right/d.span>=.75?'':right/d.span>=.45?'medium':'low';
       const s=el('span',right+'/'+d.span,shade);
       s.dataset.part=q;
       s.title='Packet '+(q+1)+' · '+right+' of '+d.span+' subwords';
       nodes.append(s);
     }
     b.setAttribute('aria-label',d.packets+' packets of '+d.span+' tokens each, '+money(d.cost)+
                    ', correct counts '+scores.join(', '));
     b.replaceChildren(el('span',d.packets+' × '+d.span),nodes,el('span',money(d.cost)));
     tableRow('tree-stats',d.packets+' × '+d.span,[money(d.cost),pct(d.accuracy),pct(d.leaf),
       pct(d.complete/2048),fmt(d.unique)+' / '+fmt(d.total),pct(d.donor)],j===depth?'active':'');
   }
   label('tree-score',count(src,decoded)+' / 64 correct here');
   label('tree-cost',item.packets+' × '+money(item.each)+' = '+money(item.cost));
   text($('tree-source'),src);text($('tree-pred'),decoded,src);
   label('depth-info',readers[reader][0]+' · '+pct(item.accuracy)+' of tokens correct across the report · '+
        fmt(item.complete)+' of 2,048 whole passages recovered.');
   traceBranch();
 }
 for(let j=3;j>=0;j--){
   const b=el('button');
   b.id='level-'+j;
   b.addEventListener('click',event=>{
     const part=event.target.dataset.part, span=2**j;
     if(part!==undefined&&Math.floor(+$('destination').value/span)!==+part){
       $('destination').value=+part*span;
     }
     depth=j;showTree();
   });
   $('levels').append(b);
 }
 actions('readers',Object.entries(readers).map(([k,v])=>[k,...v.slice(0,2)]),k=>{reader=k;showTree()});
 on('tree-jump','change',()=>{if($('tree-jump').value!=='')jump(+$('tree-jump').value)});
 on('destination','change',traceBranch);
 // Compare decisions on the same 64 source positions regardless of packet count.
 const catalog={};
 for(const k of ['Mean','Vector','Joint','Protected']){
   const model=T.arms[k];
   for(const rec of model.levels){
     const caption=readers[k][0]+' · '+(rec.span===64?'root':rec.packets+' × '+rec.span);
     catalog[k+rec.span]={...rec,caption};
   }
 }
 for(const [key,record] of Object.entries(R)){
   const caption='F'+record.study+' '+record.arm;
   catalog[key]={...record,caption};
 }
 for(const [name,bytes] of [['Packed',112],['Uint16',128]]){
   catalog[name]={span:64,each:bytes,cost:bytes,leaf:1,accuracy:1,complete:2048,packets:1,
     pred:T.ids,caption:(bytes===112?'Literal IDs · 14 bits':'Literal IDs · 16 bits')};
 }
 const rootCost={
   Sign:'512 signs, 1 bit each.', Ramp:'512 signs, phased in over 10,000 updates.',
   Two:'512 four-way choices, 2 bits each.',
   Hybrid:'256 pairs of consecutive coordinates, each pair using 1 + 2 bits.',
   Trit:'512 values chosen from three options. Five per byte, with a partly filled last byte.',
   Fixed:'64 choices of 12 bits each from a fixed dictionary.',
   Learned:'64 choices of 12 bits each from a dictionary that changed during training.'
 };
 function describe(key,x){
   if(x.arm)return rootCost[x.arm]+' The reader predicts all children from just this root.';
   if(key==='Packed'||key==='Uint16')return 'The source IDs fit exactly at '+(key==='Packed'?'14':'16')+' bits each. No learned reader is needed.';
   const cost=x.each===12?'eight 12-bit choices':'two vectors of 256 numbers at 16 bits each';
   return (x.packets===1?'One root stores ':fmt(x.packets)+' packets each store ')+cost+'.';
 }
 const models=Object.entries(catalog).sort((a,b)=>a[1].cost-b[1].cost);
 for(const side of ['a','b']){
   const id='reader-'+side;
   entries(id,models.map(([key,d])=>[key,d.caption+' · '+money(d.cost)]));
   on(id,'change',showCost);
 }
 const compare=(a,b)=>{$('reader-a').value=a;$('reader-b').value=b;showCost()};
 for(const b of document.querySelectorAll('[data-a]')){
   if(catalog[b.dataset.a]&&catalog[b.dataset.b])b.hidden=false;
   b.addEventListener('click',()=>compare(b.dataset.a,b.dataset.b));
 }
 const bar=(part,cap)=>100*part/cap+'%';
 function bytesPreview(w){
   return Array.from(w.subarray(0,12),v=>v.toString(16).padStart(2,'0')).join(' ')+(w.length>12?' …':'');
 }
 function substitutions(src,read){
   const changes=el('details'), list=el('div',null,'changes');
   const wrong=src.length-count(src,read);
   const heading=el('summary',wrong===1?'See the wrong token':'See '+wrong+' wrong tokens');
   const title=el('div');
   title.append(el('b','No.'),el('b','Source'),el('b',''),el('b','Read'));
   list.append(title);
   src.forEach((value,i)=>{
     if(read[i]===value)return;
     const line=el('div'), display=v=>el('span',JSON.stringify(pieces[v]));
     line.append(el('small',i+1),display(value),el('small','→'),display(read[i]));
     list.append(line);
   });
   changes.append(heading,list);
   return changes;
 }
 function comparison(side,key,src,scale){
   const x=catalog[key], read=ids(x.pred,block,64);
   const box=$('demo-'+side);box.replaceChildren();
   const meter=el('div',null,'price'), fill=el('span'), reference=el('i');
   fill.style.width=bar(x.cost,scale);reference.style.left=bar(112,scale);
   reference.title='112 bytes · original 14-bit IDs';
   meter.append(fill,reference);
   const status=el('div',null,'meta');
   status.append(el('strong',money(x.cost),'cap'),el('b',count(src,read)+' / 64 correct'));
   const hint=el('small',describe(key,x));
   box.append(status,meter,hint,prose(read,src,'story'));
   const bill=el('div',null,'bill');
   for(const [n,title] of [[pct(x.accuracy),'Tokens in full report'],[fmt(x.complete)+' / 2,048','Perfect passages']]){
     const cell=el('div');cell.append(el('strong',n),el('small',title));bill.append(cell);
   }
   box.append(bill);
   if(!isSame(src,read))box.append(substitutions(src,read));
   if(x.wire){
     const sample=ids(x.wire,block,x.cost);
     const details=el('details'), title=el('summary','Inspect bytes');
     const first=el('div',bytesPreview(sample),'physical');
     details.append(title,el('small','First 12 bytes in hexadecimal'),first);
     if(x.arm==='Learned'||x.arm==='Fixed'){
       details.append(el('small','32 choices per slot'),packet(sample));
     }else if(x.each===12){
       details.append(el('small','Dictionary choices in the first packet'),packet(sample.subarray(0,12)));
     }
     box.append(details);
   }
 }
 function showCost(){
   const src=ids(T.ids,block,64);
   const a=$('reader-a').value,b=$('reader-b').value,x=catalog[a],y=catalog[b],max=Math.max(x.cost,y.cost,112);
   text($('cost-source'),src);
   label('price-source',money(T.bytes[block])+' of UTF-8 text · 112 B of packed IDs · 128 B as uint16');
   comparison('a',a,src,max);comparison('b',b,src,max);
   const difference=x.cost-y.cost, diff=x.complete-y.complete;
   const moneyLine=difference===0?'Equal cost at '+money(x.cost)+' per passage.':
      'Reader '+(difference<0?'A':'B')+' uses '+money(Math.abs(difference))+' less per passage.';
   const performance=diff===0?'Both recover the same number of complete passages.':
      'Reader '+(diff>0?'A':'B')+' restores '+fmt(Math.abs(diff))+' more complete passages out of 2,048.';
   label('cost-message',moneyLine+' '+performance);
   $('price-table').replaceChildren();
   for(const [key,d] of models){
     if(![a,b].includes(key)&&!d.arm&&d.span!==64&&key!=='Protected8')continue;
     const chosen=key===a&&key===b?'A+B':key===a?'A':key===b?'B':'';
     tableRow('price-table',d.caption,[money(d.cost),pct(d.accuracy),pct(d.leaf),
         pct(d.complete/2048),fmt(d.complete)],key===a?'active':key===b?'marked':'',chosen);
   }
   bookmark('budget',{passage:block+1,a,b});
   $('to-budget').setAttribute('href',$('budget-link').getAttribute('href'));
 }
 for(const [key,x] of models)if(x.arm){
   tableRow('training',x.caption,[pct(x.baseline),pct(x.accuracy),pct(x.uncut),pct(x.donor),fmt(x.unique),x.constant]);
 }
 if(dictionary){
   $('dictionary-note').hidden=false;
   const line=k=>{
      const v=dictionary.effects[k];
      return sign(v.delta)+' points versus '+k+' ['+v.ci95.map(sign).join(', ')+']';
   };
   label('dictionary-note','F291 repeated the 96-byte Hybrid on a 3090 with two other 96-byte roots. Each has 64 fields of 12 bits. '+
     'The fixed dictionary kept its starting rows. The learned one updated 1,048,576 additional parameters. '+
     'Learned scored '+line('Fixed')+' and '+line('Hybrid')+' with paired 95% intervals. '+
     'It '+(dictionary.decision==='success'?'passed':'missed')+' the joint target for accuracy, pairwise gains, donor sensitivity and field use.');
 }
 function jump(index){
   block=index;
   const next=(block+1)%T.leaves.length;
   cases[0].rows=[T.leaves[block],T.leaves[next]];
   $('conflict').options[0].text='Shared openings '+(block+1)+' & '+(next+1);
   if($('conflict').value==='shared')showPair();
   showTree();showCost();
 }
 compare('Protected8','F280Hybrid');jump(0);

 // Separate address retrieval. The gallery strings are original records, never key decodes.
 const methodNames={Fit:'Fitted',Sample:'Sampled',Sketch:'Random signs'};
 const sizes=[3,12,48,1024];
 let width=48,query=0,pick=null;
 const keyName=(rule,w)=>w===1024?'Raw':rule+(w*8);
 function match(q,record){
   const set=Math.floor(q/4), pos=q%4, correct=S.target[set][pos],rival=S.rival[set][pos];
   const choices=[correct,rival].sort((a,b)=>a-b);
   const cos=ids(record.scores,q,4);
   const verdict=Math.abs(cos[correct]-cos[rival])<=1e-9?'tie':cos[correct]>cos[rival]?'win':'loss';
   return {set,correct,rival,choices,cos,verdict};
 }
 function describeIndex(){
   const n=+$('scale').value;
   const selected=width===1024?48:width;
   const shapes=['Raw',keyName('Fit',selected),keyName('Sketch',selected)];
   const totals=shapes.map(k=>{
     const cost=S.costs[k],payload=cost.bytes_per_key*n;
     return [payload,cost.dictionary+cost.projection,payload+cost.dictionary+cost.projection];
   });
   const top=Math.max(...totals.map(v=>v[2]));
   $('index-bars').replaceChildren();
   for(let i=0;i<shapes.length;i++){
     const line=el('div',null,'distribution');
     const caption=['Original · 1,024 B','Fitted · '+selected+' B','Signs · '+selected+' B'][i];
     const barEl=el('div',null,'distbar');
     const [a,b,total]=totals[i];
     for(const k of [a,b]){
       const fill=el('span');
       fill.style.width=bar(k,top);
       fill.title=money(k);
       barEl.append(fill);
     }
     line.append(el('span',caption),barEl,el('strong',money(total)));$('index-bars').append(line);
   }
   const dict=S.costs[shapes[1]],sketch=S.costs[shapes[2]];
   label('index-note','At '+selected+' bytes, the fitted index first beats the original in size at '+fmt(dict.break_even)+
      ' passages. Its dictionary costs '+money(dict.dictionary)+'. The sign projection costs '+money(sketch.projection)+
      '. All three exclude the same 8,192 bytes of means, model weights, temporary query, index structures and detail storage.');
 }
 function keyExamples(record,rule,result){
   const sketch=rule==='Sketch'&&width!==1024;
   const preview=width===1024?12:width;
   label('key-note',width===1024?'The original key has two 256-number slots. Here are their first three stored values.':
     sketch?'Each bit records a sign. We display the saved bytes in hexadecimal. The similarity is twice the matching fraction of bits minus one.':
     'Each key has '+width*2/3+' dictionary IDs. Position matters. The search looks up each group’s vector and compares the complete reconstructed keys by cosine.');
   const queryBytes=ids(record.keys.q,query,preview);
   const rows=[queryBytes,...result.choices.map(k=>ids(record.keys.p,result.set*4+k,preview))];
   $('key-bytes').replaceChildren(...rows.map((wire,i)=>{
     const row=el('div',null,'example');
     row.append(el('b',['Query','Passage A','Passage B'][i]));
     if(sketch){
       const raw=Array.from(wire,v=>v.toString(16).padStart(2,'0')).join(' ');
       row.append(el('div',raw,'physical'));
       if(i){
         let n=width*8;
         wire.forEach((v,j)=>{for(let m=v^queryBytes[j];m;m>>=1)n-=m&1});
         row.append(el('small',n+' of '+(width*8)+' bits match the query'));
       }
     }else{
       row.append(packet(wire,null,true));
     }
     return row;
   }));
 }
 function retrieve(){
   const task=$('task').value,rule=$('rule').value,models=S.views[task],which=keyName(rule,width);
   press('rates',width);
   $('query').value=query+1;
   text($('question'),ids(S.query,query,16));
   const result=match(query,models[which]);
   const waiting=$('quiz').checked&&pick===null;
   $('key-inspect').hidden=waiting;
   keyExamples(models[which],rule,result);
   $('candidates').replaceChildren();
   for(const [k,q] of result.choices.entries()){
     const yes=q===result.correct, score=result.cos[q];
     const best=result.verdict==='tie'||yes===(result.verdict==='win');
     const item=el('article',null,'card keycard'+(!waiting&&best?' best':''));
     const headline=el('div',null,'headline');
     const name='Passage '+(k?'B':'A');
     headline.append(el('b',name));
     if(!waiting)headline.append(el('span',yes?'Source story':'Close rival','pill '+(yes?'left':'right')));
     const key=el('div',null,'meta');
     key.append(el('span','Cosine '+score.toFixed(4)),el('strong',result.verdict==='tie'?'Tie':best?'Chosen':'',yes?'good':'bad'));
     const meter=el('div',null,'meter'),bar=el('i');bar.style.width=(1+score)*50+'%';meter.append(bar);
     item.append(headline);
     if(!waiting)item.append(key,meter);
     item.append(prose(ids(S.passage,4*result.set+q,64),null,'story'));
     if(waiting){
       const guess=el('button','Choose '+name,'guess');
       guess.addEventListener('click',()=>{pick=q;retrieve();$('search-status').focus({preventScroll:true})});
       item.append(guess);
     }
     $('candidates').append(item);
   }
   const verdict=({win:'Correct',loss:'Wrong passage',tie:'Tied · half credit'})[result.verdict];
   const labelWidth=which==='Raw'?'Original FP16':methodNames[rule];
   const user=pick===null?'':pick===result.correct?'You chose the source story. ':'You chose the rival. ';
   label('search-status',waiting?'Choose the passage that you think supplied the synopsis.':
      user+labelWidth+' · '+money(width)+' per key · '+verdict+
      '. The '+task+' model scores '+pct(models[which].hard)+' across all hard-pair decisions.');
   $('lookup-table').replaceChildren();
   for(const n of sizes){
     const data=models[keyName(rule,n)];
     const ci=n===1024?'Reference':data.ci.map(sign).join(' to ');
     tableRow('lookup-table',money(n),[pct(data.hard),pct(data.four),pct(data.random),
       pct(data.overlap),fmt(data.unique),ci],n===width?'active':'',n===1024?'Original':methodNames[rule]);
   }
   const model=models[which];
   const vs=model.hard-S.lexical;
   const baseline='Matching fragments of three characters scored '+pct(S.lexical)+' on hard pairs. The selected key scored '+
       sign(vs)+' percentage points relative to that simple reference.';
   const votes=which==='Raw'?'':(' Across the hard galleries its similarity scores correlated at '+model.similarity.toFixed(3)+
       ' with the original after centering each gallery. '+pct(1-model.overlap)+' of hard-pair vote weight changed.');
   label('search-fidelity',baseline+votes);
   describeIndex();
   bookmark('search',{query:query+1,task,rule,bytes:width,passages:$('scale').value});
 }
 actions('rates',sizes.map(w=>[w,money(w),w===1024?'Original':fmt(w*8)+' bits']),w=>{width=w;retrieve()});
 for(const id of ['task','rule','scale'])on(id,'change',retrieve);
 on('quiz','change',()=>{pick=null;retrieve()});
 function sample(i){
   pick=null;query=i;$('task').value='Synopsis';$('rule').value='Fit';width=48;retrieve();
 }
 for(const b of document.querySelectorAll('[data-query]'))b.addEventListener('click',()=>sample(+b.dataset.query-1));
 const changed=Array.from({length:512},(_,i)=>i).find(i=>match(i,S.views.Synopsis.Raw).verdict==='win'&&
                                                    match(i,S.views.Synopsis.Fit24).verdict==='loss');
 $('changed').hidden=changed==null;
 on('changed','click',()=>{sample(changed);width=3;retrieve()});
 retrieve();

 // UI state is local. Links restore only explicit, in-range selectors.
 function counter(input){
   const n=input.valueAsNumber;
   if(inRange(n,+input.max)){
     if(input.id==='query'){pick=null;query=n-1;retrieve()}else jump(n-1);
   }else input.value=(input.id==='query'?query:block)+1;
 }
 for(const id of ['tree-row','cost-row','query'])on(id,'change',()=>counter($(id)));
 for(const b of document.querySelectorAll('[data-counter]'))b.addEventListener('click',()=>{
   const target=$(b.dataset.counter),delta=+b.dataset.step;
   if(target.tagName==='SELECT'){
     target.selectedIndex=(target.selectedIndex+delta+target.length)%target.length;
     showPair();
   }else{
     const max=+target.max;
     target.value=(target.valueAsNumber-1+delta+max)%max+1;
     counter(target);
   }
 });
 for(const [k,h] of Object.entries(pins)){
   const li=el('li','F'+k+' · ');
   li.append(el('code',h));
   $('provenance').append(li);
 }
 function restore(){
   const [key,params]=location.hash.slice(1).split('?');
   if(!params)return;
   const args=new URLSearchParams(params);
   const n=k=>Number(args.get(k));
   const valid=(k,x)=>Object.hasOwn(k,args.get(x));
   if(key==='leaf'){
     if(args.get('pair')==='shared'&&inRange(n('passage'),410))jump(n('passage')-1);
     if(valid(leafNames,'reader'))writer=args.get('reader');
     if(valid(matched.Hard,'update'))checkpoint=args.get('update');
     choose('conflict',args.get('pair'));
     showPair();
   }else if(key==='tree'||key==='budget'){
     if(key==='tree'){
       if(valid(readers,'reader'))reader=args.get('reader');
       if(spans.includes(n('span')))depth=spans.indexOf(n('span'));
       if(inRange(n('leaf'),8))$('destination').value=n('leaf')-1;
     }else{
       choose('reader-a',args.get('a'));choose('reader-b',args.get('b'));
     }
     jump(inRange(n('passage'),410)?n('passage')-1:block);
   }else if(key==='search'){
     choose('task',args.get('task'));choose('rule',args.get('rule'));choose('scale',args.get('passages'));
     if(inRange(n('query'),512)){pick=null;query=n('query')-1}
     if(sizes.includes(n('bytes')))width=n('bytes');
     retrieve();
   }else return;
   $(key).scrollIntoView();
 }
 window.addEventListener('hashchange',restore);
 for(const link of document.querySelectorAll('a')){
   link.addEventListener('click',event=>{
     if(event.metaKey||event.ctrlKey||event.altKey||event.shiftKey)return;
     const dest=link.getAttribute('href');
     if(dest===location.hash&&dest.includes('?')){event.preventDefault();restore()}
   });
 }
 restore();
})();
"""


def page(encoded,main='index.html'):
    return (TEMPLATE.replace('__STYLE__',STYLE).replace('__MAIN__',escape(main))
            .replace('__SCRIPT__',SCRIPT).replace('__DATA__',encoded))
