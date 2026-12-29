"""Standalone long-context guide for 2026-12-29-search/index.html.

The local explorers live in the adjacent llm-fundamentals data directory.
Run this file with Python 3 to print the HTML, or call render().
"""
from html import escape

ROOT = 'https://github.com/KintaroAI/research/blob/master/'
SLUGS = (
    'search-routes', 'search-reader', 'search-layers', 'search-groups',
    'attention-replay', 'attention-sharing', 'search-tiled', 'search-speed',
    'attention-budget', 'attention-allocate', 'search-bind', 'search-shift',
    'search-lookup', 'search-suffix', 'search-exception', 'search-transfer',
    'latent-message', 'latent-recipient', 'latent-bits', 'latent-edits', 'latent-pair',
)
# F188 verified.json, arms[method].sparse, first and additional probe per start.
# Each pair gives whole groups out of 96, then correct answers out of 384.
RECALL = (
    ('Key outlier',  'Key',    ((81,366), (84,370), (96,384), (96,384))),
    ('Value outlier','Value',  ((64,336), (61,339), (63,342), (64,344))),
    ('Random',       'Random', ((6,152),  (3,134),  (17,202), (11,198))),
    ('16 means',     'Time16', ((1,135),  (2,126),  (9,157),  (8,163))),
    ('8 means',      'Time8',  ((1,124),  (1,110),  (8,148),  (6,148))),
)


def render():
    rows = []
    for label, arm, scores in RECALL:
        cells = ''.join(
            f'<td data-g="{g}" data-a="{a}"><span>{g}</span>'
            f'<i aria-hidden="true" style="width:{100*g/96:.4f}%"></i></td>'
            for g, a in scores)
        rows.append(f'<tr data-arm="{arm}"><th scope="row">{escape(label)}</th>{cells}</tr>')
    page = HTML.replace('[[rows]]', '\n'.join(rows))
    for i, slug in enumerate(SLUGS, 174):
        url = ROOT + f'llm-fundamentals/{i:05d}-{slug}/README.md'
        page = page.replace(f'[[{i}]]', url)
    return page.replace('[[root]]', ROOT)


HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>What an average can hide · Long context · 29 Dec 2026</title>
<style>
:root{--ink:#152e33;--sub:#466269;--teal:#076950;--line:#c9d7d3;--paper:#f7f8f3;--sea:#e2eee7}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.53 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1120px;margin:auto;padding:24px clamp(14px,4vw,46px) 48px}
header,.top,.actions,nav,.links{display:flex;align-items:center;flex-wrap:wrap;gap:10px 18px}
header,.top{justify-content:space-between}
header{border-bottom:1px solid var(--line);padding-bottom:16px}
h1,h2,h3,p{margin:0}
h1,h2{font-family:Georgia,serif;font-weight:400;letter-spacing:-.038em;line-height:1.08}
h1{font-size:clamp(37px,6.4vw,72px);margin:20px 0 14px}
h2{font-size:clamp(28px,3vw,38px)}
h3{font-size:17px;letter-spacing:-.015em}
.kicker{letter-spacing:.12em;text-transform:uppercase;font-size:12px;font-weight:730;color:var(--teal)}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:3px}
a:hover{text-decoration-thickness:2px}
:focus-visible{outline:3px solid #ac5500;outline-offset:4px}
.lead{max-width:820px;font-size:clamp(17px,2vw,21px);line-height:1.45}
.small,nav,.links{font-size:14px;color:var(--sub)}
.panel{background:white;border:1px solid var(--line);border-radius:16px;margin:26px 0 0;padding:clamp(14px,2.6vw,27px)}
.grid{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr);gap:28px;margin:22px 0}
#metric{font:inherit;color:var(--ink);background:var(--paper);border:1px solid #95b3a9;border-radius:7px;padding:7px 9px;font-size:14px;max-width:100%}
table{border-collapse:collapse;width:100%;table-layout:fixed;text-align:center;font-size:15px}
td,th{padding:5px 6px}
thead{font-size:13px;color:var(--sub)}
thead tr:last-child th{font-weight:normal}
th:first-child[rowspan],tbody th{width:26%;text-align:left}
thead [colspan]:last-child,thead tr:last-child th:nth-child(3),td:nth-child(4){border-left:1px solid var(--line)}
tbody tr{border-top:1px solid #dce6e2}
tbody tr:first-child{color:var(--teal);font-weight:750}
tbody tr:last-child{color:var(--sub)}
td{padding:7px 9px 11px;position:relative}
td:after{content:"";position:absolute;inset:auto 9px 5px;height:5px;background:#e5ecea}
td i{display:block;position:relative;z-index:1;background:#719195;height:5px;top:6px;border-radius:1px}
tr:first-child i{background:var(--teal)}
.explain{border-left:3px solid #84b7a5;padding-left:18px;align-self:center}
.explain p{margin-top:9px}
code{background:var(--sea);color:#104a3e;border-radius:4px;padding:1px 4px}
.actions{border-top:1px solid var(--line);padding-top:14px;font-size:14px;align-items:baseline}
.actions p{flex:1 1 360px;color:var(--sub)}
.transfer{background:var(--sea);padding:16px 18px;border-radius:10px;margin-top:18px}
.transfer p{margin-top:6px;font-size:15px}
#memory .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
#memory .grid p{margin-top:9px;font-size:15px}
#memory .kicker{margin-bottom:6px}
.signal{display:flex;align-items:center;gap:8px;color:var(--teal);margin-top:13px;font-weight:650}
.signal i{display:block;width:64px;height:23px;background:repeating-linear-gradient(90deg,#317b69 0 6px,transparent 6px 8px)}
.signal b{display:block;width:6px;height:23px;background:#ba5a10}
section+section{margin-top:33px}
.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:22px;margin-top:18px}
article{border-top:2px solid #8ca8a3;padding-top:12px}
article p{font-size:15px;margin-top:6px;color:var(--sub)}
.explorer{background:var(--ink);color:white;padding:16px 18px;border-radius:10px;text-decoration:none}
.explorer strong{display:block;font-size:17px}
.explorer span{display:block;margin-top:5px;color:#cde2db;font-size:14px}
.explorer:hover{background:#075d50}
.links{margin-top:16px}
footer{border-top:1px solid var(--line);padding-top:16px;margin-top:28px}
@media(max-width:830px){.grid,.trio,#memory .grid{grid-template-columns:1fr;gap:16px}.explain{padding-left:13px}.trio{gap:12px}}
@media(max-width:500px){main{padding-top:16px}.panel{padding:14px 10px}table,thead{font-size:12px}
th,td{padding-left:2px;padding-right:2px}th:first-child[rowspan],tbody th{width:29%}
td:after{left:2px;right:2px}.grid{margin-top:14px}.explain{font-size:15px}nav,.links{gap:8px 13px}}
</style>
</head>
<body>
<main>
<header><div class="kicker">Long context &nbsp; / &nbsp; 29 Dec 2026</div>
<nav aria-label="Within this guide"><a href="#recall">Recall</a><a href="#cost">Tradeoffs</a><a href="#memory">Memory</a><a href="#explore">Explorers</a></nav></header>
<h1>What an average can hide</h1>
<p class="lead">Two small Transformers had to remember which digit went with each letter. Keeping one unusual key separate from the average helped them solve <strong>81–96</strong> of 96 groups. Keeping a random key separate gave <strong>3–17</strong>.</p>
<section class="panel" id="recall" aria-labelledby="what">
<div class="top"><h2 id="what">Which detail should survive?</h2>
<select id="metric" aria-label="Choose recall measure"><option value="g">Complete groups out of 96</option><option value="a">Correct answers out of 384</option></select></div>
<div class="grid"><div>
<table aria-label="F188 sparse recall by method, model start and probe">
<thead><tr><th rowspan="2" scope="col">Summary</th><th colspan="2" scope="colgroup">Model 1461</th><th colspan="2" scope="colgroup">Model 1462</th></tr>
<tr><th scope="col">First</th><th scope="col">Extra</th><th scope="col">First</th><th scope="col">Extra</th></tr></thead>
<tbody>[[rows]]</tbody></table>
<p class="small" id="note" aria-live="polite">Each bar spans up to 96 groups. A group counts only if all four answers are correct.</p>
</div><div class="explain"><h3>One complete group</h3>
<p>Hide <code>@A5</code> and <code>@B2</code> among 2,048 bytes. Ask for A, then B. Swap the digits and ask both questions again. The correct answers are <strong>5, 2, 2, 5</strong>.</p>
<p>Sparse attention reads some regions in full and summarizes the rest. Divide each summarized region into eight spans. In each span save the token whose key is farthest from the mean key. Keep its value too. Average the rest and weight that entry by its count.</p>
</div></div>
<div class="actions"><p>The first four methods use 16 entries per skipped region. The value outlier uses distance from the mean value. Both models were adapted to this synthetic task and frozen. The two test sets use digits and capitals that stand out among lowercase filler.</p>
<a href="[[188]]">F188 report ↗</a></div>
<div class="transfer"><h3>Does this help on ordinary stories?</h3>
<p>Yes. With the original models before task adaptation, keeping the unusual key beat 16 means and random exceptions on <strong>all 32 TinyStories passages</strong> at equal slot counts. Loss fell by 0.00982 and 0.00552 bits per byte compared with 16 means.</p>
<p>Full attention still predicted better by 0.030 and 0.034 bits per byte. The exception method took <strong>2.80× and 3.05× as long</strong> as full attention in one timed pass per model on an RTX 4090. <a href="[[189]]">F189 report ↗</a></p></div>
</section>
<section id="cost" aria-labelledby="tradeoffs">
<h2 id="tradeoffs">Where the result stops</h2>
<div class="trio">
<article><h3>First, check the reader</h3>
<p>Even with full attention, the original fits scored zero complete groups. With half the previous byte’s embedding added at each input, both adapted models reached 96/96. A two-byte delay also worked on one start. <a href="[[184]]">F184</a> · <a href="[[185]]">F185</a></p></article>
<article><h3>More work can help</h3>
<p>Using eight means, model 1462 solved 71/96 groups per probe after restoring full attention for the last byte. Recomputing 32 positions in every layer raised that to 76 and 73. Stopping at 99% confidence missed 19 and 24 wrong answers. <a href="[[186]]">F186</a> · <a href="[[187]]">F187</a></p></article>
<article><h3>Speed is a separate test</h3>
<p>A simpler tree saved 4.24% in prompt time at 32,768 bytes on one RTX 4090. It used more memory and added 0.067 bits per byte of loss at 8,192 bytes. The outlier method keeps all the original data and pays extra to find exceptions. <a href="[[181]]">F181</a></p></article>
</div>
</section>
<section class="panel" id="memory" aria-labelledby="learned">
<p class="kicker">Learned summaries</p>
<h2 id="learned">Can one vector tell us what happened?</h2>
<div class="grid">
<div><h3>Restore eight states in order</h3>
<div class="signal" aria-hidden="true"><i></i> → <b></b> → <i></i></div>
<p>We let a small encoder learn what to keep. It read eight consecutive states from layer two of one frozen text model and sent one vector to a decoder that rebuilt all eight. Each vector holds 256 numbers.</p>
<p>With learned input positions, reconstruction error fell to <strong>4.06%</strong> of a constant predictor’s squared error. Without them it was <strong>33.63%</strong>. A decoder given the average reached 43.70%. <a href="[[190]]">F190 report ↗</a></p>
<p class="small">At completed group boundaries, the restored states gave the same next-byte choice as the original model 86.72% of the time. Loss rose by 0.287 bits per byte.</p></div>
<div class="explain"><h3>Can a second reader recover the text?</h3>
<p>Yes, with supervision. A new decoder learned to read eight bytes from the frozen encoder’s message. We tested strings absent from both stages’ training text.</p>
<p>It recovered <strong>98.51%</strong> of individual bytes and got all eight right in <strong>1,958 of 2,179 groups (89.86%)</strong>. Removing learned input positions gave 96 exact groups. Averaging gave nine. Swapping messages gave zero.</p>
<p class="small">The original language model may have seen these strings. Whether a shared language could emerge spontaneously remains open. <a href="[[191]]">F191 report ↗</a></p></div>
</div>
<div class="transfer"><h3>How small can the message get?</h3>
<p>At <strong>four bits per number</strong>, a message shrank from 1,024 to <strong>128 bytes</strong>. On the same unseen strings the reader recovered 98.02% of bytes and 86.51% of complete groups. At two bits, 89.78% of bytes survived but only 42.22% of groups did.</p>
<p>Four bits was the smallest tested format that passed both state reconstruction and text recovery. Three bits remain untested. The shared tables add 2,048 bytes in total. Both readers still compute at full precision. <a href="[[192]]">F192 report ↗</a></p></div>
<div style="margin:18px 0"><h3>Can two edits combine?</h3>
<p style="font-size:15px;margin-top:6px">Start with <code>big cat.</code> and edit its full-precision message. Add two changes estimated from other phrases, one for <code>big → red</code> and one for <code>cat → dog</code>. Can the reader recover <code>red dog.</code> including the period?</p>
<p style="font-size:15px;margin-top:6px">The unedited reader scored only <strong>24.61%</strong> on <code>big cat.</code> Replacing <code>big</code> with <code>new</code> fixed that pairing, but <code>new dog.</code> then scored <strong>15.92%</strong>. Both tests stopped before edits. <a href="[[194]]">F194 ↗</a> · <a href="[[193]]">F193 ↗</a></p></div>
<div class="actions"><p><strong>What shrank?</strong> The four-bit message is 64× smaller than the 8,192 bytes of contextual states, yet 16× larger than the eight raw text bytes. The states also carry earlier context. Savings for a whole model’s attention cache remain untested.</p>
<a href="[[root]]LEARNED_SUMMARIES.md">Memory as a language ↗</a></div>
</section>
<!-- Additional reports can be inserted here. -->
<section id="explore" aria-labelledby="open">
<h2 id="open">Explore the original reads</h2>
<div class="trio">
<a class="explorer" href="../llm-fundamentals/exp_00174/001_routes/comparison.html"><strong>01 &nbsp; Follow a branch →</strong><span>See how a query chooses older 32-byte blocks and what happens to skipped regions.</span></a>
<a class="explorer" href="../llm-fundamentals/exp_00178/001_replay/comparison.html"><strong>02 &nbsp; Inspect a matrix →</strong><span>Compare exact and approximate attention weights for the same recorded tokens.</span></a>
<a class="explorer" href="../llm-fundamentals/exp_00182/001_budget/comparison.html"><strong>03 &nbsp; Set a read budget →</strong><span>Open up to 248 older blocks. At full budget the saved head’s answer returns to numerical precision.</span></a>
</div>
<p class="small" style="margin-top:14px">These examples replay TinyStories queries. A saved row can recover its exact answer because all the original keys and values are still available. The synthetic recall test above measures a different task.</p>
<div class="links"><strong>Research notes</strong>
<a href="[[root]]LONG_CONTEXT.md">Long-context methods</a>
<a href="[[root]]ATTENTION_REPLAY.md">Run offline replay</a>
<a href="[[root]]ATTENTION_BUDGETS.md">Read budgets and still scenes</a></div>
</section>
<footer class="small">More reports on GitHub ·
<a href="[[174]]">F174 routes</a> · <a href="[[175]]">F175 reader</a> · <a href="[[176]]">F176 layers</a> · <a href="[[177]]">F177 grouping</a> · <a href="[[178]]">F178 replay</a> · <a href="[[179]]">F179 sharing</a> · <a href="[[180]]">F180 tiles</a> · <a href="[[182]]">F182 budgets</a> · <a href="[[183]]">F183 allocation</a>
</footer>
</main>
<script>
const metric = document.querySelector('#metric');
function refresh(){
  const groups = metric.value === 'g';
  const max = groups ? 96 : 384;
  for(const td of document.querySelectorAll('#recall td[data-g]')){
    const n = Number(td.dataset[metric.value]);
    td.querySelector('span').textContent = n;
    td.querySelector('i').style.width = (100*n/max)+'%';
  }
  document.querySelector('#note').textContent = groups ?
    'Each bar spans up to 96 groups. A group counts only if all four answers are correct.' :
    'Each bar spans up to 384 questions. An incorrect answer costs just one point here.';
}
metric.addEventListener('change', refresh);
refresh();
</script>
</body>
</html>
"""


if __name__ == '__main__':
    print(render(), end='')
