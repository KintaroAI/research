"""F141. Offline, text-free timeline explorer of the first return and its paired probes."""
import json
from pathlib import Path
import sys

import numpy as np


LOG = np.log(2.)


def windows(cost, entropy):
    """The loss window stops before this prediction. Entropy can include it."""
    avg = np.lib.stride_tricks.sliding_window_view
    return np.stack([avg(cost, 32, axis=-2)[..., :96, :, :].mean(-1, dtype=float),
                     avg(entropy, 16, axis=-2)[..., 17:, :, :].mean(-1, dtype=float)], axis=-1)


def calibrate(z):
    history = windows(z['raw'][:64], z['entropy'][:64])
    centers = history.mean((0, 1))
    spreads = history.std((0, 1), ddof=1)
    peak = ((history-centers)/spreads).max(1)
    statistics = np.stack([peak[..., 0], peak.max(2)], axis=-1)
    thresholds = np.sort(statistics, axis=0)[-19:-17].mean(0)
    np.testing.assert_array_equal((statistics > thresholds).sum(0), 18)
    return centers, spreads, thresholds


def losses(raw, routes):
    """Reconstruct each scored forecast from the route, resetting odds on every call."""
    paid = np.empty_like(routes, dtype=float)
    for i, route in enumerate(routes):
        stops = np.r_[0, 1+np.flatnonzero(route[:-1] != route[1:]), 96]
        for begin, end in zip(stops[:-1], stops[1:], strict=True):
            part = raw[32+begin:32+end]
            reader = route[begin]
            if reader == 2:
                a, b = part.cumsum(0, dtype=float).T
                paid[i, begin:end] = np.diff(LOG-np.logaddexp(-a, -b), prepend=0.)
            else:
                paid[i, begin:end] = part[:, reader]
    return paid / LOG


def example(z, calibration, routes, flags, index=None):
    center, sd, cuts = calibration
    if index is None:
        raw, entropy = z['splice_raw'], z['splice_entropy']
    else:
        raw, entropy = z['raw'][index], z['entropy'][index]
    signals = (windows(raw, entropy)-center)/sd
    busy = int(z['busy'])
    np.testing.assert_array_equal(routes[0], 2)
    tracks = np.choose(routes, [busy, 1-busy, 2])  # 0 means busy even when reader one was busier
    # Recompute only the checks made while solo, including the alerting prediction.
    for mode, route in enumerate(routes[2:]):
        active, eligible = busy, 0
        for j, reader in enumerate(route):
            if j and route[j-1] == 2:
                if reader == 2:
                    continue
                active, eligible = reader, j+16
            err, unc = signals[j, active]
            gate = cuts[active, mode]
            call = j >= eligible and (err > gate or (mode and unc > gate))
            assert bool(call) == (reader == 2)
            if mode:
                assert flags[j] == (call and err <= gate)
    loss = losses(raw, routes)
    work = 128 + ((routes == 2)*np.arange(33, 129)).max(1)
    info = dict(route=[''.join(map(str, row)) for row in tracks],
                flags=np.flatnonzero(flags).tolist(), work=work.tolist(),
                blocks=loss.reshape(4, 3, 32).sum(2).tolist(),
                signals=signals[:, [busy, 1-busy]].transpose(1, 2, 0).round(7).tolist())
    return info, loss


def event_counts(routes, entropy_only, mask):
    """Count actual invitations and extra invitations separately. Ignore Always."""
    dual = routes[mask][:, 1:] == 2
    starts = dual & ~np.pad(dual[:, :, :-1], ((0, 0), (0, 0), (1, 0)))
    n = starts.sum(2)
    return dict(n=len(n), invited=(n > 0).sum(0).tolist(), reopened=(n > 1).sum(0).tolist(),
                extra=(n - (n > 0)).sum(0).tolist(), flags=int(entropy_only[mask].sum()))


def collect(folder):
    summary = json.loads((folder/'summary.json').read_text())
    with np.load(folder/'schedule.npz') as f:
        mixed = (~f['play_A']).astype(int)
        changed = f['changed'][:, 64:]
    with np.load(folder/'scores.npz') as f:
        scores = {k: f[k] for k in f}
    first = changed.argmax(1)
    main = scores['routes']
    assert main.shape == (96, 2, 256, 4, 96)
    episodes = []
    for e, m in enumerate(mixed):
        records = []
        for lane in (m, 1-m):
            key = e, lane, first[e]
            with np.load(folder/f"{e:02}{'AB'[lane]}.npz") as z:
                calibration = calibrate(z)
                busy = int(z['busy'])
                cuts = calibration[2][[busy, 1-busy]]
                regular, loss = example(z, calibration, main[key], scores['entropy_only'][key], first[e]+64)
                np.testing.assert_allclose(loss.mean(1), scores['bpc'][key][:4], rtol=0, atol=1e-7)
                np.testing.assert_array_equal(regular['work'], scores['forecasts'][key])
                stitch, cross_loss = example(z, calibration, scores['splice_routes'][e, lane],
                                             scores['splice_entropy_only'][e, lane])
                np.testing.assert_allclose(cross_loss, scores['splice_loss'][e, lane, :4], rtol=0, atol=1e-5)
                assert all(a[:32] == b[:32] for a, b in zip(regular['route'], stitch['route'], strict=True))
                records.append((regular, stitch, cuts, busy))
        (play, ps, cuts, busy), (story, sp, other, same) = records
        np.testing.assert_array_equal(cuts, other)
        assert busy == same
        episodes.append(dict(t=int(first[e]+65), busy=busy, cuts=cuts.tolist(), items=[play, story, sp, ps]))
    indices = np.arange(96)
    flags = scores['entropy_only']
    counts = {}
    for label, mask in [('First', changed & (changed.cumsum(1) == 1)),
                        ('Later', changed & (changed.cumsum(1) > 1)),
                        ('Story', ~changed), ('Plain', np.ones_like(changed))]:
        lane = 1-mixed if label == 'Plain' else mixed
        counts[label] = event_counts(main[indices, lane], flags[indices, lane], mask)
    groups = {s: summary['groups'][s] for s in ('all', '2702', '2703')}
    np.testing.assert_allclose(np.mean([np.sum(e['items'][0]['blocks'], axis=1)/96 for e in episodes], axis=0),
                               groups['all']['First'][:4], rtol=0, atol=1e-7)
    return dict(episodes=episodes, counts=counts, groups=groups, timing=summary['timing'],
                recovery=summary['recovery'])


def render(folder):
    packed = json.dumps(collect(folder), allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return PAGE.replace('@@DATA@@', packed)


PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>F141 · When should a second reader return?</title>
<style>
:root{--ink:#182c35;--muted:#496069;--rule:#d5dedb;--soft:#f3f5f1;--card:#fffef9;
--busy:#486981;--quiet:#007664;--duo:#9a548e;--warm:#ae4611;--gold:#eeaf36;--name:106px}
*{box-sizing:border-box}
body{margin:0;background:var(--soft);font:16px/1.52 system-ui,sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{max-width:1090px;margin:auto;padding:clamp(14px,3.2vw,40px)}
nav,.line,.links,.controls,.key{display:flex;align-items:center;flex-wrap:wrap;gap:.6rem 1rem}
nav,.line{justify-content:space-between}
nav{border-bottom:1px solid var(--ink);padding-bottom:.9rem}
a{color:inherit;text-underline-offset:3px}
.tag,nav{font:600 .83rem/1.4 ui-monospace,monospace;letter-spacing:.07em;text-transform:uppercase}
.tag{color:var(--quiet);margin-bottom:.5rem}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(1.8rem,3.7vw,2.65rem)/1.1 Georgia,serif;letter-spacing:-.025em}
h1{font-size:clamp(2.6rem,6vw,4.15rem);margin:.55em 0 .24em}
h3{font-size:1.04rem}
p{max-width:84ch;margin:.6rem 0}p:last-child{margin-bottom:0}
section{margin-top:3.3rem;scroll-margin-top:.9rem}
.lead{font-size:1.13rem;line-height:1.52}
.note,.key,footer{font-size:.89rem;color:var(--muted)}
.box{padding:clamp(.9rem,2.5vw,1.55rem);border:1px solid var(--rule);border-radius:.88rem;background:var(--card);margin-top:1.1rem}
.split{display:grid;grid-template-columns:1fr 1fr;gap:1.1rem 1.6rem}
.split>*{min-width:0}
.mast{background:#153840;color:#fcfbf4;border:0}
.mast .note{color:#b9d7d4}
.mast th,.mast td{border-color:#3e5a60}
.mast .line{margin-bottom:.8rem}
.mast th[scope=row]{color:#9ce3cd}
table{width:100%;text-align:right;border-collapse:collapse;font-size:.93rem}
th,td{border-bottom:1px solid var(--rule);padding:.48em .3em}
th{font-weight:620}th:first-child{text-align:left;padding-left:0}th:last-child,td:last-child{padding-right:0}
td{white-space:nowrap}
.bad{color:var(--warm);background:#ffecd8;font-weight:650}
.good{color:var(--quiet);font-weight:650}
button,select,input{font:600 .91rem/1.3 system-ui,sans-serif;accent-color:var(--quiet);color:var(--ink)}
button,select{cursor:pointer;padding:.48rem .64rem;border:1px solid #93a5a2;background:var(--card);border-radius:.45rem;max-width:100%}
button:disabled{opacity:.5;cursor:default}
button:not(:disabled):hover,select:hover{background:#e0f0ed}
button[aria-pressed=true],button[aria-pressed=true]:hover{background:var(--ink);color:white;border-color:var(--ink)}
:focus-visible{outline:3px solid var(--warm);outline-offset:3px}
.controls{gap:.4rem}
#samples{display:grid;grid-template-columns:repeat(4,1fr);gap:.4rem;margin:.75rem 0 1rem}
#samples button{line-height:1.25}
#actions{margin-top:.7rem}
#actions button{font-size:.82rem}
#identity{font:1.44rem/1.2 Georgia,serif}
#plot{position:relative;touch-action:pan-y;cursor:crosshair;margin-top:.1rem}
.track{display:grid;grid-template-columns:var(--name) minmax(0,1fr);align-items:center;padding:.25rem 0;font-size:.94rem}
.bar{position:relative;height:25px;display:flex;border-radius:4px;overflow:hidden}
.bar i{display:block}
.key i,.dot{display:inline-block;height:.7rem;width:.7rem;margin-right:.4rem;vertical-align:middle;border-radius:2px}
.busy{background:var(--busy)}.quiet{background:var(--quiet)}.both{background:var(--duo)}
.call,.swap,.flag{position:absolute;top:0;transform:translateX(-50%);width:3px;height:100%;background:#fff;outline:1px solid #183339}
.swap{width:0;height:0;top:8px;border:5px solid transparent;border-left:7px solid white;outline:none;background:none;filter:drop-shadow(0 0 1px var(--ink));transform:translateX(-15%)}
.flag{background:var(--gold)}
#crosshair,#jump{position:absolute;top:0;bottom:0;width:0;pointer-events:none;z-index:5}
#crosshair{border-left:2px solid var(--ink);box-shadow:1px 0 0 white}
#jump{border-left:2px dashed var(--warm);z-index:4}
#axis{margin-left:var(--name);display:grid;grid-template-columns:1fr 1.4fr .6fr;font-size:.82rem;line-height:1.25;color:var(--muted)}
#axis div{padding-bottom:.32rem}
#axis .change{color:var(--warm);font-weight:bold}
#axis div:last-child{text-align:right}
#chart{width:100%;height:116px;background:#f0f3ee;border-radius:4px}
.key{margin:.72rem 0;gap:.4rem .9rem}
#scrub{width:100%;margin:0}
#status{border-left:4px solid var(--quiet);background:#e0f1eb;margin:.85rem 0;padding:.9rem}
#status p{font-size:.94rem;margin:.3em 0}
#events button{font-size:.83rem}
#case{border-top:1px solid var(--rule);margin-top:1rem;padding-top:.85rem}
#catch{margin-top:1.4rem}
#cases .note{margin-top:.6rem}
#signals{display:flex;flex-wrap:wrap;align-items:center;gap:.55rem}
summary{cursor:pointer;color:var(--quiet);margin-top:1rem;font-weight:650}
footer{margin-top:2rem;padding-top:.8rem;border-top:1px solid var(--rule)}
@media(max-width:875px){.split{grid-template-columns:1fr}}
@media(max-width:610px){
 :root{--name:83px}
 body{font-size:.95rem}.box{padding:.8rem .65rem}
 nav{font-size:.75rem}.links{gap:.7rem}
 .lead{font-size:1rem}
 #samples{grid-template-columns:1fr 1fr}
 button,select,.key,#axis,.track{font-size:.8rem}
 .bar{height:22px}
 table{font-size:clamp(.68rem,3.1vw,.91rem);line-height:1.35}
 td,th{padding:.57em .15em}
 #status{padding:.67rem}
 #status p{font-size:.86rem}
 .tag,nav{letter-spacing:.025em}
}
</style>
</head>
<body><main>
<nav><span>F141 &nbsp; / &nbsp; Language</span>
<div class="links"><a href="#cases">Timelines</a><a href="#recovery">Recovery</a><a href="#results">Scores</a></div></nav>
<h1>When should a second reader return?</h1>
<p class="lead">A Transformer can ask a partner for help when recent predictions go wrong. Can it ask sooner by noticing its own uncertainty before the next character arrives?</p>
<div class="box mast">
<div class="line"><h3>First use and everyday cost</h3><span class="note">96 paired episodes · Two starting seeds</span></div>
<table><thead><tr><th>Rule</th><th>First play</th><th>Mixed stream</th><th>CPU time saved</th></tr></thead><tbody id="overview"></tbody></table>
<p class="note">Lower loss in bits per character is better. First play means the first return of Shakespeare in each episode, before any new update on that text. Mixed includes the plays and 23,808 ordinary stories. CPU savings compare prediction time with Always in this run.</p>
</div>
<div class="split" style="margin-top:1.1rem">
<div><h3>Two existing rules</h3>
<p><b>Always</b> mixes both readers throughout. <b>Second</b> calls for help after 32 characters if loss is high, or checks again at 64 after a skip. Once a reader wins, it finishes alone.</p></div>
<div><h3>Two ways to reopen competition</h3>
<p><b>Error</b> watches the previous 32 outcomes. <b>Confidence</b> also watches the entropy of 16 forecasts, including the current one. Either signal can wake the other reader.</p></div>
</div>

<section id="cases">
<div class="tag">01 / Inspect a passage</div>
<h2>Who predicted each character?</h2>
<p>Each episode has one first play and a paired story. Switch to a joined example to see what happens when the source changes at character 65. The same weights predict all four examples.</p>
<div class="box">
<div class="line"><div class="controls">
<button id="prev" aria-label="Previous episode">←</button>
<select id="episode" aria-label="Episode"></select>
<button id="next" aria-label="Next episode">→</button>
</div><div class="links"><span id="source" class="note"></span><a href="#cases" id="link">Link to view</a></div></div>
<div id="samples" role="group" aria-label="Passage"></div>
<div class="line"><h3 id="identity"></h3>
<div id="signals"><label for="watch">Inspect</label>
<select id="watch"><option value="3">Confidence</option><option value="2">Error</option></select></div></div>
<div id="actions" class="controls">
<button id="reopen">Next reentry</button><button id="swap">Next switch</button>
<button id="flag">Next entropy-only call</button>
<button id="best">Largest gain</button><button id="worst">Largest loss</button>
</div>
<p id="explain" class="note"></p>
<div id="axis"></div>
<div id="plot">
<div id="tracks"></div>
<div class="track"><span id="scale"></span><svg id="chart" viewBox="0 0 960 116" preserveAspectRatio="none" role="img" aria-label="Signals relative to the cutoff"></svg></div>
<div id="jump"></div><div id="crosshair"></div>
</div>
<div class="track"><label for="scrub" id="position"></label><input type="range" min="33" max="128" id="scrub" value="33"></div>
<div class="key"><span><i class="busy"></i>Busy alone</span><span><i class="quiet"></i>Quiet alone</span><span><i class="both"></i>Both</span>
<span>│ Call</span><span><i style="background:var(--gold)"></i>Entropy alone</span><span>▷ Switch</span></div>
<div class="key"><span><i style="background:var(--busy)"></i>Past loss</span><span id="entkey"><i style="background:var(--warm)"></i>Entropy</span><span>– – Cutoff</span></div>
<p class="note">Select a target on the tracks or use the slider. Positive values cross the cutoff. Gaps show times the rule did no check, including 16 solo predictions after a release.</p>
<div id="status" aria-live="polite"></div>
<div class="controls" id="events"></div>
<div id="case"><h3>Cost by block</h3>
<table><thead><tr><th>Rule</th><th>33–64</th><th>65–96</th><th>97–128</th><th>Work</th></tr></thead><tbody id="blocks"></tbody></table>
<p class="note">Loss is in total bits per block. Work counts forecasts on the whole passage, including the initial 32 targets and all catch-up. Each reader keeps its own cached state when paused.</p></div>
<details><summary>How does a reader win?</summary>
<p>Both start each competition with equal shares. The reader assigning more probability to the observed character gains weight on the next prediction. The winner on the 32 characters just before the call must also lead by eight bits on the new observations. Both predict the crossing character.</p>
<p>Busy won more of the last 1,024 updates before this experiment. Quiet rarely trained on those stories. A switch here means a different reader actually takes over the next solo prediction. A reentry means a new call after an earlier release.</p></details>
</div>
</section>
<section id="recovery">
<div class="tag">02 / Diagnostic · No learning</div>
<h2>What happens at an abrupt change?</h2>
<p>We swapped the last 64 targets of each pair. The rules received no notice. The artificial join itself may cause surprise, so these examples are separate from the main scores.</p>
<div class="split" id="directions"></div>
<p class="note">Incoming means Quiet for a shift to Shakespeare and Busy for a shift to stories. Active includes shared predictions. Solo requires at least one prediction alone. Reentry counts passages with a repeat call on or after 65 following an earlier release. A reader already active at 65 has no delay.</p>
</section>
<section id="results">
<div class="tag">03 / All natural passages</div>
<div class="line"><h2>How well did each rule work?</h2>
<select id="group" aria-label="Starting seed"><option value="all">Both seeds</option><option>2702</option><option>2703</option></select></div>
<div class="box">
<h3>Extra loss against Always</h3>
<table><thead><tr><th>Sample</th><th>Always</th><th>Second</th><th>Error</th><th>Confidence</th></tr></thead><tbody id="quality"></tbody></table>
<p class="note">Always shows absolute bits per character. The other columns show differences. For each seed separately, orange marks an increase above 0.03 on the four tested groups. Pooled scores and the mixed average are descriptive.</p>
<p class="note" id="challenge"></p>
<div class="split" id="catch"><div>
<h3>Forecasts saved vs Always</h3>
<table><thead><tr><th>Stream</th><th>Second</th><th>Error</th><th>Confidence</th></tr></thead><tbody id="work"></tbody></table>
<p class="note">Require at least 35% savings in both streams on each seed. Calibration matched the opportunity to call on 18 of the first 64 stories, separately for each reader and continuous rule. Actual costs can differ.</p>
</div><div>
<h3>CPU time · Both seeds</h3>
<table><thead><tr><th>Sample</th><th>Always</th><th>Second</th><th>Error</th><th>Confidence</th></tr></thead><tbody id="clock"></tbody></table>
<p class="note">Milliseconds per passage. Require at least 10% less prediction time on mixed and plain streams across both runs. This page shows one run. First and paired times were sampled separately.</p>
</div></div></div>
<div class="box">
<h3>How often did competition reopen? · Both seeds</h3>
<p id="lead"></p>
<p class="note">Each cell shows passages with a second or later call divided by passages with any call. The last column counts individual Confidence calls triggered by entropy alone.</p>
<table><thead><tr><th>Sample</th><th>Error</th><th>Confidence</th><th>Entropy only</th></tr></thead><tbody id="counts"></tbody></table>
</div>
</section>
<footer><p>The 96 episodes share twelve pairs of Transformers from two starting seeds. All rules shared the same learning history. Separately from prediction, both readers scored every training passage and the better one received one update. Prediction savings leave training work unchanged.</p>
<p><a href="#cases">Return to timelines</a></p></footer>
</main>
<script>
'use strict';
const data=@@DATA@@;
const el=id=>document.getElementById(id),{groups,timing,episodes,counts,recovery}=data;
const methods=['Always','Second','Error','Confidence'],names=['Busy','Quiet','Both'];
const samples=['First play','Paired story','Story → play','Play → story'];
const kinds={First:'First play',Later:'Later plays',Story:'Mixed stories',Plain:'Plain stories',Mixed:'Mixed total'};
const num=x=>x.toLocaleString('en-US'),pct=x=>(100*x).toFixed(2)+'%',pad=x=>String(x).padStart(2,'0');
const signed=(x,n=5)=>(x>0?'+':'')+x.toFixed(n),sum=a=>a.reduce((x,y)=>x+y,0);
const row=(label,values)=>'<tr><th scope="row">'+label+'</th>'+values.join('')+'</tr>';
const cell=(x,bad=false)=>'<td'+(bad?' class="bad"':'')+'>'+x+'</td>';
const table=(headers,body)=>'<table><thead><tr>'+headers.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+body+'</tbody></table>';
const controls=el('episode'),watch=el('watch'),slider=el('scrub'),group=el('group');
function overview(){
 const g=groups.all;
 el('overview').innerHTML=methods.map((m,i)=>row(m,[
   cell(g.First[i].toFixed(5)),cell(g.Mixed[i].toFixed(5)),cell(i?pct(timing.Sparse.saved[i]):'—')])).join('');
 el('clock').innerHTML=Object.entries({Sparse:'Mixed',Plain:'Plain',First:'First play',Matched:'Paired'}).map(([k,label])=>
   row(label,timing[k].ms.map((v,i)=>cell(v.toFixed(2),i>0&&['Sparse','Plain'].includes(k)&&timing[k].saved[i]<.1)))).join('');
 el('counts').innerHTML=Object.entries(counts).map(([k,v])=>
   row(kinds[k],[1,2].map(j=>cell(num(v.reopened[j])+' / '+num(v.invited[j]))).concat(cell(num(v.flags))))).join('');
 const a=g.activity.First;
 el('lead').textContent='Confidence called earlier than Error on '+a.earlier+' of 96 first plays. Entropy alone triggered '+
   a.entropy_earlier+' of these earlier first calls. Confidence called later on '+a.later+' first plays. A reader with no call waits through the end.';
 for(const [k,tag] of [[2,'StoryToPlay'],[3,'PlayToStory']]){
   const d=recovery[tag];
   const rows=methods.map((m,i)=>row(m,[cell(d.bpc[i].toFixed(4)),cell(96-d.active.missed[i]),
     cell(96-d.solo.missed[i]),cell(d.reopened[i])])).join('');
   const wait=methods.map((m,i)=>row(m,[cell(d.active.wait[i].toFixed(2)),
     cell(d.solo.wait[i].toFixed(2)),cell(d.ongoing[i]),cell(d.incoming_switches[i])])).join('');
   el('directions').insertAdjacentHTML('beforeend','<div class="box"><h3>'+samples[k]+'</h3><p class="note">The incoming reader beat its rival alone on '+
      d.wins+' of the 96 endings.</p>'+table(['Rule','Loss','Active','Solo','Reentry'],rows)+
      '<p class="note">Loss is in bits per character on 65–128. Other entries count passages.</p>'+
      '<details><summary>Delays and handoffs</summary>'+table(['Rule','Active wait','Solo wait','Ongoing','Switches'],wait)+
      '<p class="note">Mean wait in characters counts every miss as 64. Ongoing counts passages sharing on both 64 and 65. Switches counts handoffs to the incoming reader in the last 64 characters.</p></details></div>');
 }
}
function breakdown(){
 const g=groups[group.value],seed=group.value!=='all';
 el('quality').innerHTML=Object.entries(kinds).map(([k,label])=>row(label,
   methods.map((_,i)=>{const v=g[k][i]-g[k][0];return cell(i?signed(v):g[k][0].toFixed(5),seed&&k!=='Mixed'&&v>.03)}))).join('');
 el('challenge').textContent='Across '+g.n+' episodes, Busy alone cost '+signed(g.First[4]-g.First[0])+
   ' bits per character relative to Always on first returns. The challenge requires a gap over +0.03 on each seed.';
 el('work').innerHTML=Object.entries({Sparse:'Mixed',Plain:'Plain'}).map(([k,label])=>
    row(label,g.saved[k].slice(1).map(v=>cell(pct(v),seed&&v<.35)))).join('');
}
function trace(r,m){
 const route=r.route[m];
 let active=0,eligible=0,calls=0;
 const events=[],points=[];
 for(let j=0;j<96;j++){
   const shared=route[j]==='2',entered=shared&&route[j-1]!=='2',left=!shared&&route[j-1]==='2';
   if(left){
     const next=Number(route[j]),switching=next!==active;
     events.push({j,label:switching?'Switch':'Release',swap:switching});
     active=next;eligible=j+16;
   }
   if(entered&&m){
     events.push({j,label:calls?'Reentry':'Call',again:!!calls,flag:m===3&&r.flags.includes(j),call:true});
     calls++;
   }
   points.push({active,checked:m>=2&&j>=eligible&&(!shared||entered),wait:Math.max(0,eligible-j)});
 }
 return {route,events,points};
}
function createButton(id,label,action){
 const b=document.createElement('button');b.textContent=label;b.onclick=action;el(id).append(b);return b;
}
let episode=0,kind=0,mode=3,current,paths,focus;
const labelEvent=a=>a.label+(a.flag?' · entropy alone':'')+' at '+(a.j+33);
const metric=r=>(sum(r.blocks[mode].slice(kind>1?1:0))-sum(r.blocks[mode-1].slice(kind>1?1:0)));
const move={reopen:a=>a.again,swap:a=>a.swap,flag:a=>a.flag};
function find(event,start){
 for(let i=1;i<=episodes.length;i++){
   const e=(start+i)%episodes.length,events=trace(episodes[e].items[kind],mode).events;
   const a=events.find(a=>move[event](a));
   if(a)return [e,a.j];
 }
}
function extreme(mult){
 const values=episodes.map(e=>mult*metric(e.items[kind]));
 const i=values.indexOf(Math.max(...values));
 show(i,kind,kind>1?32:0);
}
function bar(path,m){
 const parts=path.route.match(/0+|1+|2+/g);
 const segments=parts.map(s=>'<i class="'+['busy','quiet','both'][s[0]]+'" style="width:'+s.length*100/96+'%"></i>');
 const ticks=path.events.filter(a=>a.call||a.swap).map(a=>
   '<span class="'+(a.swap?'swap':a.flag?'flag':'call')+'" style="left:'+(a.j+.5)*100/96+'%"></span>');
 return '<div class="track"><b>'+methods[m]+'</b><div class="bar">'+segments.join('')+ticks.join('')+'</div></div>';
}
function signal(j,k){
 const point=focus.points[j],a=point.active;
 return current.signals[a][k][j]-episodes[episode].cuts[a][mode-2];
}
function chart(){
 const series=mode===2?[0]:[0,1];
 const values=series.map(k=>focus.points.map((p,j)=>p.checked?signal(j,k):null));
 const all=values.flat().filter(v=>v!==null);
 const top=Math.max(1,...all)+.3,bottom=Math.min(-1,...all)-.3;
 const y=v=>6+104*(top-v)/(top-bottom);
 let svg='<path d="M0 '+y(0)+'h960" stroke="#546468" stroke-width="1.5" stroke-dasharray="7 6"/>';
 values.forEach((values,k)=>{
   const color=k?'#ae4611':'#486981';
   let prev=false,d='';
   values.forEach((v,j)=>{
     if(v===null){prev=false;return}
     const x=10*j+5;
     d+=(prev?'L':'M')+x+' '+y(v);prev=true;
     if(v>0||values[j-1]==null&&values[j+1]==null)svg+='<circle cx="'+x+'" cy="'+y(v)+'" r="5" fill="'+color+'"/>';
   });
   svg+='<path d="'+d+'" fill="none" stroke="'+color+'" stroke-width="2.3" vector-effect="non-scaling-stroke"/>';
 });
 el('scale').innerHTML=methods[mode]+'<br><small>vs cutoff<br>'+signed(top,1)+' to '+signed(bottom,1)+' σ</small>';
 el('chart').innerHTML=svg;
 el('entkey').hidden=mode===2;
}
const pos=j=>'calc(var(--name) + (100% - var(--name)) * '+j/96+')';
function scrub(j){
 j=Math.min(95,Math.max(0,j));
 const target=33+j,p=focus.points[j],a=focus.events.find(a=>a.j===j);
 const who=names[Number(focus.route[j])];
 slider.value=target;
 el('position').textContent='Target '+target;
 el('crosshair').style.left=pos(j+.5);
 const url='?e='+pad(episode)+'&k='+kind+'&m='+mode+'&t='+target+'#cases';
 el('link').href=url;
 const tag=a?labelEvent(a):who==='Both'?'Shared prediction':'Solo prediction';
 let detail;
 if(p.checked){
   const cut=episodes[episode].cuts[p.active][mode-2];
   detail=names[p.active]+' vs cutoff &nbsp; <b>Loss '+signed(signal(j,0),4)+' σ</b>'+
     (mode===3?' &nbsp; <b>Entropy '+signed(signal(j,1),4)+' σ</b>':'')+
     '. The cutoff is '+cut.toFixed(4)+' standard deviations above the calibration mean.';
 }else detail=p.wait?'No new call allowed for '+p.wait+' more solo '+(p.wait===1?'prediction.':'predictions, including this one.') :
   'Both readers are still predicting. The winner on the 32 characters before this call needs an eight-bit lead to finish the competition.';
 el('status').innerHTML='<b>'+methods[mode]+' · '+tag+'</b><p>'+detail+'</p><p>'+
    methods.map((name,i)=>name+' → '+names[Number(paths[i].route[j])]).join(' &nbsp; · &nbsp; ')+'</p>';
}
function show(e,k,j){
 episode=e;kind=k;mode=Number(watch.value);
 const source=episodes[e],pair=Math.floor(e/8);
 current=source.items[k];
 paths=methods.map((_,i)=>trace(current,i));focus=paths[mode];
 controls.value=e;
 [...el('samples').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===k));
 el('source').textContent='Pair '+pad(pair)+' · Seed '+(2702+pair%2)+' · Passage '+source.t+' of 320 · Busy is reader '+source.busy;
 el('identity').textContent='Episode '+pad(e)+' · '+samples[k];
 el('axis').innerHTML='<div>33</div><div class="'+(k>1?'change':'')+'">'+(k>1?'65 · Change':'65')+'</div><div>128</div>';
 el('jump').hidden=k<2;el('jump').style.left=pos(32);
 el('tracks').innerHTML=paths.map(bar).join('');
 chart();
 el('events').replaceChildren();
 focus.events.forEach(a=>createButton('events',labelEvent(a),()=>scrub(a.j)));
 if(!focus.events.length)el('events').textContent='The busy reader predicted this passage alone.';
 el('blocks').innerHTML=methods.map((m,i)=>row(m,current.blocks[i].map(v=>cell(v.toFixed(2))).concat(cell(current.work[i])))).join('');
 for(const id of Object.keys(move)){
   const next=find(id,e);el(id).disabled=!next;
   el(id).onclick=()=>show(next[0],kind,next[1]);
 }
 el('flag').hidden=mode===2;
 const gain=metric(current);
 el('explain').textContent='Across episodes, gain and loss compare '+methods[mode]+' with '+methods[mode-1]+
   ' on '+(kind>1?'65–128':'33–128')+'. In this episode '+methods[mode]+(gain<0?' saves ':' costs ')+Math.abs(gain).toFixed(3)+' bits'+(gain<0?'':' extra')+'.';
 const hit=focus.events.find(a=>a.again)||focus.events.find(a=>a.flag)||focus.events.find(a=>a.call);
 scrub(j??hit?.j??(k>1?32:0));
}
el('plot').onpointermove=ev=>{
 if(ev.pointerType!=='touch')point(ev);
};
function point(ev){
 const box=el('chart').getBoundingClientRect();
 if(ev.clientX>=box.left)scrub(Math.floor((ev.clientX-box.left)*96/box.width));
}
el('plot').onclick=point;
slider.oninput=()=>scrub(Number(slider.value)-33);
el('prev').onclick=()=>show((episode+95)%96,kind);
el('next').onclick=()=>show((episode+1)%96,kind);
el('best').onclick=()=>extreme(-1);el('worst').onclick=()=>extreme(1);
watch.onchange=()=>show(episode,kind);group.onchange=breakdown;
episodes.forEach((_,i)=>controls.add(new Option('Episode '+pad(i),i)));
controls.onchange=()=>show(Number(controls.value),kind);
samples.forEach((name,i)=>createButton('samples',name,()=>show(episode,i)));
const params=new URLSearchParams(location.search);
const index=(key,low,high,fallback)=>{
 const v=Number(params.get(key));
 return params.has(key)&&Number.isInteger(v)&&v>=low&&v<=high?v:fallback;
};
watch.value=index('m',2,3,3);mode=Number(watch.value);
overview();breakdown();
kind=index('k',0,3,0);
const preferred=find('reopen',95)||find('flag',95)||[0];
const start=index('t',33,128,null);
show(index('e',0,95,preferred[0]),kind,start===null?undefined:start-33);
</script>
</body></html>"""


if __name__ == '__main__':
    directory = Path(sys.argv[1])
    page = render(directory)
    with (directory / 'comparison.html').open('x', encoding='utf-8') as f:
        f.write(page)
