"""F140 · Offline explorer of the cost of a delayed invitation. No passage text."""
import json
from pathlib import Path
import sys

import numpy as np


LOG = np.log(2.)


def block_losses(raw, busy, call, probability):
    """Bits paid per 32 scored targets. Each mixture starts with equal shares."""
    def mix(start, release):
        costs = raw[start:].cumsum(axis=0, dtype=float)
        bits = (LOG - np.logaddexp(-costs[:, 0], -costs[:, 1])) / LOG
        if release:
            winner = raw[start-32:start].sum(axis=0, dtype=float).argmin()
            leads = costs[:, 1-winner] - costs[:, winner]
            crossings = np.flatnonzero(leads >= 8 * LOG)
            if crossings.size:
                j = crossings[0]
                # The two readers both predict the crossing character.
                bits[j:] = bits[j] + (costs[j:, winner] - costs[j, winner]) / LOG
        return np.diff(bits[31::32], prepend=0.)

    always = mix(32, False)
    if call == 32:
        invite = second = blind = mix(32, True)
    else:
        invite = raw[32:, busy].reshape(3, 32).sum(axis=1, dtype=float) / LOG
        late = np.r_[invite[0], mix(64, True)]
        second = late if call == 64 else invite
        blind = invite + probability * (late - invite)
    return np.array([always, invite, second, blind])


def details(folder, summary):
    """Join the hidden schedule to the scores only after forecasting."""
    with np.load(folder / 'schedule.npz') as s:
        mixed, changed = (~s['play_A']).astype(int), s['changed']
    with np.load(folder / 'scores.npz') as s:
        bpc, calls, shared = s['bpc'], s['call'], s['shared']
        work, blind = s['forecasts'], s['blind_p']
    assert bpc.shape == work.shape == (96, 2, 320, 7)
    episodes, times = np.nonzero(changed)
    np.testing.assert_array_equal(episodes, np.arange(96).repeat(8))
    np.testing.assert_array_equal((times - 64) // 32, np.tile(np.arange(8), 96))
    rows = []
    for e, lane in enumerate(mixed):
        with np.load(folder / f"{e:02}{'AB'[lane]}.npz") as z:
            raw, busy, updates = z['raw'], int(z['busy']), z['updates']
            cuts = [float(z['cutoff']), float(z['late_cutoff'])]
        events = []
        for t in times[episodes == e]:
            play = bpc[e, lane, t]
            call, both = int(calls[e, lane, t]), int(shared[e, lane, t])
            observed = raw[t, :64, busy].reshape(2, 32).mean(axis=1, dtype=float) / LOG
            assert call == (32 if observed[0] > cuts[0] else 64 if observed[1] > cuts[1] else 0)
            assert (call == 0 and both == 0) or (call and 0 < both <= 128-call)
            blocks = block_losses(raw[t], busy, call, blind[e//8])
            np.testing.assert_allclose(blocks.sum(1)/96, play[[0, 2, 3, 4]], rtol=0, atol=1e-10)
            lead = raw[t, call-32:call].sum(0, dtype=float).argmin() if call else busy
            events.append(dict(t=int(t)+1, call=call, both=both, cuts=cuts, seen=observed.tolist(),
                               blocks=blocks.tolist(), lead='Busy' if lead == busy else 'Quiet',
                               update='Busy' if updates[t] == busy else 'Quiet',
                               play=play.tolist(), story=bpc[e, 1-lane, t].tolist(),
                               work=work[e, lane, t].tolist()))
        rows.append(events)

    curve = np.mean([[r['play'] for r in episode] for episode in rows], axis=0)
    np.testing.assert_allclose(curve, summary['groups']['all']['curve'], rtol=0, atol=1e-10)
    # Compare *identical* story passages only. The eight replacement slots
    # in the plain lane have different text, even at the first replacement.
    i = np.arange(96)
    delta = bpc[i, mixed] - bpc[i, 1-mixed]
    same = ~changed & (np.arange(320) >= 64)
    for key, group in summary['groups'].items():
        if key == 'all':
            use = i >= 0
        elif key.startswith('trial'):
            use = i//8 == int(key[5:])
        else:
            use = 2702 + i//8 % 2 == int(key)
        matched = same & use[:, None]
        assert matched.sum() == group['n'] * 248
        group['paired'] = delta[matched].mean(0).tolist()
    return rows


def render(folder):
    report = json.loads((folder / 'summary.json').read_text())
    data = {k: report[k] for k in ('groups', 'timing', 'decision', 'rescue', 'train_ms', 'blind_p')}
    data['episodes'] = details(folder, data)
    payload = json.dumps(data, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    return PAGE.replace('@@DATA@@', payload)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>F140 · A second chance to call</title>
<style>
*{box-sizing:border-box}
:root{--paper:#f7f6f0;--card:#fffefa;--ink:#182f37;--soft:#486167;--rule:#d3ddd8;--sea:#00675e;
 --tint:#e0f2e9;--plum:#67468e;--amber:#a64214;--peach:#ffecd8;--slate:#465773}
body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;margin:auto;padding:clamp(14px,3.3vw,40px)}
h1,h2,h3,p{margin:0}
h1,h2{font:normal clamp(1.85rem,3.9vw,2.6rem)/1.07 Georgia,serif;letter-spacing:-.027em}
h1{font-size:clamp(2.8rem,7vw,5rem);margin:.38em 0 .2em}
h3{font-size:1.04rem;line-height:1.35;margin-bottom:.65rem}
p{max-width:79ch;margin:.7em 0}p:last-child{margin-bottom:0}
section{margin-top:3.25rem;scroll-margin-top:1rem}
nav,.between,.flex{display:flex;align-items:center;flex-wrap:wrap;gap:.6rem 1rem}
nav,.between{justify-content:space-between}
nav{border-bottom:1px solid var(--ink);padding-bottom:.8rem}
a{color:inherit;text-underline-offset:3px}
.kicker,nav{font:650 .78rem/1.4 ui-monospace,monospace;letter-spacing:.07em;color:var(--sea);text-transform:uppercase}
.kicker{margin-bottom:.55rem}
.lead{font-size:clamp(1rem,2.2vw,1.22rem);max-width:66ch}
.card{margin:1rem 0;background:var(--card);border:1px solid var(--rule);border-radius:14px;padding:clamp(13px,2.5vw,25px)}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:1.7rem}
.tally{background:var(--ink);color:white;padding:clamp(17px,3vw,32px);border-radius:14px;margin:1.3rem 0;align-items:center}
.tally .kicker{color:#aff0d7}.tally p{margin-bottom:0}
.tally b{display:block;font:normal clamp(2rem,4.2vw,3rem)/1.05 Georgia,serif;margin-bottom:.3rem}
.tally .trio{display:grid;grid-template-columns:repeat(3,1fr);font-size:.9rem;gap:1rem}
#lateNum{color:#ffc791}
.meter{display:flex;height:11px;border-radius:4px;overflow:hidden;margin-top:.9rem;background:#adb8bc}
.meter i{display:block;background:#78cdb9}.meter i+i{background:#ffc791}
small,.note,.key{font-size:.88rem;line-height:1.5;color:var(--soft)}
label,button,select,summary{color:var(--ink);font:600 .92rem/1.32 system-ui,sans-serif}
button,select{padding:.54em .7em;max-width:100%;background:var(--card);cursor:pointer;border-radius:.46rem;border:1px solid #8b9f9f}
button:hover,select:hover{border-color:var(--ink);background:var(--tint);color:var(--ink)}
button[aria-pressed=true]{box-shadow:0 0 0 2px var(--card),0 0 0 4px var(--ink)}
button:disabled{opacity:.55;cursor:auto}
summary{cursor:pointer;color:var(--sea);margin-top:1rem}
:focus-visible{outline:3px dashed var(--amber);outline-offset:4px}
table{width:100%;text-align:right;border-collapse:collapse;font-size:.92rem;line-height:1.33}
th,td{padding:.52em .24em;border-bottom:1px solid var(--rule)}
th:first-child{text-align:left;padding-left:0}
th:last-child,td:last-child{padding-right:0}td{white-space:nowrap}
th{font-weight:620}thead th{font-size:.9em;color:var(--soft)}
.second{color:var(--sea)}.invite{color:var(--plum)}.blind{color:var(--slate)}
td.fail,.fail{color:var(--amber);font-weight:670}td.fail{background:var(--peach)}
.good{color:var(--sea);font-weight:650}
.badge{font-size:.85rem;font-weight:640;background:var(--tint);color:var(--sea);padding:.32em .58em;border-radius:.4rem}
#groupStats{margin-top:1.4rem;padding-top:1.2rem;border-top:1px solid var(--rule)}
#calls td:nth-child(4){background:var(--peach);color:var(--amber);font-weight:650}
#events,#grid,.four{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));gap:6px;margin:.65rem 0 1rem}
.four{grid-template-columns:repeat(4,minmax(0,1fr));gap:2px;margin:.8rem 0 .3rem;text-align:center}
#events button{padding:.65em 0}
#events button[aria-pressed=true]{background:var(--ink);color:white}
#grid{grid-template-columns:auto repeat(8,minmax(0,1fr));margin:1rem 0}
#grid button{border-radius:4px;min-height:32px;font-size:.8rem;padding:.3rem 0;border:1px solid transparent}
#grid button:hover{border-color:var(--ink)}
#grid span{font:.76rem ui-monospace,monospace;color:var(--soft);align-self:center}
.early{background:#cbe8df}.late{background:#ffce91}.never,.mild{background:#ececeb}
#grid button.late{border-bottom:3px solid var(--amber);font-weight:750}
#grid button.never{border:1px dashed var(--slate)}
.high{background:var(--amber);color:white}
.key .dot:before{display:inline-block;content:"";height:.8em;width:.8em;background:var(--color);margin-right:.35em;border-radius:2px}
#actions{gap:.45rem}
#actions button{font-size:.82rem}
#lateCases{margin:.9rem 0 .6rem;padding:.8rem;border-radius:.5rem;background:#f6f2e8}
#lateCases p{margin-top:0}
#links{gap:.4rem}
#links button{font-size:.82rem;font-weight:600;padding:.43em .54em}
#episode{font:normal 1.6rem Georgia,serif}
#route{background:var(--tint);border-left:4px solid var(--sea);padding:.75rem .9rem;border-radius:0 .45rem .45rem 0;margin:.9rem 0}
#route p{font-size:.94rem;margin:.2em 0}
#track{display:flex;height:16px;border-radius:4px;overflow:hidden}
#track .busy{background:#7b8f94}#track .quiet{background:var(--sea)}#track .mix{background:#9671c1}
#track .locked{background:repeating-linear-gradient(120deg,#8b4a19 0 4px,#ffc791 4px 8px)}
#legend{gap:.25rem 1rem;margin-top:.45rem}
#blocks.paid tr>:nth-child(2){background:var(--peach)}
#blocks tbody tr:nth-child(3){font-weight:700;color:var(--sea)}
#debt{font-size:.93rem}
#cost .pair+div{margin-top:1.5rem}
footer{margin:2.4rem 0 1rem;border-top:1px solid var(--ink);padding-top:.8rem}
@media(max-width:900px){.pair{grid-template-columns:1fr;gap:1.4rem}.tally .trio{max-width:520px}#grid{max-width:500px}}
@media(max-width:540px){
 nav{letter-spacing:.03em;font-size:.72rem}nav .flex{gap:.7rem}
 .card{padding:.94rem .68rem}table{font-size:clamp(.68rem,3.4vw,.92rem)}
 td,th{padding:.62em .13em}.key{font-size:.8rem}
 #events,#grid{gap:5px}#grid span{font-size:.66rem}#grid button{font-size:.74rem}
 #route{padding:.65rem}#actions button{font-size:.78rem}
 .tally .trio{gap:.55rem;font-size:.78rem}
}
</style></head>
<body><main>
<nav><span>F140 &nbsp; / &nbsp; Language</span>
<div class="flex"><a href="#test">Results</a><a href="#episodes">Episodes</a><a href="#stories">Stories</a><a href="#cost">Cost</a></div></nav>
<h1>A second chance to call</h1>
<p class="lead">A reader that rarely trained on stories might still recognize Shakespeare. If its partner misses the first sign of a change, how much can a late invitation save?</p>
<div class="tally pair">
<div><div class="kicker">First Shakespeare passage · 96 episodes</div>
<div class="trio"><div><b id="earlyNum"></b>Called at 32</div><div><b id="lateNum"></b>Called at 64</div><div><b id="neverNum"></b>No call</div></div>
<div class="meter" aria-hidden="true"><i id="earlyBar"></i><i id="lateBar"></i></div></div>
<div id="finding"></div>
</div>
<p><b class="invite">Invite</b> calls the quiet reader when the busy reader’s first 32 predictions cost more than usual. After a skip, <b class="second">Second</b> checks once more at character 64. By then, the first 32 scored predictions are final. <b class="blind">Blind</b> spends the same number of late calls at random.</p>
<p class="note">Twelve pairs from F135 each began eight fresh episodes. Both streams opened with 64 stories. One continued with stories alone. In the other, Shakespeare replaced one random story per block of 32. The readers received no source labels.</p>
<section id="test">
<div class="kicker">01 / Loss before the update</div>
<h2>Did surprise help choose the calls?</h2>
<p>Score characters 33–128 in bits per character. Lower is better. <b>Always</b> mixes both readers on every scored character. <b>Prefix</b> keeps whichever reader did better on 1–32.</p>
<div class="card">
<div class="pair"><div>
<h3>First return and all returns combined</h3>
<table><thead><tr><th>Mean loss</th><th>First 96</th><th>All 768</th></tr></thead><tbody id="pooled"></tbody></table>
<p id="rescue"></p>
</div><div>
<h3>First return by starting seed</h3>
<table><thead><tr><th>Extra vs Always</th><th>2702</th><th>2703</th></tr></thead><tbody id="seeds"></tbody></table>
<p class="note">Each seed contributes 48 first returns, before any new Shakespeare update. Orange marks a gap above +0.03 for a tested shortcut. The busy reader alone must exceed this margin on both seeds for a meaningful challenge.</p>
</div></div>
<p class="note"><b>Blind is an offline comparison.</b> Within each trained pair, assign the same number of extra calls uniformly among all initial skips across both streams after the opening. Values show the exact expected loss and work. The length of each call can differ.</p>
<div id="groupStats">
<div class="between"><h3>Inspect a group</h3>
<div class="flex"><label for="group">Show</label><select id="group"></select></div></div>
<div class="pair">
<div><p class="note">Always shows mean loss. Other columns show extra loss.</p>
<table><thead><tr><th>Passages</th><th>Always</th><th>Prefix</th><th class="invite">Invite</th><th class="second">Second</th></tr></thead><tbody id="quality"></tbody></table>
<p id="scope" class="note"></p>
</div>
<div><p class="note">Second’s calls by passage type</p>
<table><thead><tr><th>Passages</th><th>Total</th><th>At 32</th><th>At 64</th><th>Never</th></tr></thead><tbody id="calls"></tbody></table>
<p id="misses" class="note"></p>
</div></div>
<details><summary>Compare all eight returns with Blind</summary>
<table><thead><tr><th>Return</th><th class="invite">Invite</th><th class="second">Second</th><th class="blind">Blind</th><th>Quiet wins</th></tr></thead><tbody id="curve"></tbody></table>
<p class="note">Each rule shows the difference from Always. Quiet wins count full-passage updates. Later passages differ in content, so a fall in loss alone cannot establish that practice helped.</p>
</details></div></div>
</section>
<section id="episodes">
<div class="kicker">02 / Inspect all 768 returns</div>
<h2>What was already lost at 64?</h2>
<p>Choose a return, then an episode. Each row holds the eight draws from one trained pair. The first return is the only one with identical histories up to the replacement.</p>
<div id="lateCases"><p id="lateRead"></p><div class="flex" id="links"></div></div>
<div class="card pair">
<div>
<div class="between"><b>Shakespeare return</b><span class="badge" id="selected"></span></div>
<div id="events" role="group" aria-label="Return number"></div>
<div class="flex"><label for="shade">Colour by</label><select id="shade">
<option value="0">When Second called</option><option value="3">Second vs Always</option>
<option value="2">Invite vs Always</option><option value="4">Blind vs Always</option>
<option value="1">Prefix vs Always</option></select></div>
<div id="grid" role="group" aria-label="Episodes by trained pair"></div>
<div id="key" class="key flex"></div>
<p class="note" id="gridNote"></p>
<div class="flex" id="actions">
<button id="late">Next late call</button><button id="skip">Next no call</button>
<button id="worst">Worst for Second</button></div>
</div>
<div>
<div aria-live="polite"><div id="episode"></div><small id="source"></small> <small>· <a id="link">Link</a></small></div>
<div class="four key"><span>1–32</span><span>33–64</span><span>65–96</span><span>97–128</span></div>
<div id="track" aria-hidden="true"></div>
<div id="legend" class="flex key"></div>
<div id="route"></div>
<h3>Bits paid in each block of 32</h3>
<table id="blocks"><thead><tr><th>Rule</th><th>33–64</th><th>65–96</th><th>97–128</th><th>Total</th></tr></thead><tbody id="paid"></tbody></table>
<p id="debt"></p>
<details><summary>Compare the passage and the story it replaced</summary>
<table><thead><tr><th>Rule</th><th>Play</th><th>Story</th><th>Play work</th></tr></thead><tbody id="compare"></tbody></table>
<p class="note" id="update"></p></details>
</div></div>
<p class="note">Each cutoff is the busy reader’s historical mean plus one sample standard deviation for those 32 positions over its pair’s final 1,024 F135 passages. After a call the quiet reader catches up on every character so far. The two start with equal shares, then reweight after each observation. If the winner of the preceding block gains an eight-bit lead on the new targets, it finishes alone.</p>
</section>
<section id="stories">
<div class="kicker">03 / Ordinary text · All episodes</div>
<h2>How often did stories trigger a call?</h2>
<div class="card pair">
<div>
<h3>Extra calls after a skip</h3>
<table><thead><tr><th>Stories</th><th>Skips</th><th>Late calls</th><th>Share of skips</th></tr></thead><tbody id="spill"></tbody></table>
<p id="extra"></p>
</div>
<div><h3>Did the same stories get harder?</h3>
<table><thead><tr><th>Mixed minus plain</th><th>2702</th><th>2703</th><th>Both</th></tr></thead><tbody id="paired"></tbody></table>
<p class="note">Compare each of 23,808 identical story positions after the opening. Both streams saw the same story here, but previous replacements may have changed the weights. Positive means higher loss in the mixed stream.</p>
</div></div>
</section>
<section id="cost">
<div class="kicker">04 / Work and time · One run</div>
<h2>Did cheaper forecasts clear every test?</h2>
<p>Always costs 256 predictions per passage. Prefix costs 160. Second costs 128 alone, or 128 plus the 32 or 64 catch-up predictions and one extra for each shared target. Both readers pay for the character that ends a shared run.</p>
<div class="card">
<div class="pair">
<div>
<h3>Forecasts saved vs Always</h3>
<table><thead><tr><th>Seed · Stream</th><th>Prefix</th><th class="invite">Invite</th><th class="second">Second</th><th class="blind">Blind</th></tr></thead><tbody id="work"></tbody></table>
<p class="note">Require at least 35% fewer forecasts for each stream and starting seed over all 256 passages after the opening. Blind shows expected savings.</p>
</div>
<div>
<h3>CPU milliseconds per passage</h3>
<table><thead><tr><th>Sample</th><th>Always</th><th>Prefix</th><th class="invite">Invite</th><th class="second">Second</th></tr></thead><tbody id="clock"></tbody></table>
<p id="time" class="note"></p>
</div></div>
<div>
<h3>Requirements by shortcut</h3>
<table><thead><tr><th>Requirement</th><th>Prefix</th><th class="invite">Invite</th><th class="second">Second</th></tr></thead><tbody id="checks"></tbody></table>
<p class="note">The loss test allows at most +0.03 per character on each seed for first returns, later returns, mixed stories and plain stories separately. The time test requires at least 10% less time on each stream overall. A speed claim requires both runs. This page shows one.</p>
</div></div>
<p class="note">Four rounds rotated the order of the four executable rules on one pinned CPU thread per worker. Timing included catch-up and sequential prediction at one random position per block. The extra first return and matching story were timed separately.</p>
</section>
<footer><p><b>Learning and storage stayed fixed.</b> Every rule used the same learning history. Separately from timed prediction, both readers scored all 128 targets and the lower-loss reader received the only update. <span id="training"></span></p>
<p class="note">The pair’s 1,124,352 weights and two optimizer moments per weight occupy 13,492,224 bytes at 32-bit precision, plus counters, caches and other state. The 96 episodes share twelve fitted pairs from only two original training seeds.</p></footer>
</main>
<script>
'use strict';
const data=@@DATA@@;
const el=id=>document.getElementById(id), {groups,episodes,timing,decision,rescue}=data, all=groups.all;
const names=['Always','Prefix','Invite','Second','Blind','Busy','Quiet'];
const kinds={First:'First return',Later:'Returns 2–8',Story:'Mixed stories',Plain:'Plain stories'};
const streams={Sparse:'Mixed',Plain:'Plain'}, seeds=[2702,2703];
const pad=i=>String(i).padStart(2,'0'), num=x=>x.toLocaleString('en-US'), pct=x=>(100*x).toFixed(2)+'%';
const sign=(v,n=5)=>(v>0?'+':'')+v.toFixed(n), sum=xs=>xs.reduce((s,v)=>s+v,0), gap=(a,i)=>a[i]-a[0];
const row=(name,values)=>'<tr><th scope="row">'+name+'</th>'+values.join('')+'</tr>';
const cell=(x,warn=false)=>'<td'+(warn?' class="fail"':'')+'>'+x+'</td>';
const method=i=>'<span class="'+names[i].toLowerCase()+'">'+names[i]+'</span>';
const pass=ok=>ok?'<td class="good">Pass</td>':'<td class="fail">Miss</td>';
const group=el('group'), shade=el('shade');
const title=(e,j)=>'Episode '+pad(e)+' · Return '+(j+1);
function overview(){
 const [never,early,late]=all.calls.First;
 el('earlyNum').textContent=early; el('lateNum').textContent=late; el('neverNum').textContent=never;
 el('earlyBar').style.width=100*early/all.n+'%'; el('lateBar').style.width=100*late/all.n+'%';
 const failed=seeds.filter(s=>Object.keys(kinds).some(k=>gap(groups[s][k],3)>.03));
 const loss=failed.length?'missed the loss target on '+(failed.length===2?'both seeds':'seed '+failed[0]):'met the loss target on both seeds';
 el('finding').textContent=(rescue.tested?
   'Second called at 64 on '+late+' of '+(late+never)+' first returns that Invite skipped. ':
   'Invite called on every first return, leaving no chance to test a rescue. ')+
   'Second '+loss+' and saved '+pct(timing.Sparse.saved[3])+' of mixed-stream CPU prediction time vs Always in this run.';
 el('pooled').innerHTML=[0,2,3,4].map(i=>row(method(i),
   [cell(all.First[i].toFixed(6)),cell((sum(all.curve.map(v=>v[i]))/8).toFixed(6))])).join('');
 const label=ok=>ok?'lower than both':'failed to beat both';
 el('rescue').innerHTML='<b>Did Second beat Invite and Blind?</b><br>'+
   (rescue.tested?'First return · '+label(rescue.first):'First return · untested')+'<br>All returns · '+label(rescue.all);
 el('seeds').innerHTML=[1,2,3,4,5,6].map(i=>row(method(i),seeds.map(k=>{
   const v=gap(groups[k].First,i);
   return cell(sign(v),i<=3&&v>.03);
 }))).join('');
 group.add(new Option('All pairs','all'));
 seeds.forEach(k=>group.add(new Option('Seed '+k,k)));
 for(let k=0;k<12;k++) group.add(new Option('Pair '+pad(k)+' · '+seeds[k%2],'trial'+pad(k)));
}
function breakdown(){
 const g=groups[group.value],seed=seeds.includes(Number(group.value));
 el('quality').innerHTML=Object.entries(kinds).map(([k,label])=>
   row(label,[cell(g[k][0].toFixed(5)),...[1,2,3].map(i=>cell(sign(gap(g[k],i)),seed&&gap(g[k],i)>.03))])).join('');
 el('scope').textContent=g.n+' episodes. '+(seed?'Orange marks a missed loss target.':'The +0.03 test applies to each seed separately.');
 el('calls').innerHTML=Object.entries(kinds).map(([k,label])=>{
   const [n,e,l]=g.calls[k];
   return row(label,[n+e+l,e,l,n].map(x=>cell(num(x))));
 }).join('');
 el('misses').textContent='Invite skipped '+(g.calls.First[0]+g.calls.First[2])+' first and '+
   (g.calls.Later[0]+g.calls.Later[2])+' later returns. Second could still call at 64.';
 el('curve').innerHTML=g.curve.map((v,j)=>row(j+1,[...[2,3,4].map(i=>cell(sign(gap(v,i)))),cell(g.wins[j]+' / '+g.n)])).join('');
}
function button(parent,txt,label,action){
 const b=document.createElement('button');
 b.textContent=txt;b.title=label;b.setAttribute('aria-label',label);b.onclick=action;
 el(parent).appendChild(b);return b;
}
function choose(parent,i){
 el(parent).querySelectorAll('button').forEach((b,j)=>b.setAttribute('aria-pressed',i===j));
}
const key=(color,label)=>'<span class="dot" style="--color:'+color+'">'+label+'</span>';
const routeName={0:'No call',32:'Call at 32',64:'Call at 64'};
let episode=0, point=0;
function show(e){
 episode=e;
 const pair=Math.floor(e/8),r=episodes[e][point],{call,both,blocks}=r;
 choose('grid',e);
 el('episode').textContent=title(e,point);
 el('link').href='?e='+pad(e)+'&r='+(point+1)+'#episodes';
 el('source').textContent='Pair '+pad(pair)+' · Seed '+seeds[pair%2]+' · Passage '+r.t+' of 320';
 const width=n=>100*n/128+'%';
 const bar=(n,role)=>'<div class="'+role+'" style="width:'+width(n)+'"></div>';
 el('track').innerHTML=bar(32,'busy')+(call===32?'':bar(32,'locked'))+
    bar(both,'mix')+bar(128-(call||64)-both,r.lead.toLowerCase());
 el('legend').innerHTML=key('#7b8f94','Busy')+key('#9671c1','Both')+key('var(--sea)','Quiet')+
   (call===32?'':key('#8b4a19','Already paid'));
 const compare=i=>r.seen[i].toFixed(5)+(r.seen[i]>r.cuts[i]?' > ':' ≤ ')+r.cuts[i].toFixed(5);
 const finish=!call?'The busy reader finished alone.':
   'Both predicted '+both+' more '+(both===1?'character':'characters')+' together. '+
   (call+both===128?'They finished together.':r.lead+' finished alone from '+(call+both+1)+'.');
 el('route').innerHTML='<strong>Second · '+routeName[call]+' · '+r.work[3]+' forecasts</strong>'+
   '<p>At 32 &nbsp; '+compare(0)+'</p>'+(call===32?'':'<p>At 64 &nbsp; '+compare(1)+'</p>')+
   '<p class="note">Busy loss vs cutoff in bits per character</p><p>'+finish+'</p>';
 el('blocks').classList.toggle('paid',call!==32);
 el('paid').innerHTML=[0,2,3,4].map((i,k)=>row(method(i),[...blocks[k],sum(blocks[k])].map(x=>cell(x.toFixed(2))))).join('');
 const first=blocks[2][0]-blocks[0][0], rest=sum(blocks[2].slice(1))-sum(blocks[0].slice(1));
 el('debt').innerHTML=(call===32?'Invite, Second and Blind made the same early call. ':
   'All three kept the busy reader’s predictions on 33–64. ')+
   'Against Always, Second paid <b>'+sign(first,3)+' bits</b> on 33–64 and <b>'+sign(rest,3)+
   ' bits</b> on 65–128.'+(call===64?' The late call changed the total by <b>'+sign(sum(blocks[2])-sum(blocks[1]),3)+' bits</b> vs Invite.':'');
 el('compare').innerHTML=names.map((name,i)=>row(method(i),[
   cell(r.play[i].toFixed(5)),cell(r.story[i].toFixed(5)),cell(r.work[i].toFixed(i===4?2:0))])).join('');
 el('update').textContent='Play and story show bits per character. Work counts predictions on the play. Blind calls on '+pct(data.blind_p[pair])+
   ' of initial skips in expectation for this pair. '+r.update+' earned the update on the full Shakespeare passage.';
}
function worst(){
 const i=Number(shade.value)||3;
 const gaps=episodes.map(a=>gap(a[point].play,i));
 show(gaps.indexOf(Math.max(...gaps)));
}
function next(call){
 for(let k=1;k<=episodes.length;k++){
   const e=(episode+k)%episodes.length;
   if(episodes[e][point].call===call){show(e);return}
 }
}
function lateCases(){
 const late=episodes.map((a,e)=>({e,r:a[0]})).filter(x=>x.r.call===64);
 el('lateCases').hidden=!late.length;
 if(!late.length)return;
 const helped=late.filter(({r})=>r.play[3]<r.play[2]).length;
 const paid=sum(late.map(({r})=>r.blocks[2][0]-r.blocks[0][0]))/late.length;
 el('lateRead').innerHTML='<b>Late calls on first returns</b> · Second beat Invite on '+helped+' of '+late.length+
   '. On 33–64 alone, these passages averaged '+sign(paid,2)+' bits vs Always. Select an episode below to inspect the total change in bits vs Invite.';
 late.forEach(({e,r})=>{
   const v=(r.play[3]-r.play[2])*96;
   const b=button('links','Ep '+pad(e)+' · '+sign(v,2),title(e,0)+' · Second minus Invite in bits',()=>{
     episode=e;grid(0);el('episode').scrollIntoView({block:'center'});
   });
   b.className=v>0?'fail':'good';
 });
}
function grid(j){
 point=j;choose('events',j);
 const i=Number(shade.value);
 el('selected').textContent='Return '+(j+1)+' of 8';
 el('grid').replaceChildren();
 episodes.forEach((a,e)=>{
   if(e%8===0){
     const tag=document.createElement('span');tag.textContent='P'+pad(e/8);el('grid').appendChild(tag);
   }
   const r=a[j],v=gap(r.play,i||3);
   const b=button('grid',pad(e),title(e,j)+' · '+routeName[r.call]+' · '+names[i||3]+' '+sign(v),()=>show(e));
   b.className=i?(v<=0?'early':v<=.03?'mild':v<=.3?'late':'high'):({0:'never',32:'early',64:'late'})[r.call];
 });
 el('key').innerHTML=i?
   key('#cbe8df','≤ 0')+key('#ececeb','0 to +0.03')+key('#ffce91','+0.03 to +0.30')+key('var(--amber)','Over +0.30'):
   key('#cbe8df','Called at 32')+key('#ffce91','Called at 64')+key('#ececeb','No call');
 const count=c=>episodes.filter(a=>a[j].call===c).length;
 el('gridNote').textContent=(i?'Colours show extra bits per character. ':'')+
   'On return '+(j+1)+', Second made '+count(64)+' late calls and left '+count(0)+' passages to the busy reader alone.';
 el('late').hidden=el('late').disabled=!count(64);el('skip').hidden=el('skip').disabled=!count(0);
 el('worst').textContent='Worst for '+names[i||3];
 show(episode);
}
function stories(){
 el('spill').innerHTML=['Story','Plain'].map(k=>{
   const [never,,late]=all.calls[k], skips=never+late;
   return row(k==='Story'?'Mixed':'Plain',[cell(num(skips)),cell(num(late)),cell(skips?pct(late/skips):'—')]);
 }).join('');
 el('extra').textContent='Relative to Invite, Second changed mean story loss by '+sign(all.Story[3]-all.Story[2],6)+
   ' bits per character in the mixed stream and '+sign(all.Plain[3]-all.Plain[2],6)+' in the plain stream.';
 el('paired').innerHTML=[0,1,2,3,4].map(i=>row(method(i),[...seeds,'all'].map(k=>cell(sign(groups[k].paired[i],6))))).join('');
}
function cost(){
 el('work').innerHTML=seeds.map(s=>Object.entries(streams).map(([k,label])=>row(s+' · '+label,
   [1,2,3,4].map(i=>{const x=groups[s].saved[k][i];return cell(pct(x),i!==4&&x<.35)}))).join('')).join('');
 el('clock').innerHTML=Object.entries({...streams,First:'First return',Matched:'Paired story'}).map(([k,label])=>
   row(label,timing[k].ms.map(x=>cell(x.toFixed(2))))).join('');
 el('time').textContent='Second saved '+pct(timing.Sparse.saved[3])+' of mixed and '+pct(timing.Plain.saved[3])+' of plain prediction time vs Always.';
 const gates={challenge:'Busy alone struggled',quality:'Within the loss margin',work:'Fewer forecasts',time:'Less CPU time',pass:'All four in this run'};
 el('checks').innerHTML=Object.entries(gates).map(([k,label])=>row(label,[1,2,3].map(i=>pass(decision[names[i]][k])))).join('');
 el('training').textContent='The 61,440 training steps averaged '+data.train_ms.toFixed(2)+' ms each.';
}
group.onchange=breakdown;shade.onchange=()=>grid(point);
el('late').onclick=()=>next(64);el('skip').onclick=()=>next(0);el('worst').onclick=worst;
for(let j=0;j<8;j++) button('events',j+1,'Inspect return '+(j+1),()=>grid(j));
overview();breakdown();stories();cost();lateCases();
const params=new URLSearchParams(location.search);
const e=Number(params.get('e')),j=Number(params.get('r'))-1;
const firstLate=episodes.findIndex(a=>a[0].call===64);
grid(Number.isInteger(j)&&j>=0&&j<8?j:0);
if(params.has('e')&&Number.isInteger(e)&&episodes[e]) show(e);
else if(firstLate===-1) worst(); else show(firstLate);
</script></body></html>"""


if __name__ == '__main__':
    out = Path(sys.argv[1])
    page = render(out)
    with (out / 'comparison.html').open('x', encoding='utf-8') as target:
        target.write(page)
