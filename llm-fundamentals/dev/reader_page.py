"""Self-contained viewer for paired reader comparisons."""
from html import escape
import json


def page(out):
    report = json.loads((out/'summary.json').read_text())
    status = 'Passed replay' if report['pass'] else 'Rejected in replay'
    parts = ['''<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F142 · The returning reader</title>
<style>
body{font:17px/1.52 system-ui;background:#f6f4ef;color:#1c2e36;max-width:980px;margin:auto;padding:4vw}
h1{font:clamp(2rem,5vw,3.5rem)/1.08 Georgia;margin:14px 0}h2{margin:2em 0 .3em}
b,small{color:#00695b}section{overflow:auto}table{border-collapse:collapse;width:100%;background:#fffefa;font-variant-numeric:tabular-nums}
td,th{padding:.5em .7em;text-align:right;border-bottom:1px solid #dedcd6;white-space:nowrap}
td:first-child,th:first-child{text-align:left}th{font-size:.9rem}p{max-width:78ch}
button{color:#13343b;border:1px solid #ccc;border-radius:4px;font:inherit;padding:.25em .6em;cursor:pointer;background:white}
button[aria-pressed=true]{color:white;background:#244148}a{color:#00695b}
.down{color:#00695b}.up{color:#a33816}select{font:inherit}tr:hover{background:#eeeee7}
</style><small>REUSABLE PREDICTORS &nbsp; / &nbsp; F142 &nbsp; / &nbsp; FIXED ROUTES</small>
<h1>How much trust should a returning challenger get?</h1>
<p>Both readers start with equal shares. After one wins and the other rejoins,
Error restarts at 50/50. Reentry gives the incumbent 90%. Both adjust the
shares after every character. Smaller losses are better.</p>''',
             f'<p><b>{status}</b> · Same two seeds and routes as F141. No new training or latency measurements.</p>']
    checks = ' · '.join(f'{escape(k)} {"✓" if v else "✗"}' for k, v in report['checks'].items())
    parts.append(f'<p>{checks}</p><h2>Natural passages</h2>'
                 '<p>Loss in bits per character. The limit is +0.03 against Always on each seed '
                 'except the full mixed stream. Savings count reader predictions against Always.</p>')

    def table(rows):
        parts.append('<section><table><thead><tr><th>Group</th><th>n</th><th>Always</th>'
                     '<th>Second</th><th>Error</th><th>Reentry</th><th>Δ vs Always</th>'
                     '<th>Δ vs Error</th><th>Saved</th></tr></thead><tbody>')
        for name, r in rows:
            parts.append(f'<tr><td>{escape(name)}</td><td>{r["n"]:,}</td>')
            for k in ('Always', 'Second', 'Error', 'Reentry'):
                parts.append(f'<td>{r[k]:.5f}</td>')
            for k in ('Always', 'Error'):
                d = r['Reentry']-r[k]
                parts.append(f'<td class="{"up" if d>0 else "down"}">{d:+.5f}</td>')
            parts.append(f'<td>{r["saved"]:.1%}</td></tr>')
        parts.append('</tbody></table></section>')

    for name in report['groups']:
        parts.append(f'<button aria-pressed="{str(name=="all").lower()}">{name}</button> ')
    for name, rows in report['groups'].items():
        parts.append(f'<div id="seed-{name}" {"" if name=="all" else "hidden"}>')
        table(rows.items())
        parts.append('</div>')
    parts.append('''<h2>Changes inside a passage</h2>
<p>Loss after the join, savings for the entire passage. Eligible means the outgoing
reader was alone after a shared prediction. Returned counts eligible passages
where the challenger actually came back.</p>''')
    for name, r in report['recovery'].items():
        table([('To Shakespeare' if name=='StoryToPlay' else 'To stories', r),
               ('Eligible', r['eligible']), ('Returned', r['returned'])])
    parts.append('''<h2>First returns</h2><p>Sort by the difference from Error to see who paid
for the change. Negative values favor Reentry. Each row is one passage.</p>
<label>Sort <select><option>Episode</option><option>Most helped</option>
<option>Most hurt</option></select></label><section><table><thead><tr><th>Episode</th>
<th>Seed</th><th>Error</th><th>Reentry</th><th>Δ vs Error</th></tr></thead><tbody id="pairs"></tbody>
</table></section><p><a href="summary.json">Download scores</a></p><script>
const records=''' + json.dumps(report['first_returns']) + ''';
const buttons=document.querySelectorAll('button'), menu=document.querySelector('select');
let seed='all';
function render(){
 for(const b of buttons){
  const show=b.textContent===seed;
  b.setAttribute('aria-pressed',show);
  document.getElementById('seed-'+b.textContent).hidden=!show;
 }
 const body=document.getElementById('pairs');
 body.replaceChildren();
 const delta=r=>r.Reentry-r.Error;
 const direction=[0,1,-1][menu.selectedIndex];
 const data=records.filter(x=>seed==='all'||x.seed===seed);
 data.sort((a,b)=>direction*(delta(a)-delta(b)));
 for(const x of data){
  const row=body.insertRow();
  for(const v of [x.episode,x.seed,x.Error.toFixed(5),x.Reentry.toFixed(5),delta(x).toFixed(5)])
   row.insertCell().textContent=v;
  row.lastChild.className=delta(x)>0?'up':'down';
 }
}
for(const b of buttons)b.onclick=()=>{seed=b.textContent;render()};
menu.onchange=render;
render();
</script></html>''')
    (out/'comparison.html').write_text('\n'.join(parts))
