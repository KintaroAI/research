"""F457. Offline view of verified address, selection and utility differences."""
import json
from pathlib import Path
import sys

from audit257 import digest, load


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F457 · Access after the writer changes</title>
<style>
*{box-sizing:border-box}
body{max-width:1100px;padding:24px 22px 60px;margin:auto;color:#19333a;background:#f5f6f3;font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
p,h1,h2{margin:0 0 8px}
h1{font:600 clamp(26px,4vw,39px)/1.15 Georgia,serif;letter-spacing:-.018em}
h2{font-size:22px;margin-top:22px}
p{max-width:85ch;color:#4b5f64}
.kicker{font-size:13px;letter-spacing:.09em;font-weight:bold;color:#04634e}
.controls{display:flex;gap:9px 20px;flex-wrap:wrap;margin:18px 0}
label,select{font-weight:650;font-size:15px}
select{margin-left:4px;padding:6px 9px;border:1px solid #cedad6;border-radius:5px;background:white;color:#19333a}
.sheet{background:white;border:1px solid #cedad6;border-radius:8px;overflow:auto;margin:10px 0}
table{width:100%;white-space:nowrap;border-collapse:collapse;text-align:right}
th,td{padding:10px 12px;border-bottom:1px solid #e4eae8}
tr:last-child td,tr:last-child th{border-bottom:none}
th{font-size:14px;text-align:right;background:#fdfefc}
th:first-child{text-align:left}
tbody tr:nth-child(5)>*{border-top:2px solid #cedad6}
tr:hover td{outline:1px solid #527174}
small{display:block;color:#4b5f64;font-size:14px;margin:8px 0}
.red{color:#9e351b}
.green{color:#056048}
</style>
<p class="kicker">F457 &nbsp; / &nbsp; TINYSTORIES &nbsp; / &nbsp; 1,536 QUESTIONS</p>
<h1>Can a changing reader still find its past?</h1>
<p>Each column uses the same questions. The stored passage moves through six writing dates, G0 through G5. The final reader always runs at G5. The first three writers are identical across practice rules.</p>
<div class="controls" id="switch">
<label>Practice <select id="arm"><option>Bookends</option><option>Rotate</option><option>First</option><option>Latest</option></select></label>
<label>Passage <select id="scope"><option>Present</option><option>Missing</option></select></label>
<label>Measure <select id="metric"></select></label>
</div>
<p id="caption"></p>
<div class="sheet"><table id="trend"></table></div>
<small id="scale"></small>
<p>Saved keeps each original key. Refresh decodes each old message and rebuilds its key. Fixed uses the same G2 model for every key and query. Lexical indexes words and word fragments seen at writing time.</p>
<p>The bottom two rows are controls. Current writes everything at G5 and repeats that result across dates. Literal uses the Lexical index with the original subwords in place of decoded messages.</p>
<h2>From eight candidates to a continuation</h2>
<label>Writing date <select id="date"><option>G0</option><option>G1</option><option>G2</option><option>G3</option><option>G4</option><option>G5</option></select></label>
<div class="sheet"><table id="detail"></table></div>
<small>Counts out of 1,536. Exact requires selecting the true address and reading all 64 subwords. High means the passage starts at 75% weight. Other selections start at 6.25%. Each true word then updates both weights. Hurt counts sequences that cost more bits than using only the recent 32 subwords.</small>
<p id="reference"></p>
<h2>When did the selected passage originate?</h2>
<div class="sheet"><table id="wins"></table></div>
<small>Each row counts the dates of all 1,536 winning candidates. The relevance condition applies to the whole bank. The chosen candidate can still be wrong when the source is present. Literal shows the same assigned dates as Lexical for comparison.</small>
<script>
const report=__VERIFIED__;
const get=n=>document.getElementById(n), rows=report.rows;
const series=['Saved','Refresh','Fixed','Lexical','Current','Literal'];
const dates=['G0','G1','G2','G3','G4','G5'];
const measures={exact:'Exact read (%)',offered:'In top eight (%)',same:'One writing date (%)',selected:'Right address (%)',gain:'Bits saved per subword',wrong_high:'Wrong and high (%)',hurt:'Hurt (%)',worst:'Worst excess bits'};
const missing=['gain','wrong_high','hurt','worst'];
const pct=x=>(x/15.36).toFixed(2)+'%';
const fmt=(key,x)=>key==='gain'?x.toFixed(5):key==='worst'?x.toFixed(4):pct(x);
function grid(id,header,body){
  const head='<thead><tr><th>Index</th>'+header.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead>';
  get(id).innerHTML=head+'<tbody>'+series.map((n,i)=>'<tr><th>'+n+'</th>'+body[i].join('')+'</tr>').join('')+'</tbody>';
}
function options(){
  const allow=get('scope').value==='Missing'?missing:Object.keys(measures);
  const previous=get('metric').value;
  get('metric').innerHTML=allow.map(k=>'<option value="'+k+'">'+measures[k]+'</option>').join('');
  get('metric').value=allow.includes(previous)?previous:allow[0];
}
function render(){
  const arm=get('arm').value, scope=get('scope').value, metric=get('metric').value;
  const miss=scope==='Missing', d=Number(get('date').value.slice(1));
  const panel=series.map(name=>rows[arm+scope+name]);
  const all=panel.flat().map(e=>Math.abs(e[metric]));
  const positive=!['hurt','wrong_high','worst'].includes(metric), peak=Math.max(1e-12,...all);
  const shaded=v=>{
    const ok=positive?v>=0:v<0;
    const color=ok?'#72bcaa':'#edac85', w=(100*Math.abs(v)/peak).toFixed(2);
    return '<td style="background:linear-gradient(to right,'+color+' '+w+'%, transparent '+w+'%)">'+fmt(metric,v)+'</td>';
  };
  grid('trend',dates,panel.map(group=>group.map(r=>shaded(r[metric]))));
  get('caption').textContent=miss?'The source is absent. Each date refers to the excluded source. The reader sees the other bank.':
    metric==='same'?'All records come from the indicated date. Values show retrieval in the top eight before selecting a candidate.':'Each bank contains records from all six writing dates. The column identifies the target passage’s date.';
  get('scale').textContent='Bars show magnitude relative to the largest entry in this table. Green is favorable. Orange is harmful. Negative savings indicate extra cost.';
  const head=miss?['High','Wrong & high','Hurt','Worst bits','Bits saved / ID']:['Top eight','Selected','Exact','High','Wrong & high','Hurt','Worst bits','Bits saved / ID'];
  grid('detail',head,panel.map(group=>{
    const x=group[d], access=miss?[]:[x.offered,x.selected,x.exact];
    const values=access.concat([x.accepted,x.wrong_high,x.hurt,x.worst.toFixed(3)]);
    return values.map(v=>'<td>'+v+'</td>').concat(['<td class="'+(x.gain<0?'red':'green')+'">'+x.gain.toFixed(5)+'</td>']);
  }));
  const direct=rows[arm+'Direct'][d], wrong=rows[arm+'Wrong'][d];
  get('reference').textContent='Recent alone costs '+report.recent.toFixed(5)+' bits per subword.'+(miss?'':' Supplying the correct address directly restores '+pct(direct.exact)+' exactly and saves '+direct.gain.toFixed(5)+' bits per subword. The next address gives '+wrong.gain.toFixed(5)+' bits of savings.');
  grid('wins',dates,panel.map(group=>group[d].wins.map(v=>'<td>'+v+'</td>')));
}
get('switch').onchange=()=>{options();render();};
get('date').onchange=render;
options();render();
</script>
</html>'''


def render(r):
    data = {k: r[k] for k in ('rows', 'recent')}
    return PAGE.replace('__VERIFIED__', json.dumps(data, allow_nan=False).replace('<', r'\u003c'))


def main(out):
    r = load(out/'verified.json')
    assert r == load(out/'scores.json') and digest(out/'setup.json') == r['setup']
    (out/'access.html').write_text(render(r), encoding='utf-8')


if __name__ == '__main__':
    assert __debug__
    main(Path(sys.argv[1]))
