"""Render checked event results and a fixed sample as one offline HTML file.

Run with PYTHONPATH=llm-fundamentals/dev. The first argument is the campaign
directory containing 668/ and in/. Use --config for additional readers or
confirmation panels. Config paths are relative to the campaign directory.
Each panel can supply its own description. Readers with the same experiment
prefix (e.g. 'F671 · …') share a filter. Set 'group' to override that prefix.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from event_memory.panel import HELD, NAMES, OBJECTS

DEFAULT = [
    dict(label="Study", path="668", split="study", decoder="F668 restored sentence", arms=[
        dict(path="668", key="direct", label="F668 · Direct reader",
             note="A trained network reads the two stored vectors directly."),
        dict(path="668", key="rule", label="F668 · Decoded text + rule",
             note="A decoder gets the passage length. A hand-written rule then reads the restored text. This is a diagnostic."),
    ])
]
SCORES = ('count', 'exact', 'quartets')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def descend(data, key):
    for part in key.split('.') if key else ():
        data = data[part]
    return data


def verify(rows, answer, report, length, label):
    """Recount every displayed measure and compare the aggregates with the report."""
    y = rows['y']
    check(answer.shape == y.shape and answer.dtype.kind in 'iu', label + ' answer shape')
    valid = (answer >= -1) & (answer < [len(NAMES), len(OBJECTS), len(NAMES)])
    check(valid.all(), label + ' answer vocabulary')
    hits = answer == y
    exact = hits.all(1)
    # Columns are passages, exact answers, complete sets of four, and three fields.
    metrics = np.column_stack((np.ones(len(y), int), exact,
                               np.repeat(exact.reshape(-1, 4).all(1), 4), hits))
    family, pos = rows['family'], rows['pos']
    new = np.isin(pos, HELD[length])
    groups = {'all': np.ones(len(y), bool)}
    groups.update({f'pos{i}': pos == i for i in range(length // 8)})
    for f in range(4):
        for suffix, flag in [('seen', ~new), ('new', new)]:
            if flag.any():
                groups[f'f{f}_{suffix}'] = (family == f) & flag
    for group, take in groups.items():
        v = report[group]
        observed = metrics[take].sum(0)
        observed[2] //= 4
        expected = [v[k] for k in SCORES] + v['by_field']
        check(observed.tolist() == expected, f'{label} {length} {group} disagrees with saved results')
    return metrics


def load_arm(root, arm, length, rows, split):
    """Extra arms can point to a directory with only predictions and scores."""
    folder = root / arm['path']
    params = dict(k=length, split=split)
    name = arm.get('answers', 'answers{k}.npz').format(**params)
    with np.load(folder / name, allow_pickle=False) as pred:
        answer = pred[arm['key']]
    other = folder / arm.get('panel', '{split}{k}.npz').format(**params)
    if other.exists() and other.resolve() != rows['source'].resolve():
        with np.load(other, allow_pickle=False) as data:
            for key in ('x', 'y', 'family', 'pos'):
                if key in data:
                    check(np.array_equal(data[key], rows[key]), f'{other} inconsistent {key}')
    scores = read(folder / arm.get('results', 'results.json').format(**params))
    scores = descend(scores, arm.get('score_key', '{k}.' + arm['key']).format(**params))
    return answer, verify(rows, answer, scores, length, arm['label'])


def panel(root, setup, pieces):
    """Sample two quartets per position and wording family, without using outcomes."""
    split = setup.get('split', 'study')
    arms = setup['arms']
    out = dict(label=setup['label'], arms=[], cells=[], split=split)
    check(arms and len({a['label'] for a in arms}) == len(arms), 'Use distinct reader labels')
    for arm in arms:
        prefix, _, _ = arm['label'].partition(' · ')
        group = arm.get('group', prefix if prefix.startswith('F') and prefix[1:].isdigit() else '')
        out['arms'].append(dict(label=arm['label'], note=arm.get('note', ''), group=group))
    groups = {a['group'] for a in out['arms']}
    intro = []
    if {'direct', 'rule'} <= {a['key'] for a, row in zip(arms, out['arms']) if row['group'] == 'F668'}:
        intro.append('Both F668 readers use the same summary. One reads it directly. The other restores the text first.')
    if 'F670' in groups:
        intro.append('F670 learns to write its own summary of the same passage.')
    if 'F671' in groups:
        intro.append('F671 uses a local model or E5 to represent words. Compare each model with and without sentence context.')
    out['description'] = setup.get('description', ' '.join(intro))

    def text(ids):
        return b''.join(pieces[int(i)] for i in ids).decode('utf-8', errors='replace').strip()

    for length, hidden in HELD.items():
        path = root / setup['path'] / setup.get('panel', '{split}{k}.npz').format(split=split, k=length)
        with np.load(path, allow_pickle=False) as data:
            rows = {k: data[k] for k in ('x', 'y', 'pair', 'family', 'pos', 'template', 'flip')}
            decoded = data['decoded'] if 'decoded' in data and setup.get('decoded', True) else None
        rows['source'] = path
        x, y = rows['x'], rows['y']
        n = len(y)
        check(x.shape == (n, length) and y.shape == (n, 3) and n % 4 == 0, f'{path} bad panel')
        check(x.min() >= 0 and x.max() < len(pieces), f'{path} bad token')
        if decoded is not None:
            check(decoded.shape == x.shape and decoded.min() >= 0 and decoded.max() < len(pieces),
                  f'{path} bad reconstruction')
        order = 2 * (rows['template'] % 2) + rows['flip']
        check(np.all(order.reshape(-1, 4) == np.arange(4)), f'{path} quartet order')
        check(np.all(y[::2] == y[1::2, ::-1]) and np.all(y[::4] == y[2::4]), f'{path} quartet answers')
        for key in ('family', 'pos'):
            check(np.all(rows[key].reshape(-1, 4) == rows[key][::4, None]), f'{path} mixed {key}')
        pairs = len(np.unique(rows['pair'], axis=0))
        check(out.setdefault('pairs', pairs) == pairs, 'Inconsistent actor pair count')
        predictions, metrics = zip(*(load_arm(root, arm, length, rows, split) for arm in arms))
        for family in range(4):
            for pos in range(length // 8):
                mask = (rows['family'] == family) & (rows['pos'] == pos)
                totals = np.stack([m[mask].sum(0) for m in metrics])
                totals[:, 2] //= 4
                examples = []
                rng = np.random.default_rng([668, length, family, pos])
                for start in rng.choice(np.flatnonzero(mask)[::4], size=2, replace=False):
                    block = x[start:start+4].reshape(4, -1, 8)
                    context = np.delete(block, pos, axis=1)
                    check(np.all(context == context[:1]), 'Different surroundings within a quartet')
                    examples.append(dict(
                        row=int(start), before=text(x[start, :pos*8]), after=text(x[start, (pos+1)*8:]),
                        sentences=[text(ids) for ids in block[:, pos]],
                        restored=[text(ids) for ids in decoded[start:start+4, pos*8:(pos+1)*8]]
                        if decoded is not None else None,
                        answers=[a[start:start+4].tolist() for a in (y, *predictions)]))
                out['cells'].append(dict(k=length, f=family, p=pos, held=pos in hidden,
                                         scores=totals.tolist(), examples=examples))
    out['decoder'] = setup.get('decoder', 'Decoded sentence from the original summary')
    out['decoder_group'] = setup.get('decoder_group', 'F668' if out['decoder'].startswith('F668 ') else '')
    return out


def render(root, output, config=None, vocab=None, boundaries=False):
    setups = read(config) if config else DEFAULT
    pieces = [bytes.fromhex(p) for p in read(vocab or root / 'in/exp_00257/001_corpus/pieces.json')]
    check(setups and len(pieces) == 10000, 'Expected panels and the F257 vocabulary')
    data = dict(names=NAMES, objects=OBJECTS, sets=[panel(root, s, pieces) for s in setups])
    encoded = json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    links = '<a href="boundaries.html">Try the cut and two-event tests →</a>' if boundaries else ''
    output.write_text(PAGE.replace('__DATA__', encoded).replace('__MORE__', links), encoding='utf-8')
    print(output, output.stat().st_size, 'bytes')


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Who gave what to whom? · Event summaries</title>
<style>
:root{--ink:#152f32;--teal:#006e65;--mist:#e6f3f0;--soft:#516566;--line:#d8e1df;--rust:#9f4224}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f6;color:var(--ink);font:16px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:1120px;margin:auto;padding:36px 28px 52px}
h1,h2,p,blockquote{margin:0}
h1{font:500 clamp(2.2rem,5vw,3.8rem)/1.12 Georgia,serif;letter-spacing:-.045em;margin:12px 0}
h2{font-size:1.35rem;letter-spacing:-.03em;font-weight:660}
.kicker{font:700 .76rem/1.5 system-ui;color:var(--teal);letter-spacing:.135em;text-transform:uppercase}
header p{max-width:790px;font-size:1.07rem}
header,.muted,small{color:var(--soft)}
header h1{color:var(--ink)}
a{color:var(--teal);font-size:.94rem;font-weight:600;text-underline-offset:4px}
section,details{scroll-margin-top:12px}
section{background:white;border:1px solid var(--line);border-radius:18px;padding:23px 26px;margin-top:24px}
.flex{display:flex;align-items:center;gap:12px 18px;flex-wrap:wrap}
.between{justify-content:space-between}
small,.small{font-size:.86rem;line-height:1.45}
.controls{margin:16px 0;align-items:flex-end}
label{font-weight:600;font-size:.83rem;color:var(--soft)}
select,button{font:500 .94rem/1.2 system-ui;color:var(--ink);border:1px solid #b8c9c5;border-radius:8px;background:#fff;cursor:pointer;min-height:40px;padding:8px 12px;max-width:100%}
select{display:block;margin-top:5px}
button:hover,select:hover{background:#f0f8f6;border-color:var(--teal)}
button[aria-pressed=true]{background:var(--teal);color:white;border-color:var(--teal)}
:focus-visible{outline:3px solid #b76300;outline-offset:3px}
.filters{display:flex;gap:6px;flex-wrap:wrap}
#description{margin-top:8px;max-width:96ch}
#readers{margin:8px 0 14px;background:#f3f7f5;border-radius:10px}
#readers summary{padding:10px 12px;color:var(--teal)}
#readers[open] summary{padding-bottom:4px}
#presets{padding:8px 12px}
#options{padding:4px 12px 14px;display:grid;gap:8px 16px;grid-template-columns:repeat(auto-fit,minmax(min(235px,100%),1fr))}
#options label{cursor:pointer;display:grid;grid-template-columns:20px 1fr;gap:2px 6px;color:var(--ink);font-size:.9rem;padding:4px 0}
#options small{font-weight:400;grid-column:2}
#options input{width:18px;height:18px;accent-color:var(--teal);margin:2px 0}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;text-align:left}
th,td{padding:14px 10px;vertical-align:top;border-bottom:1px solid var(--line)}
th:first-child{padding-left:0}
th:last-child,td:last-child{padding-right:0}
thead th{padding-top:5px;padding-bottom:8px;font-size:.84rem;font-weight:620;color:var(--soft)}
@media(min-width:751px){
 thead th{position:sticky;top:0;background:white;z-index:1;box-shadow:0 1px var(--line)}
 #score.compact td,#score.compact tbody th{padding-block:9px}
 #score.compact td{font-size:1.1rem}
 #score.compact .bar{margin:3px 0;height:5px}
}
tbody tr.start{border-top:2px solid #a7bdb8}
tbody th{font-weight:630;font-size:.96rem}
th small{display:block;margin-top:4px;font-weight:400;max-width:32ch}
#score td{width:17%;font-weight:650;font-size:1.24rem}
td small{display:block;font-weight:400;font-size:.79rem}
.bar{display:block;position:relative;height:7px;margin:7px 0;background:#e8efec;border-radius:8px;overflow:hidden}
.bar i{display:block;height:100%;background:var(--color)}
.foot{margin-top:12px;max-width:95ch}
.note{margin-top:14px;padding:12px 16px;border-left:3px solid #148b7f;background:#f1f8f6}
.sectionnum{font-weight:500;color:var(--teal);margin-right:.6em}
#example .controls{padding-top:2px}
blockquote{font:1.22rem/1.72 Georgia,serif;color:#364e50;padding:13px 0 15px}
mark{background:#ffedb6;color:#342e18;padding:3px 1px;box-decoration-break:clone;-webkit-box-decoration-break:clone}
#answers{margin-top:14px}
#answers tr th:first-child{width:32%}
#answers td{width:17%;vertical-align:middle;font-weight:530}
#answers tr.truth{background:#eef7f4}
#answers tr.truth th{padding-left:10px}
.bad{color:var(--rust);text-decoration:underline;text-decoration-style:dotted;text-underline-offset:5px}
.good{color:var(--teal)}
.miss{color:var(--rust)}
#decoded{border-bottom:1px solid var(--line);padding:0 0 12px;margin-bottom:12px}
details{margin-top:22px;font-size:.94rem;color:var(--soft)}
summary{font-weight:650;color:var(--ink);cursor:pointer}
details p{margin:8px 0;max-width:90ch}
#panels{margin-top:20px}
#panels:empty{display:none}
[hidden]{display:none!important}
@media(max-width:750px){
 main{padding:23px 14px 34px}
 section{padding:16px;border-radius:14px}
 header p{font-size:1rem}
 .controls{gap:10px}
 .controls label{max-width:100%}
 select,button{min-height:42px;font-size:.9rem;padding:7px 9px}
 #score,#answers,tbody{display:block}
 thead{position:absolute;clip-path:inset(100%);width:1px;height:1px;overflow:hidden}
 tbody tr{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:9px 15px;border-top:1px solid var(--line);padding:12px 0}
 tbody th{grid-column:1/-1}
 #score td,#answers td,#answers tr th:first-child{padding:0;width:auto;border:none}
 tbody th{padding:0;border:none}
 th small{max-width:none}
 td::before{content:attr(data-heading);display:block;font-size:.78rem;font-weight:500;color:var(--soft)}
 #answers tr.truth{padding:10px 8px}
 #answers tr.truth th{padding:0}
 .bar{margin:4px 0}
 .small,small{font-size:.83rem}
 blockquote{font-size:1.11rem}
}
</style>
<main>
<header>
<div class="flex between"><span class="kicker">Associative memory &nbsp; / &nbsp; Event summaries</span>__MORE__<a href="#example">Jump to examples ↓</a></div>
<h1>Who gave what to whom?</h1>
<p>One person gives an object to another. We supply the correct passage every time. Can a reader recover both names, the object and the direction of the transfer from a summary?</p>
</header>
<div class="filters" id="panels" role="group" aria-label="Evaluation set"></div>
<section id="comparison" aria-labelledby="scoretitle">
<div class="flex between"><h2 id="scoretitle"><span class="sectionnum">01</span>What survives compression?</h2><small id="sample"></small></div>
<p id="description" class="muted"></p>
<div class="controls flex">
<label>Count as correct<select id="metric">
<option value="1">All three fields</option><option value="2">All four versions</option>
<option value="3">Giver alone</option><option value="4">Object alone</option><option value="5">Recipient alone</option></select></label>
<label>Wording<select id="word"><option value="all">All wording</option>
<option value="familiar">Practiced wording</option><option value="held">Unpracticed wording</option>
<option value="0">Gave to / got from</option><option value="1">Handed to / received from</option>
<option value="2">Sent to / took from</option><option value="3">Gave someone / was given</option></select></label>
<label>Transfer location<select id="place"><option value="all">All positions</option>
<option value="seen">Practiced positions</option><option value="held">Unpracticed positions</option></select></label>
</div>
<details id="readers">
<summary id="selection">Choose readers for both tables</summary>
<div id="presets" class="filters" role="group" aria-label="Show all readers or one experiment"></div>
<div id="options" role="group" aria-label="Choose individual readers. Keep at least one selected."></div>
</details>
<table id="score" aria-label="Accuracy by passage length"><thead><tr><th scope="col">Reader</th><th scope="col">8 pieces</th><th scope="col">16 pieces</th><th scope="col">32 pieces</th><th scope="col">64 pieces</th></tr></thead><tbody></tbody></table>
<p class="muted foot small" id="legend" aria-live="polite"></p>
<p class="note small">Each sentence uses eight subword pieces, including the period. Longer passages surround the transfer with unrelated sentences. The examples below follow the wording and location filters.</p>
</section>
<section id="example" aria-labelledby="exampletitle">
<div class="flex between"><h2 id="exampletitle"><span class="sectionnum">02</span>Try the same event four ways</h2>
<div class="flex"><a href="#comparison">Back to scores ↑</a><button id="next" type="button">Next example &nbsp; →</button></div></div>
<div class="flex controls">
<label>Passage length<select id="length"></select></label>
<label>Transfer sentence<select id="position"></select></label>
<label>Wording pair<select id="family"></select></label>
</div>
<div class="filters">
<button type="button" aria-pressed="false" id="rephrase">Mention recipient first</button>
<button type="button" aria-pressed="false" id="reverse">Reverse the transfer</button>
</div>
<blockquote id="passage"></blockquote>
<div class="small muted" id="decoded"></div>
<div class="flex between"><small id="case" aria-live="polite"></small><a href="#readers" id="edit"></a></div>
<table id="answers" aria-label="Expected and reported answers for the selected passage"><thead><tr><th scope="col">Source</th><th scope="col">Giver</th><th scope="col">Object</th><th scope="col">Recipient</th><th scope="col">Result</th></tr></thead><tbody></tbody></table>
<p class="muted small foot">Underlined fields differ from the original. A dash means a missing answer or a selected word outside the expected vocabulary. Either counts as a miss. Changing the wording keeps the transfer intact. Reversing it exchanges the two people.</p>
</section>
<details>
<summary>How to read these results</summary>
<p>The test uses scripted sentences with 32 familiar names and eight objects. The pairs of people are new. A reader can recognize each word and still put the people in the wrong roles. We score the order, even if the same two names appear.</p>
<p>The first two wording pairs were practiced. The last two were held back. The unpracticed locations are sentence 2 of 4 and sentences 3 and 6 of 8. The grammar rule knows all sentence patterns by design.</p>
<p>The location and wording filters refer to the supervised event training. A pretrained word model may already have encountered these constructions. Each percentage pools the selected test cases. The four versions share names, object and surroundings. They differ in direction and which name appears first. They are related cases. The figures describe this test set only.</p>
<p>For each length, location and wording pair, the examples use two groups of four chosen with a fixed seed before looking at the predictions. The tables above count every test case. The sentence highlight is for the viewer. The original direct reader receives no location hint.</p>
</details>
</main>
<script id="data" type="application/json">__DATA__</script>
<script>
'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('data').textContent);
const lengths=[8,16,32,64];
const count=n=>n.toLocaleString('en-US');
const add=(parent,tag,text,css='')=>{
 const el=document.createElement(tag);el.textContent=text;el.className=css;parent.append(el);return el;
};
const head=(row,text)=>{const h=add(row,'th',text);h.scope='row';return h};
const field=(row,text,label,css='')=>{const td=add(row,'td',text,css);td.dataset.heading=label;return td};
const colors=['#00796e','#ae562b','#6551a7','#1669a0','#923e71'];
const legends=['','Every field must match in each passage.','All four versions must be entirely correct. Counts refer to groups of four.',
 'Only the giver has to match.','Only the object has to match.','Only the recipient has to match.'];
let current=data.sets[0], filtered=[], example=0;
// Keep the original index for both tables. Hiding readers never changes a case or a score.
function choosePanel(panel){
 current=panel;
 const arms=panel.arms;
 if(!panel.visible)panel.visible=new Set(arms.keys());
 const groups=[...new Set(arms.map(a=>a.group))];
 arms.forEach(arm=>{arm.color=colors[groups.indexOf(arm.group)%colors.length]});
 $('description').textContent=panel.description;
 $('description').hidden=!panel.description;
 $('readers').hidden=$('edit').hidden=arms.length<2;
 $('options').replaceChildren();
 $('presets').replaceChildren();
 const boxes=arms.map((arm,i)=>{
  const label=add($('options'),'label','');
  const box=add(label,'input','');box.type='checkbox';
  add(label,'span',arm.label);
  if(arm.note)add(label,'small',arm.note);
  box.onchange=()=>{
   if(box.checked)panel.visible.add(i);else panel.visible.delete(i);
   refresh();
  };
  return box;
 });
 function preset(text,group){
  const btn=add($('presets'),'button',text);
  btn.onclick=()=>{
   panel.visible=new Set(arms.flatMap((arm,i)=>!group||arm.group===group?[i]:[]));
   refresh();
  };
 }
 preset('Show all');
 if(groups.length>1)for(const group of groups)if(group)preset(group+' only',group);
 function refresh(){
  const size=panel.visible.size;
  boxes.forEach((box,i)=>{
   box.checked=panel.visible.has(i);
   box.disabled=box.checked&&size===1;
  });
  $('selection').textContent='Choose readers for both tables · '+size+' of '+arms.length+' shown';
  $('edit').textContent='Choose readers · '+size+' of '+arms.length;
  scores();
 }
 refresh();
}
$('edit').onclick=()=>{$('readers').open=true};
function readerRow(body,arm){
 const previous=body.lastElementChild?.dataset.group;
 const row=body.insertRow();
 row.dataset.group=arm.group;
 if(previous&&previous!==arm.group)row.className='start';
 head(row,arm.label);
 return row;
}
function fill(id,values,format){
 const select=$(id), before=Number(select.value);
 select.replaceChildren(...values.map(v=>new Option(format(v),v)));
 if(values.includes(before))select.value=before;
}
function scores(){
 const m=Number($('metric').value),w=$('word').value,p=$('place').value;
 filtered=current.cells.filter(c=>(w==='all'||(w==='familiar'&&c.f<2)||(w==='held'&&c.f>1)||String(c.f)===w)
  &&(p==='all'||c.held===(p==='held')));
 const body=$('score').tBodies[0];body.replaceChildren();
 const compact=current.visible.size>4;
 $('score').classList.toggle('compact',compact);
 current.arms.forEach((arm,i)=>{
  if(!current.visible.has(i))return;
  const row=readerRow(body,arm);
  if(arm.note&&!compact)add(row.cells[0],'small',arm.note);
  lengths.forEach(k=>{
   const selected=filtered.filter(c=>c.k===k).map(c=>c.scores[i]);
   const total=selected.reduce((a,x)=>a+x[0],0)/(m===2?4:1), right=selected.reduce((a,x)=>a+x[m],0);
   const pct=total?100*right/total:0;
   const td=field(row,total?pct.toFixed(2)+'%':'—',k+' pieces');
   if(!total){add(td,'small','No such positions');return}
   const bar=add(td,'span','','bar');bar.setAttribute('aria-hidden','true');
   bar.style.setProperty('--color',arm.color);
   add(bar,'i','').style.width=pct+'%';
   add(td,'small',count(right)+' / '+count(total));
  });
 });
 $('legend').textContent=legends[m]+(m===2?'':' Counts show correct answers over all eligible cases.');
 $('sample').textContent=current.pairs+' new name pairs · '+current.label;
 fill('length',[...new Set(filtered.map(c=>c.k))],k=>k+' pieces');
 locations();
}
function locations(){
 const cells=filtered.filter(c=>c.k===Number($('length').value));
 fill('position',[...new Set(cells.map(c=>c.p))],p=>(p+1)+' of '+cells[0].k/8+(cells.find(c=>c.p===p).held?' · unpracticed':''));
 fill('family',[...new Set(cells.map(c=>c.f))],f=>$('word').options[3+f].text);
 show();
}
function active(){
 return filtered.find(c=>c.k===+$('length').value&&c.f===+$('family').value&&c.p===+$('position').value);
}
function show(){
 const cell=active(),ex=cell.examples[example];
 const alt=$('rephrase').getAttribute('aria-pressed')==='true',rev=$('reverse').getAttribute('aria-pressed')==='true';
 const v=2*Number(alt)+Number(rev);
 const passage=$('passage');passage.textContent=ex.before+' ';
 add(passage,'mark',ex.sentences[v]);passage.append(' '+ex.after);
 $('decoded').hidden=!ex.restored||(current.decoder_group&&
   !current.arms.some((a,i)=>current.visible.has(i)&&a.group===current.decoder_group));
 if(ex.restored)$('decoded').textContent=current.decoder+' · '+ex.restored[v];
 $('case').textContent=(cell.f<2?'Practiced wording':'Unpracticed wording')+' · '+(cell.held?'Unpracticed':'Practiced')+
  ' location · '+(alt?'Recipient':'Giver')+' first · '+current.split+cell.k+' row '+count(ex.row+v)+' (zero-based)';
 const body=$('answers').tBodies[0];body.replaceChildren();
 const target=ex.answers[0][v];
 ex.answers.forEach((values,i)=>{
  if(i&&!current.visible.has(i-1))return;
  const row=i?readerRow(body,current.arms[i-1]):body.insertRow(),a=values[v],ok=a.every((x,j)=>x===target[j]);
  if(!i){row.className='truth';head(row,'Original event')}
  a.forEach((x,j)=>{
   const td=field(row,'',['Giver','Object','Recipient'][j]);
   add(td,'span',x<0?'—':(j===1?data.objects:data.names)[x],x!==target[j]?'bad':'');
  });
  const result=!i?'Reference':ok?'Correct':a.every(x=>x<0)?'No answer':a.some(x=>x<0)?'Invalid field':a[0]===target[2]&&a[2]===target[0]?'Roles swapped':
   a[0]!==target[0]||a[2]!==target[2]?'Name error':'Object error';
  field(row,result,'Result',i?(ok?'good':'miss'):'muted');
 });
}
if(data.sets.length>1)data.sets.forEach((s,i)=>{
 const button=add($('panels'),'button',s.label);
 button.setAttribute('aria-pressed',String(i===0));
 button.onclick=()=>{
  for(const b of $('panels').children)b.setAttribute('aria-pressed',String(b===button));
  choosePanel(s);
 };
});
for(const id of ['metric','word','place'])$(id).onchange=scores;
$('length').onchange=locations;
for(const id of ['family','position'])$(id).onchange=show;
for(const id of ['rephrase','reverse'])$(id).onclick=()=>{
 const b=$(id);b.setAttribute('aria-pressed',String(b.getAttribute('aria-pressed')!=='true'));show();
};
$('next').onclick=()=>{
 example=1-example;
 if(!example){
  const cells=filtered.filter(c=>c.k===+$('length').value);
  const next=cells[(cells.indexOf(active())+1)%cells.length];
  $('family').value=next.f;$('position').value=next.p;
 }
 show();
};
choosePanel(current);
</script>
</html>
'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--vocab', type=Path)
    parser.add_argument('--boundaries', action='store_true')
    args = parser.parse_args()
    render(args.root, args.output or args.root / 'index.html', args.config, args.vocab, args.boundaries)
