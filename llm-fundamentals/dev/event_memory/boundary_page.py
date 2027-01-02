"""Build the offline F674 boundary viewer from the fresh fit. No model calls."""
import argparse
import json
from pathlib import Path

import numpy as np


def check(ok, why):
    if not ok:
        raise ValueError(why)


def ids(wire):
    return np.ascontiguousarray(wire[..., :2]).view('<u2')[..., 0]


def build(folder, pieces):
    vocab = [bytes.fromhex(p).decode(errors='replace').strip() for p in json.loads(pieces.read_text())]
    stats = json.loads((folder / 'boundaries.json').read_text())
    with np.load(folder / 'confirm64.npz', allow_pickle=False) as f:
        keep = f['pos'] == 3
        x, y, form = [f[key][keep] for key in ('x', 'y', 'template')]
    n = len(y)
    check(x.shape == (10240, 64), 'Expected the fourth sentence in the F674 panel')
    # Recover the label vocabulary from the observed transfer sentences themselves.
    offsets = np.array([(1, 4, 6), (6, 4, 1)] * 3 + [(1, 5, 3), (6, 4, 0)])
    target = np.take_along_axis(x[:, 24:32], offsets[form], axis=1)
    words = np.full((3, len(vocab)), -1, int)
    words[np.arange(3), target] = y
    check(np.array_equal(words[np.arange(3), target], y), 'Inconsistent name or object')
    # One case for each of the eight word orders. Pick before looking at outputs.
    rng = np.random.default_rng(674)
    cases = [int(rng.choice(np.flatnonzero(form == t))) for t in range(8)]
    samples = [dict(row=i, sentence=[vocab[t] for t in x[i, 24:32]],
                    truth=[vocab[t] for t in target[i]], cuts=[]) for i in cases]
    other = (y + 1) % [32, 8, 32]
    origins = json.loads((folder / 'provenance.json').read_text())
    with np.load(folder / 'fresh' / 'answers64.npz', allow_pickle=False) as fresh:
        aligned = fresh['writer'][keep]
    with np.load(folder / 'boundaries.npz', allow_pickle=False) as z:
        check(np.array_equal(aligned, z['cut0_answer']), 'Aligned subset differs from fresh F674 answers')
        for key in [*(f'cut{i}' for i in range(8)), 'length128', 'length256', 'dual', 'dual_swap']:
            counts = stats[key]
            tokens = ids(z[key + '_wire'])
            a = z[key + '_answer']
            check(np.array_equal(words[np.arange(3), tokens], a), key + ' copied roles')
            truth, alternate = (other, y) if key == 'dual_swap' else (y, other)
            first = (a == truth).all(1)
            check(counts['rows'] == n and counts['first'] == int(first.sum()), key + ' count')
            if key.startswith('cut'):
                shift = int(key[-1])
                rotated = np.roll(x, -shift, axis=1)
                at = z[key + '_at'].astype(int)
                check(np.array_equal(tokens, np.take_along_axis(rotated, at, axis=1)), key + ' token origin')
                check((at // 8 == at[:, :1] // 8).all(), key + ' mixed leaves')
                for i, s in zip(cases, samples):
                    s['cuts'].append(dict(blocks=[vocab[t] for t in rotated[i, 16:32]],
                                          answer=[vocab[t] for t in tokens[i]], copied=at[i].tolist(),
                                          block=int(at[i, 0] // 8 + 1), ok=bool(first[i])))
            if key.startswith('dual'):
                two = ids(z[key + '_top_two'])
                check(np.array_equal(two[:, 0], tokens), key + ' first record')
                b = words[np.arange(3), two[:, 1]]
                second = (a == alternate).all(1)
                both = (first & (b == alternate).all(1)) | (second & (b == truth).all(1))
                for field, flag in [('second', second), ('either', first | second),
                                    ('both', first & second), ('top_two', both)]:
                    check(counts[field] == int(flag.sum()), key + ' ' + field)
        changed = (z['dual_answer'] != z['dual_swap_answer']).any(1).sum()
        check(changed == stats['changed_after_swap'], 'changed selection')
        # In the rendering test each pair and object has four forms and two directions.
        truth = y.reshape(-1, 16, 3)[:, :8]
        a = z['render_answer'].reshape(truth.shape)
        hit = (a == truth).all(2).reshape(-1, 4, 2)
        r = stats['render']
        check(hit.size == r['rows'] and hit.sum() == r['first'] and
              hit.sum((0, 2)).tolist() == r['by_template'], 'new sentence counts')
    return dict(stats=stats, samples=samples, origins=origins)


PAGE = r'''<!doctype html>
<html lang="en">
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>When does one event stop fitting? · F674</title>
<style>
*{box-sizing:border-box}
body{margin:0;background:#f6f8f6;color:#152f32;font:16px/1.5 system-ui,sans-serif}
main{max-width:1030px;margin:auto;padding:32px 22px}
a,header strong{color:#006e65;font-weight:650}
header{display:flex;justify-content:space-between;gap:10px;flex-wrap:wrap;font-size:.9rem}
h1{font:500 clamp(2.2rem,5vw,3.35rem)/1.12 Georgia,serif;letter-spacing:-.04em;margin:20px 0}
h2{font-size:1.32rem;letter-spacing:-.02em;margin:0}
p{margin:10px 0;color:#465e5f;max-width:87ch}
section{background:#fff;padding:22px 26px;border:1px solid #d6e0dc;border-radius:16px;margin:22px 0}
button,select{font:inherit;color:inherit;background:white;border:1px solid #a9c1bb;border-radius:8px;padding:8px;cursor:pointer;max-width:100%}
button:hover,select:hover{background:#e7f5ef}
button[aria-pressed=true]{background:#006e65;color:white;border-color:#006e65}
:focus-visible{outline:3px solid #b85f00;outline-offset:3px}
#cuts{display:grid;grid-template-columns:repeat(8,1fr);gap:7px;margin:14px 0}
#cuts strong{display:block;font-size:.98rem;font-variant-numeric:tabular-nums}
#sentence{font:1.38rem/1.5 Georgia,serif;color:#152f32}
#blocks{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:10px 0}
.block{border-radius:10px;background:#eef3f1;padding:12px}
.block b,small{font-size:.85rem;color:#496263}
.block span{display:inline-block;padding:3px 4px;margin:5px 2px 0 0}
.hit{color:#392d07;background:#ffe59b;font-weight:600;border-radius:4px}
.copied{box-shadow:inset 0 0 0 2px #006e65;border-radius:4px}
.match{color:#006e65}
.miss{color:#a4371d;text-decoration:underline;text-underline-offset:3px}
.status{font-weight:650;margin:10px 0}
table{width:100%;border-collapse:collapse;text-align:left;font-variant-numeric:tabular-nums}
td,th{padding:10px 6px;border-bottom:1px solid #d6e0dc;vertical-align:top}
th{font-weight:620}
td small{display:block}
.result{color:#006e65;font-weight:670}
#two{background:#f1f8f6}
@media(max-width:780px){#cuts{grid-template-columns:repeat(4,1fr)}#blocks{grid-template-columns:1fr}}
@media(max-width:560px){main{padding:20px 12px}section{padding:16px 12px}td,th{font-size:.86rem;padding:8px 3px}td small{font-size:.75rem}#cuts strong{font-size:.81rem}button{padding:7px 2px}}
</style>
<main>
<header><strong>F674 · Fresh model · Extra tests</strong><a href="index.html">← Compare readers</a></header>
<h1>When does one event stop fitting?</h1>
<p>The model splits a passage into blocks of eight pieces. Each block proposes a giver, an object and a recipient. All three must come from the same block. The tree keeps one complete proposal in 12 bytes. These extra tests explore the limits of that design. They are separate from the confirmation score.</p>
<section>
<h2>Move a cut through the same sentence</h2>
<p>Choose a shift. Each button shows the percentage of complete transfers recovered across all cases. Zero keeps the sentence in one block. Other shifts move the first pieces of the 64-piece passage to its end. The transfer itself stays intact.</p>
<div id="cuts" role="group" aria-label="Shift in pieces"></div>
<div id="total" class="status" aria-live="polite"></div>
<p id="source"></p>
<label>Example <select id="example"></select></label>
<div aria-live="polite">
<p id="sentence"></p>
<small>Bold gold pieces make up the transfer. Outlines show which pieces the model copied.</small>
<div id="blocks"></div>
<table aria-label="True and predicted transfer"><thead><tr><th scope="col">Source</th><th scope="col">Giver</th><th scope="col">Object</th><th scope="col">Recipient</th></tr></thead><tbody id="answers"></tbody></table>
<p id="verdict"></p>
</div>
<small>One fixed example per wording. Underlined values are incorrect. The model can copy a word even if it is the wrong kind of word.</small>
</section>
<section id="two">
<h2>One record can hold at most one transfer</h2>
<p>Two transfers use different people and objects. One record can cover at most half of the individual transfers, even when it gets one right in every passage. We also kept the two highest-scoring blocks in 24 bytes and checked both events in either order.</p>
<table aria-label="Two transfers"><thead><tr><th>Recovered</th><th>Original order</th><th>Swapped order</th></tr></thead><tbody id="dual"></tbody></table>
<p id="swap"></p>
<small>Keeping two proposals tests the available information. It does not test whether a question can retrieve the right one.</small>
</section>
<section>
<h2>More background, same transfer</h2>
<p>We left the transfer in the fourth block and appended unrelated sentences. This tests extra competition while the transfer stays aligned.</p>
<table aria-label="Longer passages"><thead><tr><th>Passage length</th><th>Whole transfer correct</th></tr></thead><tbody id="long"></tbody></table>
</section>
<section>
<h2>Four new sentence patterns</h2>
<p>Each new transfer fits in one block. The examples show the same direction using different wording. Scores cover all tested name pairs and objects.</p>
<table aria-label="New grammar"><thead><tr><th>Example wording</th><th>Whole transfer correct</th></tr></thead><tbody id="grammar"></tbody></table>
</section>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
const $=id=>document.getElementById(id);
const {stats,samples,origins}=JSON.parse($('data').textContent);
const number=n=>n.toLocaleString('en-US'), pct=(n,d)=>(100*n/d).toFixed(2)+'%';
function add(parent,tag,text,cls=''){
 const node=document.createElement(tag);node.textContent=text;node.className=cls;parent.append(node);return node;
}
function row(id,label,counts){
 const tr=add($(id),'tr','');add(tr,'th',label).scope='row';
 for(const [hits,total] of counts){
  const td=add(tr,'td','');add(td,'span',pct(hits,total),'result');add(td,'small',number(hits)+' / '+number(total));
 }
}
let shift=0;
for(let i=0;i<8;i++){
 const v=stats['cut'+i],button=add($('cuts'),'button','Shift '+i);
 add(button,'strong',pct(v.first,v.rows));
 button.onclick=()=>{shift=i;show()};
 $('example').add(new Option((i+1)+' · '+samples[i].sentence.join(' ').replace(' .','.'),i));
}
function show(){
 const sample=samples[+$('example').value],cut=sample.cuts[shift],v=stats['cut'+shift];
 [...$('cuts').children].forEach((b,i)=>b.setAttribute('aria-pressed',String(i===shift)));
 $('total').textContent='Shift '+shift+' · '+number(v.first)+' of '+number(v.rows)+' complete answers correct';
 const p=origins['cut'+shift];
 $('source').textContent=number(p.source)+' copied all three words from the actual transfer. '+number(p.accidental)+' got the right answer using a repeated word from the background. In '+number(p.literal_impossible)+' cases no block contained all three words.';
 $('sentence').textContent=sample.sentence.join(' ').replace(' .','.');
 $('blocks').replaceChildren();$('answers').replaceChildren();
 for(let j=0;j<2;j++){
  const box=add($('blocks'),'div','','block');add(box,'b','Block '+(3+j)+(cut.block===3+j?' · selected':''));
  const line=add(box,'div','');
  cut.blocks.slice(j*8,j*8+8).forEach((word,i)=>{
   const at=j*8+i,token=add(line,'span',word,at>=8-shift&&at<16-shift?'hit':'');
   if(cut.copied.includes(16+at))token.classList.add('copied');
  });
 }
 for(const [label,fields] of [['Original',sample.truth],['Prediction',cut.answer]]){
  const tr=add($('answers'),'tr','');add(tr,'th',label).scope='row';
  fields.forEach((word,i)=>add(tr,'td',word,word===sample.truth[i]?'':'miss'));
 }
 $('verdict').textContent=(cut.ok?'Correct. ':'Incorrect. ')+'The model chose block '+cut.block+'. Example row '+number(sample.row)+' in the filtered set, counting from zero.';
}
$('example').onchange=show;show();
for(const [key,name] of [['first','Earlier event'],['second','Later event'],['either','Either event'],['both','Both in 12 bytes'],['top_two','Both in 24 bytes']]){
 row('dual',name,[stats.dual,stats.dual_swap].map(s=>[s[key],s.rows]));
}
$('swap').textContent='Exchanging the two sentences changed the stored answer in '+number(stats.changed_after_swap)+' of '+number(stats.dual.rows)+' passages.';
for(const [k,s] of [[64,stats.cut0],[128,stats.length128],[256,stats.length256]])row('long',k+' pieces',[[s.first,s.rows]]);
const [a,o,b]=samples[0].truth;
const examples=[`Then ${a} gave ${b} a big ${o}.`,`${b} was handed the ${o} by ${a}.`,`The ${o} went from ${a} to ${b}.`,`The ${o} came to ${b} from ${a}.`];
stats.render.by_template.forEach((n,i)=>row('grammar',examples[i],[[n,stats.render.rows/4]]));
row('grammar','All four patterns',[[stats.render.first,stats.render.rows]]);
</script>
</html>'''


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder', 'pieces', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    payload = json.dumps(build(args.folder, args.pieces), separators=(',', ':')).replace('<', r'\u003c')
    args.output.write_text(PAGE.replace('__PAYLOAD__', payload), encoding='utf-8')
