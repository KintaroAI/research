"""Build the self-contained F679 explorer from open saved predictions, offline."""
import json
from pathlib import Path
import sys

import numpy as np

METHODS = ('original', 'native', 'rewrite', 'init', 'R', 'RC', 'RP', 'RCP')
CONDITIONS = ('clean', 'middle', 'left', 'right')


def check(ok, why):
    if not ok:
        raise ValueError(why)


def labels(x, y, pieces):
    """Validate the role mapping on the familiar grammar only."""
    names = 'Tom Sam Tim Max Ben Jack Lily Emma Lucy Anna Sue Jane Bob Amy Mia Timmy Sally John Mary Sarah Sara Billy Daisy Buddy Ollie Lila Jen Leo Jim Joe Bella Mark'.split()
    things = 'ball book cup box toy hat bag pen'.split()
    inverse = {s: i for i, s in enumerate(pieces)}
    code = lambda w: inverse[(' '+w).encode()]
    verbs = list(map(code, ['gave', 'got', 'handed', 'received']))
    familiar = np.isin(x[:, 6], verbs) & (x[:, 7] == code('the'))
    # Check the supplied targets against both argument orders.
    swap = np.isin(x[:, 6], verbs[1::2])
    expected = np.column_stack((np.where(swap, x[:,10], x[:,5]), x[:,8],
                                np.where(swap, x[:,5], x[:,10])))
    tables = (names, things, names)
    decoded = np.stack([np.array(list(map(code,w)))[i] for w,i in zip(tables,y.T)],1)
    check(familiar.any() and np.array_equal(decoded[familiar], expected[familiar]), 'Role targets')
    return familiar, tables


def shared(ids):
    return np.concatenate((ids[:,0,4:],ids[:,1,4:]),1), np.concatenate((ids[:,1,:4],ids[:,2,:4]),1)


def load(out, dataset, pieces):
    records, totals, cases = {}, {}, []
    chosen = set()
    vocab = {}
    x = None

    def text(arr):
        return b''.join(pieces[i] for i in arr).decode('utf8',errors='replace')

    def example(msg, arm, omitted, mask):
        ix = next((int(i) for i in np.flatnonzero(mask & include) if i not in chosen),None)
        if ix is not None:
            cases.append(dict(i=ix, label=msg, arm=arm, omit=omitted))
            chosen.add(ix)

    for omit in CONDITIONS:
        records[omit], totals[omit] = {}, {}
        for arm in METHODS:
            file = out/f'{arm}-{omit}-{dataset}.npz'
            if not file.exists() and (arm == 'init' or (omit!='clean' and arm in METHODS[:3])):
                continue
            with np.load(file,allow_pickle=False) as f:
                if x is None:
                    x = f['x']
                    n = len(x)
                    check(x.shape == (n,16) and n>0,'Expected 16-piece open passages')
                    include = np.ones(n,bool)
                    y = f['y'] if dataset=='roles' else None
                    if y is not None:
                        include, tables = labels(x,y,pieces)
                check(np.array_equal(x,f['x']),f'Row mismatch in {file}')
                ids, merged = f['ids'], f['consensus']
                check(ids.shape==(n,3,8) and merged.shape==(n,16),f'Window shape in {file}')
                for v in (x,ids,merged):
                    check(v.dtype.kind in 'iu' and 0<=v.min() and v.max()<len(pieces),f'Invalid ID in {file}')
                pred = f['prediction'] if y is not None else None
                if pred is not None:
                    check(pred.shape==y.shape==(n,3) and np.array_equal(f['y'],y),'Role rows')
                    check(all(0<=c.min() and c.max()<len(t) for t,c in zip(tables,pred.T)), 'Role ID')
                    if 'family' in f:
                        check(np.array_equal(f['family']<2,include),'Familiar family mask')
            left,right = shared(ids)
            wrong = (left==right) & (left!=x[:,4:12])
            exact = (ids == np.stack([x[:,i:i+8] for i in (0,4,8)],1)).all(2)
            s2 = exact[:,1]
            valid = slice(4 if omit=='left' else 0, 12 if omit=='right' else 16)
            full = (merged[:,valid]==x[:,valid]).all(1)
            stats = dict(n=int(include.sum()), middle=int(s2[include].sum()),
                         triple=int(exact[include].all(1).sum()),
                         full=int(full[include].sum()), wrong=int(wrong[include].sum()))
            if pred is not None:
                event = (pred == y).all(1)
                stats['role'] = int(event[include].sum())
            records[omit][arm] = ids,merged,pred
            totals[omit][arm] = stats
            if arm=='RCP' and omit in ('clean','middle'):
                base = (records[omit]['R'][0][:,1] == x[:,4:12]).all(1)
                k = 'S2 hidden' if omit=='middle' else 'All present'
                example(k+' · RCP recovers S2, R misses',arm,omit,s2 & ~base)
                example(k+' · R recovers S2, RCP misses','R',omit,base & ~s2)
            if arm=='RCP' and omit=='clean':
                example('Three windows intact',arm,omit,exact.all(1) & full)
                example('Merged text rescued an error',arm,omit,~s2 & full)
            if arm in ('RCP','R') and omit in ('clean','middle'):
                k = f'{arm} · '+('all present' if omit=='clean' else 'middle hidden')
                example(k+' · same wrong piece',arm,omit,wrong.any(1))
                if pred is not None:
                    example(k+' · exact wording, wrong roles',arm,omit,s2 & ~event)
                    example(k+' · roles survived a word error',arm,omit,~s2 & event)
            if arm=='RCP' and omit=='middle':
                example('Recover S2 from S1 and S3',arm,omit,s2 & full)
                example('S2 still incomplete',arm,omit,~s2)
            if arm=='RCP' and omit in ('left','right'):
                example(('Left' if omit=='left' else 'Right')+' edge unseen',arm,omit,
                        full & (merged!=x).any(1))
    # Start from predefined rows. The later cases deliberately expose contrasts.
    for i in np.flatnonzero(include)[:3]:
        if i not in chosen:
            cases.insert(0,dict(i=int(i),label='Opening example',arm='RCP',omit='clean'))
    cases.sort(key=lambda c:(c['label']!='Opening example', c['i'] if c['label']=='Opening example' else 0))

    def words(row):
        return [table[item] for table,item in zip(tables,row)]

    def use(arr):
        for i in arr.ravel():
            vocab[int(i)] = pieces[i].decode('utf8',errors='replace')
        return arr.tolist()

    for case in cases:
        i = case['i']
        case.update(x=use(x[i]), text=text(x[i]), results={})
        if y is not None:
            case['role'] = words(y[i])
        for omit,by_arm in records.items():
            pack = case['results'][omit] = {}
            for arm,(ids,merged,pred) in by_arm.items():
                sample = pack[arm] = dict(ids=use(ids[i]), merged=use(merged[i]), text=text(merged[i]))
                if y is not None:
                    sample['role'] = words(pred[i])
    return dict(rows=cases, totals=totals, vocab=vocab)


PAGE = r'''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>F679 · What comes back from S4?</title>
<style>
:root{--ink:#142f31;--green:#006e61;--light:#dff2eb;--line:#d5e1dc;--muted:#496260;--red:#972d1e}
*{box-sizing:border-box}
body{margin:0;background:#f6f8f5;color:var(--ink);font:16px/1.45 system-ui,sans-serif}
main{max-width:1190px;margin:auto;padding:25px 22px 36px}
h1{font:500 clamp(2rem,4vw,3.1rem)/1.13 Georgia,serif;letter-spacing:-.04em;margin:10px 0}
h2{font-size:1.06rem;margin:0 0 7px}
p{margin:5px 0;color:var(--muted)}
header{color:var(--green);font-size:.92rem;font-weight:660}
section{margin-top:17px;padding:18px 20px;background:white;border:1px solid var(--line);border-radius:15px}
.fields{display:grid;grid-template-columns:1fr 2fr 1fr 1.25fr;gap:11px}
label{font-size:.85rem;min-width:0;color:var(--muted);font-weight:600}
select{display:block;margin-top:4px;width:100%;font:500 .93rem system-ui;padding:8px;border:1px solid #9fb6ad;border-radius:7px;color:var(--ink);background:white}
#about{font-size:.91rem;margin-top:11px}
#notice{font-size:.9rem;margin:8px 0 0;padding:8px 13px;background:#fff4d6;border-radius:7px;color:#6d4300}
#source,#result{font:1.2rem/1.42 Georgia,serif;color:var(--ink);white-space:pre-wrap;overflow-wrap:anywhere}
#source::before,#result::before{display:inline-block;width:78px;font:600 .84rem system-ui;color:var(--muted)}
#source::before{content:'Original'}
#result::before{content:'Merged'}
.scroll{overflow-x:auto;max-width:100%;padding:4px 0}
#board{display:grid;grid-template-columns:75px repeat(16,minmax(0,1fr));grid-auto-rows:35px;gap:3px;min-width:860px;align-items:stretch}
#board>*{display:flex;align-items:center;justify-content:center;font-size:.87rem;font-weight:540}
#board .name{justify-content:start;position:sticky;left:0;background:white;z-index:1}
#board .num{color:var(--muted);font-size:.8rem}
.cell{border-radius:5px;cursor:pointer;overflow:hidden;background:#edf1f0;color:#264844;white-space:nowrap;letter-spacing:-.02em}
.cell.good{background:var(--light);color:#005648}
.cell.bad,.bad{background:#ffebe5;color:var(--red)}
.cell.same,.same{background:#fee3d6;box-shadow:inset 0 -3px 0 #ab4029}
.cell.focus{outline:2px solid #275981;outline-offset:-2px}
.cell.blind,.blind{background-image:repeating-linear-gradient(135deg,#e8af572b 0px,#e8af572b 4px,transparent 4px,transparent 8px)}
.cell span{overflow:hidden;text-overflow:ellipsis;max-width:100%;padding:3px}
.hint,small,#inspect{font-size:.85rem;color:var(--muted)}
#inspect{white-space:pre-wrap;padding:6px 10px;background:#eff3f6;border-radius:6px;overflow-wrap:anywhere}
.hint b{font-weight:550;padding:1px 5px;border-radius:3px;margin-right:2px;white-space:nowrap}
.hint{line-height:1.9}
.good{background:var(--light);color:#005648}
#counts{font-weight:650}
#roles{margin-top:10px;padding:10px 14px;border-left:3px solid var(--green);background:#f6faf7}
#roles b{font-weight:600}
#roles span{padding:1px 3px;border-radius:3px}
table{border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums;width:100%;min-width:565px}
td,th{padding:7px 10px;border-bottom:1px solid var(--line)}
td:first-child,th:first-child{text-align:left}
td small{display:inline-block;min-width:56px;font-size:.81rem}
th{font-size:.85rem;color:var(--muted);font-weight:590}
tbody tr{cursor:pointer}
tr.chosen,tr:hover{background:#e9f6ef}
button{font:600 .91rem system-ui;color:var(--green);background:transparent;border:none;cursor:pointer;padding:0}
:focus-visible{outline:2px solid #885012}
@media(max-width:860px){.fields{grid-template-columns:1fr 1fr}main{padding:17px 12px}section{padding:13px}.hint{line-height:1.7}#source,#result{font-size:1.06rem}}
@media(max-width:550px){label:nth-child(2){grid-column:1/-1;grid-row:2}label:first-child{grid-column:1/-1}td,th{padding:6px}td small{display:block;min-width:0}table{min-width:436px}}
</style>
<main><header>F679 · Overlapping memory</header>
<h1>What comes back from S4?</h1>
<p>One passage makes three overlapping summaries. The learned parent must restore all three in order. The middle one, S2, covers positions 5–12.</p>
<section>
<div class="fields">
<label>Open data<select id="set"><option value="stories">TinyStories</option><option value="roles">Familiar transfers</option></select></label>
<label>Example<select id="example"></select></label>
<label>Hidden before writing<select id="omit"><option value="clean">None</option><option value="middle">S2 · middle</option><option value="left">S1 · left</option><option value="right">S3 · right</option></select></label>
<label>Method<select id="method"></select></label>
</div>
<p id="about"></p><p id="notice" hidden></p>
</section>
<section>
<p id="source"></p><p id="result"></p>
<div class="scroll" tabindex="0" aria-label="Aligned token windows, scroll horizontally on narrow screens"><div id="board"></div></div>
<p class="hint"><b class="good">Correct</b> <b class="bad">Wrong</b> <b class="same">Same error</b> <b class="blind">Unseen</b> Scroll for all 16 pieces. Select a piece to inspect it.</p>
<p id="inspect"></p>
<p id="counts"></p>
<div id="roles" hidden></div>
</section>
<section>
<h2>Compare across all <span id="panel"></span></h2>
<p id="scope"></p>
<div class="scroll"><table><thead id="head"></thead><tbody id="summary"></tbody></table></div>
<p class="hint">Select a row to try that method on the same example. Overlapping children can agree on the same wrong piece. These count as shared errors. Merging averages the two probability distributions before choosing a piece.</p>
<small>Case choices include examples selected to expose differences. Panel totals include all eligible rows. Each piece is a subword or byte sequence. Leading spaces appear as · in the grid. IDs are exact even when isolated bytes cannot render as text.</small>
</section>
</main>
<script type="application/json" id="payload">__DATA__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('payload').textContent);
const el=id=>document.getElementById(id), tag=(name,text='',cls='')=>{let t=document.createElement(name);t.textContent=text;t.className=cls;return t};
const num=n=>n.toLocaleString('en-US');
const choices={original:'Original leaves',native:'Binary + splice',rewrite:'Binary + rewrite',init:'Untrained',R:'R',RC:'R + C',RP:'R + P',RCP:'R + C + P'};
const notes={original:'Read the three original summaries directly. This reference skips the parent.',
native:'Store only S1 and S3 through a binary parent. Join their recovered inner slots to estimate S2.',
rewrite:'Store S1 and S3 through a binary parent. Decode their words and re-encode positions 5–12 to estimate S2.',
init:'Open an untrained parent as a baseline.'};
function showToken(cell,description){
 for(const c of document.querySelectorAll('.cell.focus'))c.classList.remove('focus');
 cell.classList.add('focus');el('inspect').textContent=description
}
function draw(c,v,w,omit){
 const board=el('board');board.replaceChildren();
 const blind=j=>(omit==='left'&&j<4)||(omit==='right'&&j>=12);
 const l=v.ids[0].slice(4).concat(v.ids[1].slice(4));
 const r=v.ids[1].slice(0,4).concat(v.ids[2].slice(0,4));
 const wrong=l.map((a,i)=>a===r[i]&&a!==c.x[i+4]);
 const letter=id=>w[id].replaceAll(' ','·').replaceAll('\n','↵').replaceAll('\t','⇥').replaceAll('\r','↵');
 const quoted=id=>JSON.stringify(w[id])+' (#'+id+')';
 let first=null, misses=[0,0,0], merged=0, unseen=0;
 const place=(node,y,x)=>{node.style.gridColumn=x+1;node.style.gridRow=y+1;board.append(node)};
 place(tag('b','Position','name'),0,0);
 c.x.forEach((_,j)=>place(tag('span',j+1,'num'),0,j+1));
 const lines=['Original','S1','S2','S3','Merged'];
 [c.x,...v.ids,v.merged].forEach((bits,b)=>{
  const name=lines[b], child=b>0&&b<4;
  place(tag('span',name,'name'),b+1,0);
  bits.forEach((value,k)=>{
   const j=k+(child?(b-1)*4:0), error=value!==c.x[j];
   const text=name+' · position '+(j+1)+' · '+quoted(value)+(error?' instead of '+quoted(c.x[j]):'')+(blind(j)?' · hidden span':'');
   const cls='cell '+(b===0?'':error?'bad':'good')+(child&&wrong[j-4]?' same':'')+(blind(j)?' blind':'');
   const tile=tag('div','',cls);tile.append(tag('span',letter(value)));
   tile.title=text;tile.tabIndex=0;tile.setAttribute('aria-label',text);
   tile.onfocus=tile.onclick=()=>showToken(tile,text);
   place(tile,b+1,j+1);
   if(error&&child)misses[b-1]++;
   if(error&&b===4){if(blind(j))unseen++;else merged++}
   if((error&&!first)||(b===4&&!first))first=tile;
  })
 });
 first.onclick();
 const visible=omit==='left'||omit==='right'?12:16;
 el('counts').textContent=misses.map((n,i)=>'S'+(i+1)+' '+(8-n)+'/8').join(' · ')+' · Merged visible '+(visible-merged)+'/'+visible+
  (visible<16?'   ·   Guessed '+(4-unseen)+'/4':'')+'   ·   Shared errors '+wrong.filter(Boolean).length+'/8';
}
function role(c,v){
 const box=el('roles');box.hidden=!c.role;if(!c.role)return;
 box.replaceChildren(tag('b','Reading S2 alone'));
 const line=(label,values)=>{
  const t=tag('div',label+'   ');
  values.forEach((item,i)=>{if(i>0)t.append(' → ');t.append(tag('span',item,item!==c.role[i]?'bad':''))});
  box.append(t)
 };
 line('Actual',c.role);line('Predicted',v.role);
 box.append(tag('small','Giver → object → recipient. The frozen probe sees the S2 vectors directly, without the text.'))
}
function table(d,omit,arm,roles){
 const totals=d.totals[omit], n=totals[arm].n, width=omit==='left'||omit==='right'?12:16;
 el('panel').textContent=num(n)+(roles?' familiar transfers':' story passages');
 el('scope').textContent='Exact recovery per passage. All three counts every piece in each child'+(width===12?', including guesses':'')+'. Merged requires all '+width+' visible pieces. '+(roles?'Roles counts fully correct transfers. ':'')+'Shared errors use '+num(n*8)+' shared positions.';
 const header=tag('tr');el('head').replaceChildren(header);el('summary').replaceChildren();
 for(const s of ['Method','S2 text','All three','Merged',...(roles?['Roles']:[]),'Shared errors'])header.append(tag('th',s));
 for(const [key,stat] of Object.entries(totals)){
  const tr=tag('tr','',arm===key?'chosen':''),cell=tag('td'),btn=tag('button',choices[key]);cell.append(btn);tr.append(cell);
  const entry=(x,denom)=>{const td=tag('td',(100*x/denom).toFixed(2)+'% ');td.append(tag('small',num(x)));tr.append(td)};
  entry(stat.middle,n);entry(stat.triple,n);entry(stat.full,n);if(roles)entry(stat.role,n);entry(stat.wrong,n*8);
  tr.onclick=()=>{el('method').value=key;render()};el('summary').append(tr);
 }
}
function render(){
 const d=data[el('set').value],c=d.rows[+el('example').value],m=el('method'),omit=el('omit').value;
 const pool=c.results[omit],arm=m.value in pool?m.value:'RCP';
 m.replaceChildren(...Object.keys(pool).map(a=>new Option(choices[a],a)));m.value=arm;
 const v=pool[arm];
 el('source').textContent=c.text;el('result').textContent=v.text;
 el('about').textContent=notes[arm]||'R reconstructs the three summaries. C rewards agreement on shared pieces. P trains with a child missing. The input selector changes the test only.';
 const msg={clean:'',middle:'S2 was hidden. The two outer children still cover every word. Correct text alone cannot show whether S2 recovered the original relationship.',
 left:'S1 was hidden. Positions 1–4 were never seen and are guesses.',right:'S3 was hidden. Positions 13–16 were never seen and are guesses.'};
 el('notice').hidden=!msg[omit];el('notice').textContent=msg[omit];
 draw(c,v,d.vocab,omit);role(c,v);table(d,omit,arm,Boolean(c.role))
}
function pick(){
 const c=data[el('set').value].rows[+el('example').value];
 el('omit').value=c.omit;el('method').replaceChildren(new Option(choices[c.arm],c.arm));render()
}
function change(){
 const d=data[el('set').value];el('example').replaceChildren(...d.rows.map((c,i)=>new Option('#'+(c.i+1)+' · '+c.label,i)));pick()
}
el('set').onchange=change;el('example').onchange=pick;el('method').onchange=el('omit').onchange=render;change();
</script></html>'''


def build(root,out,dest):
    pieces = [bytes.fromhex(s) for s in json.loads((root/'exp_00257/001_corpus/pieces.json').read_text())]
    payload = {s:load(out,s,pieces) for s in ('stories','roles')}
    data = json.dumps(payload,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(PAGE.replace('__DATA__',data),encoding='utf8')


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
