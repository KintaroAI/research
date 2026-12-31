'use strict';
const el = id => document.getElementById(id);
const D = JSON.parse(el('data').textContent);
const fmt = n => n.toLocaleString('en-US');
function make(tag, text, cls) {
    const node = document.createElement(tag);
    if (text != null) node.textContent = text;
    if (cls) node.className = cls;
    return node;
}
function line(label, value, cls) {
    const node = make('div', null, 'line');
    node.append(make('span', label), make('strong', value, cls));
    return node;
}
function mini(label,a,b,child='strong') {
    const row = make('div', null, 'mini');
    row.append(make('span',label), make(child,a), make(child,b));
    el('firstchart').append(row);
}
mini('Extra text', 'Dense', 'Tree', 'span');
for (const [place, title] of [['Lead','Before the story'],['Gap','Inside the story']]) {
    const group = D.results[place+'4096'];
    mini(title,group.Dense.wins,group.Tree.wins);
}

let i = 0, edit = 0, place = 'Gap', current = 'Passage';
D.prompts.forEach((p,n) => el('story').add(new Option((n+1)+' / '+D.prompts.length,n)));
function condition() {
    const size = el('size').value;
    return size==='1024' ? 'Base' : place+size;
}
const privileged = new Set(['Nearby address','Right address','Right passage']);
function showMethods() {
    const group = D.results[condition()];
    if (!(current in group)) current = 'Tree';
    const rows = el('methods');
    rows.replaceChildren();
    el('loc').disabled = condition()==='Base';
    for (const k of ['Lead','Gap']) el(k).setAttribute('aria-pressed',place===k && !el('loc').disabled);
    el('filler').textContent = fmt(+el('size').value-1024)+' additional subwords';
    for (const [label, item] of Object.entries(group)) {
        const given = privileged.has(label);
        const row = make('button', null, 'row'+(given?' priv':''));
        row.type = 'button';
        const background = make('span');
        const bar = make('i');
        bar.style.width = (100*item.wins/128)+'%';
        background.append(bar);
        row.append((given?'† ':'')+label, background, make('b',item.wins));
        row.setAttribute('aria-pressed',label===current);
        row.onclick = () => {
            current = label;
            for (const child of rows.children) child.setAttribute('aria-pressed',child===row);
            showStory();
        };
        rows.append(row);
    }
    showStory();
}
function showStory() {
    const p = D.prompts[i], read = D.results[condition()][current];
    el('story').value = i;
    el('name').replaceChildren(...p.names.map((n,j)=>new Option(n,j)));
    el('name').value = edit;
    el('number').textContent = 'Panel row '+p.id;
    const words = el('words');
    const gap = +el('size').value-1024;
    const strip = make('span',fmt(gap)+' subwords omitted','filler');
    words.replaceChildren();
    if (gap && place==='Lead') words.append(strip);
    words.append('… '+p.first.trimStart()+' ',make('mark',p.names[edit]),p.mid);
    if (gap && place==='Gap') words.append(strip);
    words.append(p.end, make('mark',' [ … ]'));
    words.scrollTop=0;
    el('method').textContent = current;
    el('origin').textContent = 'F'+read.n;
    el('origin').href = '#F'+read.n;
    const correct = read.bit[i].filter(n=>n>0).length;
    el('verdict').textContent = ['Neither edit correct','Only one edit correct','Both edits correct'][correct];
    el('verdict').className = correct===2?'good':'bad';
    const odds = el('odds');
    odds.replaceChildren();
    for (const j of [edit,1-edit]) {
        const margin = read.bit[i][j];
        const label = (j===edit?'Shown · ':'Swap · ')+p.names[j];
        const value = margin===0 ? 'Tie' : (margin>0?'+':'')+
           (Math.abs(margin)<.01 ? margin.toPrecision(2) : margin.toFixed(2))+' bits';
        odds.append(line(label,value,margin>0?'good':'bad'));
    }
    const notes = [];
    if (read.opened) notes.push(read.opened[i][edit]+' of 16 head and layer combinations opened the original eight-token group on the final query.');
    if (read.offset) {
        const n = Array.isArray(read.offset[i]) ? read.offset[i][edit] : read.offset[i];
        notes.push(n===0 ? 'The locator chose the exact name.' : 'The locator chose a word '+fmt(Math.abs(n))+' positions '+(n>0?'after':'before')+' the name.');
    }
    if (privileged.has(current)) notes.push('The reader received a position hint based on the answer location.');
    el('probe').textContent = notes.join(' ');
}
for (const id of ['Lead','Gap']) el(id).onclick=()=>{place=id; showMethods()};
el('size').onchange=showMethods;
el('story').onchange=()=>{i=+el('story').value; showStory()};
el('name').onchange=()=>{edit=+el('name').value; showStory()};
el('next').onclick=()=>{i=(i+1)%128; showStory()};
el('prev').onclick=()=>{i=(i+127)%128; showStory()};
showMethods();

for (const [scope,label] of [['Sample','Sample 256 words'],['Graph','Known tokens · CUDA graph'],['Eager','Known tokens · eager']]) {
    if (D.steps[scope]) el('scope').add(new Option(label,scope));
}
function workload(){
    const n = +el('length').value || 65536;
    const lengths = D.steps[el('scope').value] || D.timing;
    el('length').replaceChildren(...lengths.map(r=>new Option(fmt(r.n), r.n)));
    el('length').value = lengths.some(r=>r.n===n) ? n : 65536;
    graph();
}
function graph() {
    const scope = el('scope').value, step = scope!=='Prompt';
    const lengths = D.steps[scope] || D.timing;
    el('units').textContent = step?'Milliseconds per appended token':'Prompt processing time in milliseconds';
    el('includes').textContent = scope==='Sample'?'256 steps using actual samples. The current ID stays on the GPU.':step?'64 known tokens in sequence, including cache updates and all 10,000 logits.':'All final hidden states, excluding the vocabulary projection.';
    const r = lengths.find(f=>f.n===+el('length').value);
    const x = n => 64+66*Math.log2(n/1024);
    const floor = scope==='Graph' ? .01 : scope==='Eager'||scope==='Sample' ? .1 : 1;
    const y = t => 282-77*Math.log10(t/floor);
    const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
    svg.setAttribute('viewBox','0 0 628 339');
    svg.setAttribute('aria-label','Mean elapsed time versus input length. Select a point or use the input length menu for values.');
    function draw(name,attrs={},text) {
        const e = document.createElementNS(svg.namespaceURI,name);
        for (const [k,v] of Object.entries(attrs)) e.setAttribute(k,v);
        if (text) e.textContent=text;
        svg.append(e);
        return e;
    }
    for (const t of [1,10,100,1000].map(x=>x*floor)) {
        draw('line',{x1:58,x2:604,y1:y(t),y2:y(t),stroke:'#d8ddd4'});
        draw('text',{x:50,y:y(t)+5,'text-anchor':'end'},fmt(t));
    }
    draw('line',{x1:x(r.n),x2:x(r.n),y1:8,y2:282,stroke:'#536260','stroke-dasharray':'4 4'});
    lengths.forEach(f=>draw('text',{x:x(f.n),y:314,'text-anchor':'middle'},f.n/1024+'K'));
    for (const k of ['tree','dense']) {
        const c = k==='tree'?'#006f6a':'#af462c';
        draw('polyline',{points:lengths.map(f=>x(f.n)+','+y(f[k])).join(' '),fill:'none',stroke:c,'stroke-width':3});
        for (const f of lengths) draw('circle',{cx:x(f.n),cy:y(f[k]),r:f===r?6:4,fill:c,stroke:'white','stroke-width':1.5});
    }
    for (const f of lengths) {
        const hot = draw('rect',{x:x(f.n)-27,y:0,width:54,height:330,fill:'transparent',cursor:'pointer'});
        hot.onclick=()=>{el('length').value=f.n;graph()};
    }
    el('speedplot').replaceChildren(svg);
    el('speed').textContent = r.ratio.toFixed(2)+'× throughput';
    const src = make('a','F'+r.study);
    src.href='#F'+r.study;
    if (step) {
        const count = make('a','F456');
        count.href='#F456';
        el('measure').replaceChildren(
            line('Dense',r.dense.toFixed(3)+' ms'),
            line('Tree',r.tree.toFixed(3)+' ms'),
            line('Dense KV cache',fmt(r.memory[0])+' MiB'),
            line('Tree KV cache',fmt(r.memory[1])+' MiB'),
            line('Raw speed ratios',r.ratios.map(x=>x.toFixed(2)+'×').join(' / ')));
        if (scope==='Sample') {
            for (const [i,arm] of ['Dense','Tree'].entries()) {
                el('measure').append(line(arm+' with setup',r.gross.map(s=>s[i].toFixed(2)+' s').join(' / ')));
            }
            el('bench').replaceChildren(src,' · Means of two medians for prepared generation. Below them, total seconds for setup plus 256 samples on each sweep. Setup includes warm steps and can dominate a first run. The two readers have different weights and histories. KV excludes random draws, graph storage and temporary work.');
            return;
        }
        const desc = scope==='Graph'?'Graph capture and prefill excluded. Positions are specialized in advance.':'Includes Python dispatch. Prefill excluded.';
        el('bench').replaceChildren(src,' · Mean of two median times, eight repeats each. '+desc+' No sampling. Ratio is dense time divided by tree time. Check ',count,' for streaming fidelity.');
        return;
    }
    el('measure').replaceChildren(
        line('Dense',r.dense.toFixed(2)+' ms'),
        line('Tree',r.tree.toFixed(2)+' ms'),
        line('Dense temporary peak',fmt(Math.round(r.memory[0]))+' MiB'),
        line('Tree temporary peak',fmt(Math.round(r.memory[1]))+' MiB'),
        line('Tree depth',r.work.depth),
        line('Tree scores per query¹',r.work.valid.toFixed(1)),
        line('Dense scores per query¹',fmt(r.work.dense)));
    el('bench').replaceChildren(src,' · Mean of two measured passes. Ratio is dense time divided by tree time. Peaks show the larger pass. ¹ Average valid comparisons per head, excluding padding and tree construction.');
}
el('length').onchange=graph;
el('scope').onchange=workload;
workload();

const byId = Object.fromEntries(D.reports.map(r=>[r.id,r]));
for (const [num,file,label] of [[442,'retention','Read stored messages across six dates'],[457,'access','Compare four ways to find old records']]) {
    if (!byId['F'+num]) continue;
    const anchor = make('a',label+' ↗');
    anchor.href = file+'.html';
    anchor.target = '_blank';
    anchor.rel = 'noopener';
    const p = make('p');
    p.append(anchor);
    el('notes').children[1].append(p);
}
const reportText = r => (r.id+' '+r.summary+' '+r.finding+' '+r.title+' '+r.report.replace(/<[^>]*>/g,' ')).toLowerCase();
const search = Object.fromEntries(D.reports.map(r=>[r.id,reportText(r)]));
let page = 'report',active='F431';
for (const k of ['theme','status']) {
    for (const value of [...new Set(D.reports.map(r=>r[k]))].sort()) el(k).add(new Option(value,value));
}
function list(filterChange=false) {
    const term = el('keyword').value.trim().toLowerCase().split(/\s+/);
    const valid = D.reports.filter(r=>['theme','status'].every(k=>!el(k).value || r[k]===el(k).value)
        && term.every(t=>search[r.id].includes(t)));
    const entries = el('list');
    el('found').textContent=valid.length+' of '+D.reports.length;
    const empty = valid.length===0;
    el('paper').hidden=empty;
    entries.replaceChildren();
    if (empty) {
        entries.append(make('p','No matching reports. Try a shorter search or clear a filter.'));
        return;
    }
    if (filterChange && !valid.some(r=>r.id===active)) {
        active=valid[0].id;
        page='report';
        history.replaceState(null,'','#'+active);
    }
    for (const r of valid) {
        const a = make('a',null,'entry');
        a.href = '#'+r.id;
        const top = make('span');
        top.append(make('strong',r.id),r.status);
        a.append(top,r.title);
        a.setAttribute('aria-current',r.id===active);
        entries.append(a);
    }
    showReport();
}
function showReport() {
    const r=byId[active];
    el('path').hidden=true;
    el('source').href=r.url;
    el('detail').innerHTML=r[page];
    el('tag').textContent=r.tag+' · '+r.revision.slice(0,12)+' · Verified score file SHA-256 '+r.sha256;
    for (const k of ['report','plan']) el(k).setAttribute('aria-pressed',page===k);
}
function route(scroll=true) {
    const id = location.hash.slice(1);
    if (!Object.hasOwn(byId,id)) return;
    if (![...el('list').children].some(a=>a.hash==='#'+id)) {
        for(const k of ['theme','status','keyword']) el(k).value='';
    }
    page='report';
    active=id;
    list();
    const selected = el('list').querySelector('[aria-current=true]');
    const frame = el('list');
    if (selected) frame.scrollTop+=selected.getBoundingClientRect().top-frame.getBoundingClientRect().top;
    if(scroll) el('paper').scrollIntoView({block:'start'});
}
for (const k of ['report','plan']) el(k).onclick = () => {page=k; showReport()};
for (const k of ['keyword','theme','status']) el(k).oninput = () => list(true);
document.addEventListener('click',e=>{
    const link=e.target.closest('a');
    if (!link) return;
    if (link.classList.contains('location')) {
        e.preventDefault();
        el('path').hidden=false;
        el('path').textContent=link.title;
        el('path').scrollIntoView({block:'nearest'});
    } else if (link.hash===location.hash && link.getAttribute('href').startsWith('#F')) {
        e.preventDefault();
        route();
    }
});
window.addEventListener('hashchange',()=>route());
list();
route();

if (D.samples && Object.keys(D.samples).length) {
    const histories = el('capacity'), rows = el('trajectory');
    const chooseSample = () => {
        const panel = D.samples[histories.value];
        const s = panel[Number(rows.value)];
        el('given').textContent = '…'+s.context;
        el('together').textContent = s.common || 'The first sampled IDs differed.';
        el('together').scrollTop=0;
        el('outputs').hidden = s.same === s.steps;
        ['wide','compact'].forEach((key,i)=>{
            const part = el(key);
            part.replaceChildren(make('mark',s.first[i]),document.createTextNode(s[key].slice(s.first[i].length)));
            part.scrollTop=0;
        });
        el('firstchange').textContent = s.same === s.steps ? 'All '+fmt(s.steps)+' IDs agreed' :
            'First difference at subword '+fmt(s.same+1)+' of '+fmt(s.steps);
        el('agreement').textContent = 'Identical openings across '+panel.length+(panel.length>1?' prompts':' prompt')+'  ·  '+
            [16,64,256].map(n=>panel.filter(v=>v.same>=n).length+' at '+n+' subwords').join('  /  ');
    };
    const chooseCapacity = () => {
        rows.replaceChildren(...D.samples[histories.value].map((s,i)=>new Option('Prompt '+(i+1),i)));
        chooseSample();
    };
    Object.keys(D.samples).forEach(n=>histories.add(new Option(fmt(Number(n)),n)));
    histories.value='65536';
    histories.onchange=chooseCapacity;
    rows.onchange=chooseSample;
    chooseCapacity();
    el('continuations').hidden=false;
}

if (D.indexes.length) {
    el('lookup').hidden=false;
    const labels={
        Full:['Exhaustive','Visit every matching list. The shortlist contains the eight highest scores.'],
        Rescore32:['Single words','Read shorter lists first. Compare every reached record with the complete query.'],
        Rescore128:['Single words · 4× cap','Hold the single-word ranking fixed and spend four times the visit budget.'],
        Pair:['Word pairs','Index two words together. Read the rarest pairs first, then rescore the records.'],
        Hybrid:['Pairs + singles','Spend up to three quarters of the budget on pairs and use single words for the fallback.']
    };
    let active='Pair';
    for(const row of D.indexes) el('volume').add(new Option(fmt(row.records),row.records));
    el('volume').value=D.indexes.at(-1).records;
    function lookup() {
        const selected=D.indexes.find(r=>r.records===+el('volume').value);
        el('cap').textContent='Base limit of '+fmt(selected.cap)+' list entries per question.';
        const box=el('ranks');
        const buttons=[];
        for(const [name,[label]] of Object.entries(labels)){
            const v=selected.methods[name];
            const b=make('button',null,'hrow'), path=make('span',null,'track');
            b.setAttribute('aria-pressed',String(name===active));
            for (const k of ['kept','added']) {
                const part=make('span',null,k);
                part.style.width=v[k]/1536*100+'%';
                path.append(part);
            }
            b.append(make('span',label),make('strong',fmt(v.hits)),path);
            b.onclick=()=>{active=name;lookup();box.children[buttons.indexOf(b)].focus({preventScroll:true})};
            buttons.push(b);
        }
        box.replaceChildren(...buttons);
        const r=selected.methods[active];
        el('indexname').textContent=labels[active][0];
        el('rule').textContent=labels[active][1];
        el('indexscore').replaceChildren(
            line('First choice correct',fmt(r.first)),
            line('Exhaustive hits kept',fmt(r.kept)+' / '+fmt(selected.methods.Full.hits)),
            line('Lost / added',fmt(r.missed)+' / '+fmt(r.added)),
            line('Identical shortlists',fmt(r.exact)+' / 1,536'),
            line('List visits per question',r.visits.toFixed(1)),
            line('Extra tag reads',r.tags.toFixed(1)),
            ...(r.probes ? [line('Probes including dictionary',fmt(Math.round(r.probes)))] : []),
            line('Index per bank',(r.space/(2**20)).toFixed(2)+' MiB'));
    }
    el('volume').onchange=lookup;
    lookup();
}
if (Object.keys(D.licenses).length) {
    el('trust').hidden=false;
    const modes={
        Soft:['Original','Trust the passage at 75% or 6.25% and update after each wordpiece.'],
        Silent:['Skip weak passages','Set the lower weight to zero.'],
        Recalibrated:['Raise the cutoff','Require more evidence for 75%. Keep the lower weight.'],
        Selective:['Raise cutoff and skip','Require more evidence and skip the passage on refusal.'],
        Hard:['Pick one forecast','Use only the passing view. Fall back to recent words otherwise.'],
        Reversed:['Displaced decisions','Move each decision by half a bank. Keep the same number of approvals.']
    };
    for (const [k,[v]] of Object.entries(modes)) el('permission').add(new Option(v,k));
    el('permission').value='Selective';
    function adjust() {
        const name=el('permission').value,r=D.licenses[name];
        el('condition').textContent=modes[name][1];
        el('gains').textContent=(100*r.gain/D.licenses.Soft.gain).toFixed(2)+'% kept';
        el('losses').textContent=fmt(r.harmed)+' harmed';
        el('retained').replaceChildren(
            line('Bits saved per wordpiece',r.gain.toFixed(5)),
            line('Original saving',D.licenses.Soft.gain.toFixed(5)));
        el('penalty').replaceChildren(
            line('High confidence in a wrong record',fmt(r.mistakes)),
            line('Bits saved per wordpiece',r.missing.toFixed(5)),
            line('Worst loss per question',r.worst.toFixed(2)+' bits'),
            line('Scored positions',fmt(r.positions)));
    }
    el('permission').onchange=adjust;
    adjust();
}
function scoreRows(id,rows,active,update,signed=false) {
    const box=el(id),max=Math.max(...rows.map(r=>Math.abs(r.value)),.00001);
    const buttons=rows.map(({key,label,value},i)=>{
        const b=make('button',null,'hrow');
        b.setAttribute('aria-pressed',String(active===key));
        b.append(make('span',label),make('strong',(signed&&value>0?'+':'')+value.toFixed(5)));
        if (!signed) {
            const bar=make('span',null,'track'),part=make('span',null,active===key?'added':'kept');
            part.style.width=(value/max*100)+'%';
            bar.append(part);
            b.append(bar);
        }
        b.onclick=()=>{update(key);box.children[i].focus({preventScroll:true})};
        return b;
    });
    box.replaceChildren(...buttons);
}
if (D.scorecard.history) {
    el('history').hidden=false;
    let active='TreeFirstLong';
    const definitions={
        DenseLong:['Dense','Every position can attend to all previous subwords.'],
        LearnedLong:['Tree','Each layer searches chronological groups of eight.'],
        LocalFirstLong:['Local then tree','Only the final two layers use global search.'],
        TreeFirstLong:['Tree then local','The first two layers have access to the entire tree. The last two read locally.'],
        LocalLong:['Local only','A layer can use the preceding block and the current block up to the query. Each block contains 128 subwords.']
    };
    for (const n of Object.keys(D.scorecard.history)) el('historylength').add(new Option(fmt(+n),n));
    el('historylength').value='65536';
    function price() {
        const {base,count,row}=D.scorecard.history[el('historylength').value];
        const items=Object.keys(definitions).map(key=>({key,label:definitions[key][0],value:row[key].delta[0]}));
        el('historysample').textContent=fmt(count*512)+' targets · '+count+' windows';
        scoreRows('histories',items,active,key=>{active=key;price()},true);
        const result=row[active];
        el('historychoice').textContent=definitions[active][0];
        el('historymethod').textContent=definitions[active][1];
        el('historyscore').replaceChildren(
            line('Reader bits',result.bits.toFixed(5)),
            line('Dense at 4K',base.toFixed(5)),
            line('Difference',result.delta[0].toFixed(5)),
            line('95% interval',result.delta.slice(1).map(x=>x.toFixed(4)).join(' to ')));
    }
    el('historylength').onchange=price;
    price();
}
if (D.scorecard.complete) {
    el('imitation').hidden=false;
    let active='Time8';
    function imitation(){
        const {table,order,correct}=D.scorecard[el('part').value];
        el('pairs').textContent='Replay ranked '+correct+' of 10 prediction comparisons correctly.';
        const costs=order.map(key=>({key,label:key,value:table[key].loss-table.Full.loss})).sort((a,b)=>a.value-b.value);
        const choose=key=>{active=key;imitation()};
        scoreRows('bykl',order.map(key=>({key,label:key,value:table[key].kl})),active,choose);
        scoreRows('byloss',costs,active,choose);
        const r=table[active];
        el('howclose').textContent=active+' ranked '+(order.indexOf(active)+1)+' of 5 for imitation and '+
            (costs.findIndex(c=>c.key===active)+1)+' of 5 for prediction. Its first choice corrected '+
            fmt(r.improved)+' errors and lost '+fmt(r.lost)+' correct answers. Dense cost '+table.Full.loss.toFixed(5)+' bits per subword.';
    }
    el('part').onchange=imitation;
    imitation();
}
