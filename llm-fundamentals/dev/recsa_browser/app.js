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
        const n = read.offset[i];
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

const lengths = D.timing;
for (const r of lengths) el('length').add(new Option(fmt(r.n), r.n));
el('length').value=65536;
function graph() {
    const r = lengths.find(f=>f.n===+el('length').value);
    const x = n => 64+66*Math.log2(n/1024);
    const y = t => 282-77*Math.log10(t);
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
    for (const t of [1,10,100,1000]) {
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
    el('measure').replaceChildren(
        line('Dense',r.dense.toFixed(2)+' ms'),
        line('Tree',r.tree.toFixed(2)+' ms'),
        line('Dense temporary peak',fmt(Math.round(r.memory[0]))+' MiB'),
        line('Tree temporary peak',fmt(Math.round(r.memory[1]))+' MiB'),
        line('Tree depth',r.work.depth),
        line('Tree scores per query¹',r.work.valid.toFixed(1)),
        line('Dense scores per query¹',fmt(r.work.dense)));
    const src = make('a','F'+r.study);
    src.href='#F'+r.study;
    el('bench').replaceChildren(src,' · Mean of two measured passes. Ratio is dense time divided by tree time. Peaks show the larger pass. ¹ Average valid comparisons per head, excluding padding and tree construction.');
}
el('length').onchange=graph;
graph();

const byId = Object.fromEntries(D.reports.map(r=>[r.id,r]));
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
