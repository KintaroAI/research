const fmt=x=>x.toLocaleString('en-US');
const size=$('#size'),lookup=$('#lookup'),mode=$('#mode'),example=$('#example');
const N=4096;
let state='present',span=1;
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length;
const diff=(x,k=5)=>Math.abs(x).toFixed(k)+(x>=0?' bits saved':' extra bits');
const sign=x=>Math.abs(x)<1e-10?'':x>0?'good':'bad';
const pp=x=>{const p=100*2**(-x);return (p>0&&p<.001?p.toExponential(2):p.toFixed(3))+'%'};
const rowLabel=i=>'#'+(i+1);
const pressed=(x,v)=>x.setAttribute('aria-pressed',String(v));
for(const [i,item] of D.stories.entries()){
  example.add(new Option(item.label,i));
}
function comparisons(bank,view){
  const cost=+size.value;
  const selective=['Grouped','Order'].includes(lookup.value);
  const search=selective?fmt(bank.scores)+' vector scores including 48 individual records':
                           'Complete scan of '+fmt(cost)+' records';
  const charge=mode.value==='First'?'Uses the first match directly.':
               mode.value==='Price'?'Scores the 96 observed subwords after each finalist.':
               'Scores all four and opens only for a saving over '+Math.log2(cost).toFixed(2)+
               ' bits on the final 64 observed subwords.';
  $('#work').textContent=search+' · '+charge;
  const x=view.counts.present;
  const act=x.methods[mode.value];
  $('#path').replaceChildren(elt('strong',fmt(x.found)+' of '+fmt(N)),
      ' available sources reached the four finalists. The reader used the right record in ',
      elt('strong',fmt(act.correct)),' cases.');
  for(const key of ['present','absent']){
    const a=view.counts[key].methods[mode.value];
    const delta=D.suffix-a.bits, box=$('#'+key);
    const title=key==='present'?'Earlier passage available':'Earlier passage missing';
    const head=elt('span',title,'eyebrow');
    const value=elt('span',diff(delta),'big '+sign(delta));
    const cap=key==='present'?fmt(a.correct)+' correct.':'Only other stories available.';
    const t=elt('p',fmt(a.opened)+' opened · '+cap);
    const p=elt('small',a.bits.toFixed(5)+' bits per subword vs '+D.suffix.toFixed(5)+' with no retrieval.');
    const bar=elt('div',null,'bar');
    for (const num of [a.help,a.hurt]){
      const b=elt('span');b.style.width=(100*num/N)+'%';bar.append(b);
    }
    const stats=elt('p',null,'sub');
    stats.append(elt('span',fmt(a.help)+' helped','good'),' · ',elt('span',fmt(a.hurt)+' hurt','bad'),
                 ' · '+fmt(N-a.help-a.hurt)+' unchanged');
    const fact=key==='present'?'Even among correct readings, '+fmt(a.rightHurt)+' raised the prediction cost.':
                            'An opening here is a false alarm, even if it helped.';
    box.replaceChildren(head,value,p,t,bar,stats,elt('small',fact));
  }
}
function previewCandidates(ex,trial,chosen){
  const list=$('#list');
  list.replaceChildren();
  const inspect=i=>{
    Array.from(list.children).forEach((btn,j)=>pressed(btn,j===i));
    const id=trial.candidates[i];
    const match=id===ex.id?'Original passage':'Other story';
    $('#view').textContent='Viewing '+rowLabel(i)+' · '+match+(i===chosen?' · decision candidate':' · preview only');
    $('#quote').textContent=D.records[id];
  };
  trial.candidates.forEach((id,i)=>{
    const b=elt('button',rowLabel(i)+' · '+trial.cost[i].toFixed(1)+' bits');
    b.append(elt('span',id===ex.id?'Original passage':'Other story'));
    b.onclick=()=>inspect(i);
    list.append(b);
  });
  inspect(chosen);
}
function continuation(ex,trial,chosen,opens){
  const allow=!opens && $('#forced').checked;
  const score=opens||allow?(mode.value==='First'?trial.first:trial.priced):ex.suffix;
  const changes=score.map((x,i)=>ex.suffix[i]-x);
  const net=mean(changes),tape=$('#tape');
  const description=opens?'Opened '+rowLabel(chosen):allow?'If forced open · '+rowLabel(chosen):'Refused '+rowLabel(chosen);
  const txt=opens||allow?diff(net)+' per subword.':'No change. Used the suffix alone.';
  $('#outcome').replaceChildren(description+' · ',elt('b',txt,sign(net)));
  $('#preview').hidden=opens;
  const focus=i=>{
    const token=JSON.stringify(ex.tokens[i]);
    Array.from(tape.children).forEach((child,j)=>pressed(child,j===i));
    const change=Math.abs(changes[i])<1e-10?'unchanged':diff(changes[i],3);
    $('#surprise').replaceChildren(elt('b','Subword '+(i+1)+' · '+token),
      ' · '+pp(ex.suffix[i])+' without memory → '+pp(score[i])+(allow?' if forced':' with this decision'),
      ' · ',elt('b',change,sign(changes[i])));
  };
  tape.replaceChildren();
  for (const [i,s] of ex.tokens.entries()){
    const text=s.replaceAll('\n','↵');
    const b=elt('button',text.trim()||'␣',sign(changes[i]));
    b.setAttribute('aria-label','Subword '+(i+1)+' '+JSON.stringify(s));
    b.title=diff(changes[i],3);
    b.onclick=()=>focus(i);
    tape.append(b);
  }
  const largest=changes.reduce((j,v,i)=>Math.abs(v)>Math.abs(changes[j])?i:j,0);
  focus(largest);
}
function local(){
  const body=$('#adjacency');
  body.replaceChildren();
  D.joins.forEach(group=>{
    const value=group.totals[span].found/8192;
    const row=elt('div',null,'row'),track=elt('div',null,'track'),fill=elt('div',null,'fill');
    fill.style.width=(100*value)+'%';
    track.append(fill);
    row.append(elt('span',group.name),track,elt('b',(100*value).toFixed(2)+'%'));
    row.title=fmt(group.totals[span].found)+' of 8,192 origins';
    body.append(row);
  });
  const details=D.joins.slice(1).map(g=>{
    const [right,wrong]=g.totals[span].examples[+example.value];
    return right<wrong?'won by '+(wrong-right).toFixed(2)+' bits':'lost by '+(right-wrong).toFixed(2)+' bits';
  });
  $('#joincase').textContent='For the example above, the actual record '+details[0]+
                             ' when adjacent and '+details[1]+' after the gap. These are separate four-record searches.';
  document.querySelectorAll('[data-n]').forEach(b=>pressed(b,+b.dataset.n===span));
}
function draw(){
  const bank=D.banks[size.value],method=bank.lookup[lookup.value],ex=D.stories[+example.value];
  const trial=method.trials[+example.value][state];
  const candidate=mode.value==='First'?0:trial.rank;
  const opens=mode.value!=='Guard'||trial.accepted;
  comparisons(bank,method);
  $('#caption').textContent='Story '+fmt(ex.id+1)+' · The starting example is one of '+fmt(ex.count)+
                             ' cases of this kind among 4,096 '+(ex.state==='present'?'available':'missing')+' sources.';
  pressed($('#yes'),state==='present');
  pressed($('#no'),state==='absent');
  $('#query').textContent=ex.query;
  $('#original').textContent=ex.earlier;
  $('#gap').textContent=ex.gap;
  previewCandidates(ex,trial,candidate);
  const right=trial.candidates[candidate]===ex.id;
  const status=right?'the original passage':state==='absent'?'another story because the source is missing':'another story';
  const opening=opens?'Opens ':'Turns down ';
  const guard=mode.value==='Guard'?' The record needed to save over '+Math.log2(+size.value).toFixed(2)+
                 ' bits. It '+(trial.gain>=0?'saved ':'cost ')+Math.abs(trial.gain).toFixed(2)+
                 ' bits on the final 64 visible subwords.':'';
  $('#summary').textContent=opening+rowLabel(candidate)+', '+status+'.'+guard;
  $('#forced').checked=false;
  $('#forced').onchange=()=>continuation(ex,trial,candidate,opens);
  continuation(ex,trial,candidate,opens);
  local();
}
example.onchange=()=>{
  size.value='6144'; lookup.value='Grouped'; mode.value='Guard';
  state=D.stories[+example.value].state;draw();
};
$('#yes').onclick=()=>{state='present';draw()};
$('#no').onclick=()=>{state='absent';draw()};
for(const btn of document.querySelectorAll('[data-n]')){
  btn.onclick=()=>{span=+btn.dataset.n;local()};
}
for(const control of [size,lookup,mode])control.onchange=draw;
draw();
