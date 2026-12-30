const bits={Full:16,Four:4,Two:2},keys=Object.keys(bits);
const bytes=x=>x.toFixed(1),base=D.arms.Full;
const cost=k=>D.storage[k].total.reduce((x,y)=>x+y)/49152;
const fmt=x=>x.toLocaleString('en-US');
const active=()=>D.trials[$('#group').value];
let name='Four',options=[],index=0;
for(const k of keys){
 const box=elt('button'),s=D.stats[k],bar=elt('span',null,'bar');
 box.id='choose'+k;
 box.append(elt('span',bits[k]+' bits per coordinate · '+bytes(cost(k))+' B'));
 const idx=D.storage[k].index/24576;
 for(const [type,n] of [['index',idx],['original',cost(k)-idx]]){
  const segment=elt('span',null,type);
  segment.style.width=pct(n/cost('Full'));
  segment.title=bytes(n)+' B';bar.append(segment);
 }
 box.append(bar);box.onclick=()=>choose(k);$('#rows').append(box);
 const row=$('#totals tbody').insertRow();row.id='result'+k;
 for(const v of [bits[k]+' bits',fmt(s.covered),fmt(s.correct),s.present.mean.toFixed(5),s.missing.mean.toFixed(5)]){
  row.append(elt('td',v));
 }
}
function choose(k){
 name=k;
 for(const other of keys){
  $('#choose'+other).setAttribute('aria-pressed',other===k);
  $('#result'+other).classList.toggle('focus',other===k);
 }
 const idx=D.storage[k].index,s=D.stats[k];
 $('#selection').textContent=bits[k]+' bits per coordinate · 128 coordinates';
 $('#bytes').textContent=bytes(cost(k))+' B per passage';
 $('#per').textContent=bytes(idx/24576)+' B of index + '+bytes(cost(k)-idx/24576)+' B of exact text.';
 $('#savings').textContent=k==='Full'?'Original half-precision keys. All three settings keep this tree layout.':
    'Saved '+pct(1-idx/D.storage.Full.index)+' of index storage and '+pct(1-cost(k)/cost('Full'))+' overall.';
 $('#switch').textContent='Of 7,680 queries, '+fmt(s.changes)+' changed winner and '+fmt(s.gates)+' changed starting weight compared with 16 bits.';
 if(k==='Full')$('#filter').value='all';
 filter();
}
function filter(){
 const f=$('#filter').value,arm=D.arms[name];
 options=active().flatMap((j,i)=>{
  const w=arm.winner[j],v=base.winner[j];
  const ok={change:w!==v,lost:v===i&&w!==i,found:w===i&&v!==i,same:v===w,all:true};
  return ok[f]?[i]:[];
 });
 index=0;story();
}
function story(){
 $('#prev').disabled=$('#next').disabled=options.length<2;
 $('#count').textContent=options.length?fmt(index+1)+' of '+fmt(options.length):'No matches. Try all stories.';
 $('#trial').hidden=!options.length;$('#answers').open=false;
 if(!options.length){$('#id').value='';return}
 const i=options[index],j=active()[i],arm=D.arms[name],w=arm.winner[j],old=base.winner[j];
 $('#id').value=i+1;
 $('#earlier').textContent=D.text[i];
 $('#query').textContent=D.query[i];
 $('#target').textContent=D.future[i];
 $('#sources').replaceChildren();
 for(const [r,id] of arm.ids[j].entries()){
  const win=id===w;
  const b=elt('section',null,'block'+(win?' win':''));
  b.append(elt('h3','Candidate '+(r+1)+(win?' · chosen':'')+(id===i?' · true source':'')));
  b.append(elt('small',arm.cost[j][r].toFixed(3)+' bits for the visible text'));
  b.append(elt('p',D.text[id]));$('#sources').append(b);
 }
 const gain=arm.gain[j];
 $('#outcome').replaceChildren(elt('strong',Math.abs(gain).toFixed(5)+' bits '+(gain<0?'lost':'saved')+' per new subword',gain<0?'bad':''),
   elt('span','Starting weight '+(arm.accepted[j]?'75%':'6.25%')+'.'));
 if(w!==old){
  const d=elt('details');
  d.append(elt('summary','Show the 16-bit winner'+(old===i?' · true source':'')),elt('p',D.text[old]));
  $('#outcome').append(d);
 }
}
$('#filter').onchange=filter;
$('#group').onchange=filter;
$('#prev').onclick=()=>{index=(index+options.length-1)%options.length;story()};
$('#next').onclick=()=>{index=(index+1)%options.length;story()};
$('#id').onchange=()=>{
 const v=Number($('#id').value)-1;
 if(Number.isInteger(v)&&v>=0&&v<D.query.length){
  if(!options.includes(v)){$('#filter').value='all';filter()}
  index=options.indexOf(v);
 }
 story();
};
choose('Four');
