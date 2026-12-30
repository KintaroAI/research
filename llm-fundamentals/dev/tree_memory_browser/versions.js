const decode=new TextDecoder(),vocab=D.vocab.map(x=>Uint8Array.from(x.match(/../g),v=>parseInt(v,16)));
const labels={old:'Original archive',middle:'First update archive',new:'Written afresh'};
const details={
 Practice:'Practice uses the original writer on current examples. The changing decoder practices reading its roots alongside the usual copying and forecasting tasks.',
 Both:'Both trains the live reader and writer on copying and two scales of forecasts. Every earlier record becomes unreadable in full, even though the fresh messages look healthy.',
 Fixed:'Fixed keeps the original tree unchanged and trains the forecast heads. All original reads survive, including the original errors.',
 Latest:'Latest starts from Practice and uses a snapshot of Practice to generate new exercises. Can the reader still recover messages from the original writer?',
 Pair:'Pair starts from Practice. The original and latest writers each encode half the current batch. This keeps one extra reading exercise per example.',
 First:'First starts from Practice but keeps using the original writer to generate exercises. Does that protect records written between the two updates?'
};
let second=false,choice='Practice',rows=[],pos=0;
const items=()=>second?['Latest','First','Pair']:['Practice','Both','Fixed'];
const base=()=>D.methods[second?'Practice':'Fixed'].read.old;
const model=()=>D.methods[choice];
const fmt=n=>(100*n).toFixed(2)+'%';
function table(div,header,content){
 const t=elt('table');
 for(const [i,data] of [header,...content].entries()){
  const row=t.insertRow();
  data.forEach((x,j)=>row.append(elt(i&&j?'td':'th',x)));
 }
 $(div).replaceChildren(t);
}
function title(archive){
 if(archive==='baseline')return second?'Before second update':'Before first update';
 return labels[archive]||'Original text';
}
function showRecord(){
 const root=$('#readers');root.replaceChildren();
 $('#prev').disabled=$('#next').disabled=rows.length<2;
 $('#matches').textContent=rows.length?(pos+1)+' of '+rows.length:'No matching records';
 if(!rows.length){$('#record').value='';return}
 const i=rows[pos],source=D.ids[i];
 $('#record').value=i+1;
 const read=model().read;
 const records={baseline:base(),...read};
 const focus=new Set();
 const values={source};
 for(const [key,set] of Object.entries(records)){
  const edits=set.patches[i];
  const out=source.slice();
  for(let j=0;j<edits.length;j+=2){out[edits[j]]=edits[j+1];focus.add(edits[j])}
  values[key]=out;
 }
 for(const [key,tokens] of Object.entries(values)){
  const box=elt('section',null,'block'),text=elt('div',null,'txt '+key);
  const count=tokens.reduce((s,id,k)=>s+Number(id!==source[k]),0);
  box.append(elt('h3',title(key)),elt('small',key==='source'?'64 subwords':count?(count+' changed out of 64'):'Exact match'),text);
  let run=[];
  const flush=()=>{if(run.length)text.append(decode.decode(Uint8Array.from(run)));run=[]};
  tokens.forEach((id,j)=>{
   if(key==='source'?focus.has(j):id!==source[j]){
    flush();
    const marker=elt('mark',decode.decode(vocab[id]).replaceAll(' ','·').replaceAll('\n','↵'));
    marker.title='Position '+(j+1)+' · ID '+id;text.append(marker);
   }else run.push(...vocab[id]);
  });
  flush();root.append(box);
 }
}
function filter(){
 const mode=$('#filter').value;
 rows=[];
 for(let i=0;i<D.ids.length;i++){
  const prev=!base().patches[i].length,now=!model().read.old.patches[i].length;
  const status=prev?(now?'kept':'lost'):(now?'repaired':'wrong');
  if(mode==='all'||mode===status)rows.push(i);
 }
 pos=0;showRecord();
}
function choose(name){
 choice=name;
 for(const b of $('#methods').children)b.setAttribute('aria-pressed',b.textContent===choice);
 $('#detail').textContent=details[choice];
 table('#counts',['Read from','Exact / 2,048','Kept','Repaired','Lost','Correct subwords'],
  Object.entries(model().read).map(([k,v])=>[labels[k],v.exact,v.exact-v.repaired,v.repaired,v.lost,fmt(v.token)]));
 filter();
 if(!rows.length){$('#filter').value='all';filter()}
}
function selectStage(next){
 second=next;
 $('#one').setAttribute('aria-pressed',!next);$('#two').setAttribute('aria-pressed',next);
 $('#intro').textContent=next?'After Practice, the decoder reads 1,920 original records exactly. Which writer should supply exercises during the next 12,288 updates? Compare both archives and fresh writes.':
 'The starting decoder reads 1,870 original records exactly. Here is what happened after 12,288 updates learning to predict neighboring fragments at two scales.';
 $('#totals').replaceChildren();$('#methods').replaceChildren();
 for(const name of items()){
  const info=D.methods[name].read.old;
  const line=elt('div',null,'barline'),meter=elt('div',null,'meter');
  const amounts={keep:info.exact-info.repaired,fix:info.repaired,lose:info.lost};
  for(const [k,v] of Object.entries(amounts)){
   const seg=elt('span',null,k);seg.title=String(v);seg.style.width=100*v/D.ids.length+'%';meter.append(seg);
  }
  line.append(elt('b',name),meter,elt('b',info.exact+' / 2048'));
  $('#totals').append(line);
  const b=elt('button',name);b.onclick=()=>choose(name);$('#methods').append(b);
 }
 table('#order',['Reader','16 touching','32 touching','16 with gaps','32 with gaps'],
   items().map(n=>[n,...['ShortContiguous','LongContiguous','ShortGap','LongGap'].map(k=>fmt(D.methods[n].order[k]/8192))]));
 choose(items()[0]);
}
$('#one').onclick=()=>selectStage(false);
$('#two').onclick=()=>selectStage(true);
$('#two').hidden=$('#more').hidden=!D.second;
$('#filter').onchange=filter;
$('#record').onchange=()=>{
 const i=Number($('#record').value)-1;
 if(Number.isInteger(i)&&i>=0&&i<D.ids.length){
  if(!rows.includes(i)){$('#filter').value='all';filter()}
  pos=rows.indexOf(i);
 }
 showRecord();
};
$('#prev').onclick=()=>{pos=(pos+rows.length-1)%rows.length;showRecord()};
$('#next').onclick=()=>{pos=(pos+1)%rows.length;showRecord()};
selectStage(D.second&&location.hash==='#second');
