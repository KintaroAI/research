const bytes=b=>Uint8Array.from(atob(b),c=>c.charCodeAt(0));
const words=b=>{
 const t=new DataView(bytes(b).buffer);
 return Uint16Array.from({length:t.byteLength/2},(_,i)=>t.getUint16(i*2,true));
};
const utf=new TextDecoder();
const strings=D.pieces.map(piece=>utf.decode(Uint8Array.from(piece.match(/../g)||[],p=>parseInt(p,16))));
const truth=words(D.truth), T=D.n*8;
for(const model of Object.values(D.arms)){
 model.words=words(model.words);
 for(const b of [1,2]){
   model[b].paths=bytes(model[b].paths);model[b].left=words(model[b].left);
 }
}
let cursor=0;
const text=x=>Array.from(x,i=>strings[i]).join('');
const display=(id,value)=>$(id).textContent=value;
const model=()=>D.arms[$('#model').value];
const budget=()=>Number($('#beam').value);
const length=b=>2*b+1;
function visit(index,b,armSet=model()){
 const count=length(b), arm=armSet[b], lo=index*count;
 return {steps:arm.paths.slice(lo,lo+count),left:arm.left.slice(lo,lo+count)};
}
function get(i,b=budget(),armSet=model()){
 const {steps,left}=visit(i,b,armSet);
 const slot=i%8, row=i-slot, hit=steps.at(-1), at=i*16, start=16*(row+hit);
 const answer=armSet.words.slice(start+8,start+16), target=truth.slice(at+8,at+16);
 return {i,b,slot,row,steps,left,hit,cue:truth.slice(at,at+8),target,answer,
         oracle:armSet.words.slice(at+8,at+16),same:target.reduce((s,id,j)=>s+(answer[j]===id),0)};
}
function reply(where,ids,target){
 const cells=Array.from(ids,(v,i)=>{
  const item=elt(v===target[i]?'span':'mark',strings[v]);
  item.title='Subword '+v+(v===target[i]?'':' · target '+target[i]);
  return item;
 });
 $(where).replaceChildren(...cells);
}
function mapTurns({steps,left,slot,b}){
 const target=$('#turns');target.replaceChildren();
 let offset=0, parents=[0];
 for(let depth=0;depth<3;depth++){
  const row=elt('div',null,'level'), span=4>>depth, count=depth<2?b:1;
  const keep=steps.slice(offset,offset+count);
  const base=depth===0?0:depth===1?1:1+b;
  for(let child=0;child<8/span;child++){
   const j=parents.indexOf(child>>1);
   const title=span===1?(child+1).toString():(child*span+1)+'–'+((child+1)*span);
   const node=elt('div');
   node.style.gridColumn='span '+span;
   if(keep.includes(child))node.classList.add('alive');
   if(child===(slot/span|0))node.classList.add('goal');
   node.append(elt('b',title));
   if(j>=0){
    const s=left[base+j];
    const chance=(child%2===0?s:10000-s)/100;
    const narrow=window.innerWidth<520, cut=narrow?1:.1;
    const label=chance<cut?'<'+cut+'%':chance>100-cut?'>'+(100-cut)+'%':chance.toFixed(narrow?0:1)+'%';
    node.classList.add('open');
    node.append(elt('small',label));
    node.title='Local preference '+(chance===100?'>99.99':chance===0?'<0.01':chance.toFixed(2))+'%';
   }else node.append(elt('small','—'));
   row.append(node);
  }
  target.append(row);parents=Array.from(keep);offset+=count;
 }
}
function story({row,slot,hit}){
 const list=[];
 for(let i=0;i<8;i++){
  const start=16*(row+i), part=(tag,a)=>{const raw=text(truth.slice(start+a,start+a+8));return tag?elt(tag,raw):document.createTextNode(raw)};
  list.push(part(i===slot?'span':'',0),part(i===slot?'b':i===hit?'i':'',8));
 }
 $('#storytext').replaceChildren(...list);
}
function refresh(){
 const a=get(cursor), entry=$('#model').value, part=entry+(a.b===2?'Beam':'');
 $('#story').value=(cursor>>3)+1;$('#slot').value=String(a.slot);
 display('#cue',text(a.cue));display('#original',text(a.target));
 reply('#answer',a.answer,a.target);reply('#oracle',a.oracle,a.target);
 display('#selected','Reader returned from '+(a.hit+1));
 const c=a.hit===a.slot;
 const result=c?'Right place':('Wanted '+(a.slot+1)+' but opened '+(a.hit+1));
 display('#status',result+' · '+a.same+' of 8 subwords right');
 $('#status').classList.toggle('warn',!c||a.same<8);
 const shorter=entry==='Hybrid',n=3+a.b-Number(shorter);
 display('#steps',(shorter?'This lookup compares the two stored roots first. ':'')+'The tree encodes the quote, expands '+n+' parents into '+(n*2)+' child messages and decodes one answer leaf. A full read expands '+(shorter?14:15)+' parents and decodes 16 leaves.');
 mapTurns(a);story(a);repairs();compareRead();compareRoots();
 for(const row of $('#summary').children)row.classList.toggle('active',row.dataset.key===part);
 display('#rowInfo','Exploring the first '+D.n+' report fragments in arrival order · '+(cursor+1).toLocaleString('en-US')+' of '+T.toLocaleString('en-US')+' quotes. Buttons jump to the next example of each outcome.');
}
function move(step,condition=()=>true,force=null){
 for(let k=1;k<=T;k++){
   const candidate=(cursor+k*step+T)%T;
   if(condition(get(candidate))){
    if(force)$('#beam').value=String(force);
    cursor=candidate;refresh();return;
   }
 }
 display('#status','This outcome is absent from the displayed examples.');
}
function totals(){
 const rates=x=>(100*x/(D.total*8)).toFixed(2)+'%';
 for(const [k,label] of [['Three','Three bits · one path'],['ThreeBeam','Three bits · two paths'],
  ['ThreeFull','Three bits · full read'],['ThreeOracle','Three bits · direct'],
  ['Wrong','Three bits · wrong quote'],['Shuffled','Three bits · shuffled'],
  ['Hybrid','Two roots · one path'],['HybridBeam','Two roots · two paths'],
  ['HybridFull','Two roots · full read'],['HybridOracle','Two roots · direct'],
  ['Control','FP16 · one path'],['ControlBeam','FP16 · two paths'],
  ['ControlFull','FP16 · full read'],['ControlOracle','FP16 · direct'],
  ['LiteralPrefix','Exact six-subword prefix'],['LiteralDirect','Stored answer · direct']]){
   if(!D.rows[k])continue;
   const s=D.rows[k], line=elt('tr');line.dataset.key=k;
   const direct=k.endsWith('Oracle')||k.endsWith('Direct');
   for(const item of [label,direct?'Given':rates(s.found),rates(s.joint),rates(s.ids/8)])line.append(elt('td',item));
   $('#summary').append(line);
 }
 display('#literal','In 192 bytes the reader can store six subwords from every quote and each complete answer. Exact prefix lookup gave the right place and answer on '+rates(D.rows.LiteralPrefix.joint)+' of these queries. A literal 14-bit record costs 224 bytes. Huffman coding preserved all 128 IDs for '+D.huff.toFixed(2)+' bytes on average, including lengths and the shared codebook.');
}
for(let i=0;i<8;i++)$('#slot').append(new Option(String(i+1),String(i)));
$('#story').max=D.n;
$('#story').onchange=()=>{cursor=(Math.min(D.n,Math.max(1,Math.trunc(Number($('#story').value)||1)))-1)*8+cursor%8;refresh()};
$('#slot').onchange=()=>{cursor=cursor-cursor%8+Number($('#slot').value);refresh()};
$('#prev').onclick=()=>move(-1);
$('#next').onclick=()=>move(1);
$('#hit').onclick=()=>move(1,x=>x.same===8&&x.slot===x.hit);
$('#loss').onclick=()=>move(1,x=>x.same<8&&x.slot===x.hit);
$('#miss').onclick=()=>move(1,x=>x.slot!==x.hit);
$('#rescued').onclick=()=>move(1,x=>get(x.i,1).hit!==x.slot&&get(x.i,2).hit===x.slot,2);
$('#model').onchange=$('#beam').onchange=refresh;
window.onresize=()=>mapTurns(get(cursor));
const fixed=D.fix;
function active(read){return read.slot===read.hit||$('#fixMode').value==='Direct'}
function outcomes(read){
 const suffix=$('#fixMode').value,start=read.i*8;
 const entry=(label,response)=>({label,response,same:response.reduce((n,v,i)=>n+(read.target[i]===v),0)});
 return [entry('Unchanged',suffix?read.oracle:read.answer),
         entry('Self',fixed['Self'+suffix].slice(start,start+8)),
         entry('Side',fixed['Side'+suffix].slice(start,start+8))];
}
function repairs(){
 if(!fixed)return;
 const r=get(cursor,1,D.arms.Three), values=outcomes(r);
 const origin=$('#fixMode').value==='Direct'?'Given passage '+(r.slot+1):'Wanted passage '+(r.slot+1)+' · Opened '+(r.hit+1);
 display('#fixMessage','Story '+((cursor>>3)+1)+' · '+origin);
 display('#fixTruth',text(r.target));display('#fixQuote',text(r.cue));
 const body=$('#fixRead');body.replaceChildren();
 for(const item of values){
   const row=elt('div',null,'fixLine'), words=elt('div',null,'phrase');
   words.id='fix'+item.label;
   row.append(elt('b',item.label),words,elt('span',item.same+' / 8','counter'));
   body.append(row);reply('#'+words.id,item.response,r.target);
 }
}
function stepRepair(test){
 $('#model').value='Three';$('#beam').value='1';
 for(let i=1;i<=T;i++){
   const where=(cursor+i)%T,r=get(where,1);
   if(!active(r))continue;
   const [original,self,side]=outcomes(r);
   if(original.same<8&&test(self.same===8,side.same===8)){cursor=where;refresh();return;}
 }
 refresh();display('#fixMessage','This comparison has no matching case in the 512 shown stories.');
}
function repairTable(){
 if(!fixed)return;
 $('#fix').hidden=false;
 for(const key of ['Side','Self','SelfDirect','SideDirect'])fixed[key]=words(fixed[key]);
 $('#fixMode').onchange=repairs;
 $('#fixGain').onclick=()=>stepRepair((a,b)=>!a&&b);
 $('#fixLoss').onclick=()=>stepRepair((a,b)=>a&&!b);
 $('#fixAny').onclick=()=>stepRepair((a,b)=>a||b);
 const rate=number=>(100*number/(D.total*8)).toFixed(2)+'%';
 for(const [key,label] of [['Unchanged','Chosen address'],['Self','Chosen · Self'],['Side','Chosen · Side'],
    ['UnchangedDirect','Given address'],['SelfDirect','Given · Self'],['SideDirect','Given · Side'],
    ['DonorCue','Given · Side, wrong quote'],['DonorRoot','Given · Side, wrong root']]){
    const r=fixed.totals[key],line=elt('tr');
    for(const item of [label,rate(r.joint),r.joint_gain,r.joint_loss,rate(r.ids/8)])line.append(elt('td',item));
    $('#fixRows').append(line);
 }
 const pass=fixed.outcome==='success';
 display('#fixCompare','Side needed a reliable gain of at least one percentage point in complete returns over both Self and Unchanged, plus higher subword accuracy than Self and a gain over each swap. '+(pass?'It passed every requirement.':fixed.outcome==='negative'?'The gain over Self was 0.865 points, with a lower bound of 0.702. The other tests passed.':'The comparison was inconclusive.'));
}

const study=D.objective;
const losses=['Unchanged','Text','Latent','Wrong','Blend'];
function absolute(i,k){
 const expected=truth.slice(i*16+8,i*16+16), ids=study[k].words.slice(8*i,8*i+8);
 return {ids,expected,cue:truth.slice(i*16,i*16+8),cos:study[k].angle[2*i],
         count:ids.reduce((n,v,j)=>n+(v===expected[j]),0)};
}
function compareRead(){
 if(!study)return;
 const ref=absolute(cursor,'Text'), id=$('#lossIDs');id.replaceChildren();
 display('#whereLoss','Story '+((cursor>>3)+1)+' · Passage '+(cursor%8+1));
 display('#lossQuote',text(ref.cue));display('#lossTruth',text(ref.expected));
 for(const k of losses){
  const r=absolute(cursor,k), item=elt('div',null,'lossLine');
  const tokens=elt('div',null,'phrase');
  tokens.id='answer'+k;
  item.append(elt('b',k),tokens,elt('span',r.count+' / 8'),elt('small','Cosine '+r.cos.toFixed(3)));
  id.append(item);
  reply('#'+tokens.id,r.ids,r.expected);
 }
}
function selectLoss(test){
 for(let i=1;i<=T;i++){
  const q=(cursor+i)%T;
  if(test(absolute(q,'Text'),absolute(q,'Blend'),absolute(q,'Latent'))){
   $('#model').value='Three';$('#beam').value='1';$('#fixMode').value='Direct';
   cursor=q;refresh();return;
  }
 }
 display('#whereLoss','There is no matching case among the 512 stories displayed.');
}
function initLoss(){
 if(!study)return;
 $('#targets').hidden=false;
 for(const k of losses){
  const v=study[k], raw=new DataView(bytes(v.angle).buffer);
  v.angle=Float32Array.from({length:raw.byteLength/4},(_,j)=>raw.getFloat32(j*4,true));
  v.words=words(v.words);
 }
 $('#lossAngle').onclick=()=>selectLoss((t,b,l)=>l.cos>t.cos+.01&&l.count<t.count);
 $('#lossText').onclick=()=>selectLoss((t,b)=>t.count===8&&b.count<8);
 $('#lossBlend').onclick=()=>selectLoss((t,b)=>b.count===8&&t.count<8);
 const rate=number=>(100*number/(D.total*8)).toFixed(2)+'%';
 for(const k of losses){
  const row=elt('tr'), r=study.points[k], g=study.points[k+'Direct'], m=study.angles[k];
  for(const cell of [k,rate(r.joint),rate(r.ids/8),rate(g.exact),m.answer.toFixed(4),m.margin.toFixed(4)])row.append(elt('td',cell));
  $('#lossRows').append(row);
 }
 const band=data=>data.map(v=>(v>=0?'+':'')+(v*100).toFixed(3));
 const [p,lo,hi]=band(study.bands.Text_joint);
 const [q,l,h]=band(study.bands.Text_ids);
 display('#lossResult','With the address chosen, Blend minus Text was '+p+' percentage points ['+lo+', '+hi+'] for the right location and complete answer, and '+q+' ['+l+', '+h+'] for subword accuracy. Intervals resample whole stories.');
}

function both(i){
 return [get(i,budget(),D.arms.Three),get(i,budget(),D.arms.Hybrid)];
}
function fullHit(q){return q.hit===q.slot&&q.same===8}
function compareRoots(){
 if(!D.arms.Hybrid)return;
 const [one,two]=both(cursor),body=$('#pairResults');body.replaceChildren();
 display('#pairLabel','Story '+((cursor>>3)+1)+' · Passage '+(one.slot+1)+' · '+(one.b===1?'One path':'Two paths'));
 display('#pairQuote',text(one.cue));
 for(const [k,r] of [['Original',null],['One root',one],['Two roots',two]]){
  const line=elt('div',null,'lossLine');
  const ids=elt('div',null,'phrase');ids.id='pair'+k.replace(' ','');
  const label=r?'Opened '+(r.hit+1):'Expected';
  const passage=elt('small',label);
  if(r)passage.style.color=r.slot===r.hit?'var(--green)':'#925806';
  line.append(elt('b',k),ids,elt('span',r?r.same+' / 8':''),passage);
  body.append(line);reply('#'+ids.id,r?r.answer:one.target,one.target);
 }
}
function walkPair(test,arm){
 for(let i=1;i<=T;i++){
  const q=(cursor+i)%T;
  if(test(...both(q))){
    $('#model').value=arm;cursor=q;refresh();return;
  }
 }
 display('#pairLabel','No matching case among the examples shown.');
}
function initRoots(){
 if(!D.arms.Hybrid)return;
 $('#model').add(new Option('Two roots · 192 B','Hybrid'),1);
 $('#twin').hidden=false;
 $('#shortWins').onclick=()=>walkPair((a,b)=>!fullHit(a)&&fullHit(b),'Hybrid');
 $('#longWins').onclick=()=>walkPair((a,b)=>fullHit(a)&&!fullHit(b),'Three');
 $('#bothMiss').onclick=()=>walkPair((a,b)=>a.hit===a.slot&&b.hit===b.slot&&a.same<8&&b.same<8,'Hybrid');
 const rate=x=>(100*x/(D.total*8)).toFixed(2)+'%';
 display('#pairRecap','With one path, exact answers at the right address rose from '+rate(D.rows.Three.joint)+' to '+rate(D.rows.Hybrid.joint)+'. Given the correct address, complete answers rose from '+rate(D.rows.ThreeOracle.joint)+' to '+rate(D.rows.HybridOracle.joint)+'.');
 if(!D.length)return;
 $('#factor').hidden=false;
 const s=D.length.rows;
 for(const k of [...losses,'Amplified']){
  const row=elt('tr'),orig=s[k],unit=s[k+'Unit'];
  for(const v of [k,D.length.norms[k].raw.toFixed(2),orig.joint.toLocaleString('en-US'),unit.joint.toLocaleString('en-US'),rate(orig.ids/8),rate(unit.ids/8)])
   row.append(elt('td',v));
  $('#lengthRows').append(row);
 }
 display('#lengthRecap','Undoing artificial stretching restored nearly all of the original full-hit rate. Restoring unit length after Latent training left '+s.LatentUnit.joint+' hits, compared with '+s.Latent.joint+' before. Length alone fails to explain the missing words.');
}

totals();repairTable();initLoss();initRoots();refresh();
