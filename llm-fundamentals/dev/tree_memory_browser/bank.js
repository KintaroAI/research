const raw=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0));
const u16=s=>{
 const v=new DataView(raw(s).buffer);
 return Uint16Array.from({length:v.byteLength/2},(_,i)=>v.getUint16(i*2,true));
};
const utf=new TextDecoder(), pieces=D.pieces.map(p=>utf.decode(Uint8Array.from(p.match(/../g)||[],v=>parseInt(v,16))));
const text=seq=>Array.from(seq,id=>pieces[id]).join('');
const put=(id,s)=>$(id).textContent=s;
const fmt=n=>n.toLocaleString('en-US');
const rate=n=>(100*n/D.count).toFixed(2)+'%';
const questions=u16(D.questions), ranks=u16(D.rank);
const labels={
 Sum1:'Dense · first choice',Sum4:'Dense · sum, 4',Sum16:'Dense · sum, 16',Sum128:'Dense · sum, 128',
 Child:'Dense · child only, 16',Damaged:'Dense · damaged, 16',
 Grouped4:'Grouped · width 4',Arrival4:'Arrival · width 4',
 Grouped16:'Grouped · width 16',Arrival16:'Arrival · width 16',
 Grouped64:'Grouped · width 64',Arrival64:'Arrival · width 64',
 GroupedChild:'Grouped · child only, 16',ArrivalChild:'Arrival · child only, 16'
};
for(const record of Object.values(D.answers)){
 for(const key of ['address','quote','words'])record[key]=u16(record[key]);
 record.offered=raw(record.offered);
}
let cursor=0,cutoff=1;
const widths=[2,16,128,1024,16384];
function chart(){
 const size=widths[Number($('#scale').value)];
 const width=Math.min(size,cutoff);
 put('#bankCount',fmt(size/2)+(size===2?' story':' stories')+' · '+fmt(size)+' halves');
 $('#scale').setAttribute('aria-valuetext',fmt(size)+' candidate halves');
 const body=$('#chart');body.replaceChildren();
 for(const k of ['Hybrid','Three','Shuffled']){
  const value=D.lookup[k][size][cutoff].all;
  const line=elt('div',null,'metric'),rail=elt('div',null,'rail'),bar=elt('span');
  bar.style.width=rate(value);rail.append(bar);
  line.append(elt('div',k),rail,elt('b',rate(value)));body.append(line);
 }
 for(const item of $('#cuts').children)item.setAttribute('aria-pressed',String(Number(item.dataset.cut)===cutoff));
 put('#offer',width===size?'The list covers every candidate.':fmt(width)+' of '+fmt(size)+' candidate halves retained. The reader still has to pick one.');
}
$('#scale').oninput=chart;
for(const item of $('#cuts').children)item.onclick=()=>{cutoff=Number(item.dataset.cut);chart()};
function example(i,tag){
 const m=D.answers[tag],start=i*8,pos=m.address[i],cue=questions.slice(i*16,i*16+8);
 const target=questions.slice(i*16+8,i*16+16);
 const words=m.words.slice(start,start+8),quote=m.quote.slice(start,start+8);
 const same=words.reduce((v,id,j)=>v+(id===target[j]),0);
 return {i,pos,cue,target,words,quote,same,offered:!!m.offered[i],correct:i===pos,joint:i===pos&&same===8};
}
function mark(id,ids,expected){
 const items=Array.from(ids,(v,i)=>{
  const node=elt(v===expected[i]?'span':'mark',pieces[v]);
  node.title='ID '+v+(v===expected[i]?'':' · expected '+expected[i]);
  return node;
 });
 $(id).replaceChildren(...items);
}
const address=i=>'Story '+fmt((i>>3)+1)+' · Passage '+(i%8+1);
function refresh(){
 const key=$('#reader').value,ex=example(cursor,key);
 $('#story').value=(cursor>>3)+1;$('#slot').value=cursor%8;
 put('#position',address(cursor)+' · Requested half ranks '+fmt(ranks[cursor])+' of 16,384 in the full scan');
 put('#cue',text(ex.cue));put('#target',text(ex.target));
 const flag=(ok,a,b)=>elt('span',ok?a:b,'badge '+(ok?'good':'bad'));
 $('#signal').replaceChildren(flag(ex.offered,'On the list','Missing from list'),
                              flag(ex.correct,'Right passage','Wrong passage'),
                              flag(ex.joint,'Joint hit','Joint miss'));
 mark('#chosen',ex.quote,ex.cue);mark('#answer',ex.words,ex.target);
 put('#source',address(ex.pos));put('#count',ex.same+' of 8 original IDs correct');
 const note=ex.joint?'Recovered exactly.':!ex.offered?'The correct message never reached the final choice.':
   (ex.pos>>2)!==(cursor>>2)?'The right message was available. Another message won.':
   !ex.correct?'The right message won. A lower choice opened a different passage.':
   'The reader reached the right passage. The decoded answer still lost words.';
 put('#patch',note+' Search used '+fmt(D.answers[key].cost)+' comparisons.');
 for(const row of $('#totals').children)row.classList.toggle('live',row.dataset.tag===key);
}
function jump(fn,tag){
 for(let j=1;j<=D.n;j++){
  const at=(cursor+j)%D.n;
  if(fn(at)){$('#reader').value=tag;cursor=at;refresh();return}
 }
 put('#position','This outcome is absent among the displayed examples.');
}
function init(){
 for(const [tag,label] of Object.entries(labels)){
   const entry=D.answers[tag],s=entry.stats;
   $('#reader').append(new Option(label,tag));
   const row=elt('tr'),link=elt('button',label),cell=elt('td');
   row.dataset.tag=tag;
   link.onclick=()=>{$('#reader').value=tag;refresh();$('#reader').scrollIntoView({block:'center'});$('#reader').focus()};
   cell.append(link);row.append(cell);
   for(const value of [fmt(entry.cost),rate(entry.supplied),rate(s.found),rate(s.ids/8),fmt(s.joint),rate(s.joint)])row.append(elt('td',value));
   $('#totals').append(row);
 }
 for(let j=0;j<8;j++)$('#slot').append(new Option(String(j+1),String(j)));
 $('#reader').value='Sum16';
 $('#reader').onchange=refresh;
 $('#story').onchange=()=>{cursor=(Math.max(1,Math.min(D.n/8,Math.trunc(Number($('#story').value)||1)))-1)*8+cursor%8;refresh()};
 $('#slot').onchange=()=>{cursor=cursor-cursor%8+Number($('#slot').value);refresh()};
 $('#prev').onclick=()=>{cursor=(cursor+D.n-1)%D.n;refresh()};
 $('#next').onclick=()=>{cursor=(cursor+1)%D.n;refresh()};
 $('#restored').onclick=()=>jump(i=>!example(i,'Sum1').joint&&example(i,'Sum16').joint,'Sum16');
 $('#lost').onclick=()=>jump(i=>example(i,'Sum16').joint&&!example(i,'Grouped16').joint,'Grouped16');
 $('#new').onclick=()=>jump(i=>!example(i,'Sum16').joint&&example(i,'Grouped16').joint,'Grouped16');
 $('#copied').onclick=()=>jump(i=>{const e=example(i,$('#reader').value);return e.correct&&!e.joint},$('#reader').value);
 const sum=D.answers.Sum16.stats,group=D.answers.Grouped16.stats,arrival=D.answers.Arrival16.stats;
 const share=(group.joint*100/sum.joint).toFixed(2);
 put('#decision','Grouped width 16 used '+fmt(D.answers.Grouped16.cost)+' comparisons and returned '+fmt(group.joint)+' joint hits. Arrival order gave '+fmt(arrival.joint)+' for the same work. That grouped count was '+share+'% of dense Sum’s '+fmt(sum.joint)+', below the 50% target. Only '+fmt(group.common)+' of those exact dense hits survived.');
 put('#literally','Given the correct half, the learned reader reached '+rate(D.full.joint)+' joint hits. A literal store keeping six subwords of each quote and all the answers reached '+rate(D.literal.joint)+' with the same 192 bytes per story, before indexing. The sparse tree adds 2,129,408 bytes of summaries and placement beyond the optional 8,388,608 bytes of cached keys.');
 chart();refresh();
}
init();
