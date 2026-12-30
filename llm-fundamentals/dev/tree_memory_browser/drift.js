let current=0,method='Reopen';
const record=i=>Math.floor(i/4);
const complete=i=>D.ids[record(i)].every((v,j)=>v===D.read[record(i)][j]);
const correct=(k,i)=>D.keys[k].ranks[i]===1;
function selectExample(filter,key){
 for(let n=1;n<=4096;n++){
  const i=(current+n)%4096;
  if(filter(i)){current=i;method=key;render();return}
 }
 throw Error('No matching record');
}
function drawText(place,ids,highlight){
 const field=$(place);
 field.replaceChildren();
 ids.forEach((v,j)=>{
  const span=elt(highlight(j)?'mark':'span',D.vocab[v]);
  span.title='Subword '+(j+1)+' · ID '+v;
  field.append(span);
 });
}
function metric(description,value){
 const cell=elt('div');
 cell.append(elt('small',description),elt('div',value,'big'));
 $('#summary').append(cell);
}
function render(){
 const r=record(current),slot=current%4;
 $('#row').value=r+1;
 [...$('#segment').children].forEach((e,j)=>e.setAttribute('aria-pressed',j===slot));
 drawText('#input',D.ids[r],j=>Math.floor(j/16)===slot);
 drawText('#copy',D.read[r],j=>D.read[r][j]!==D.ids[r][j]);
 const count=$('#copy').querySelectorAll('mark').length;
 $('#survived').textContent='Recovered · '+(64-count)+' of 64 exact'+(count?' · changed pieces highlighted':'');
 const selected=D.keys[method],winner=selected.first[current];
 $('#winner').textContent='Record '+(winner+1)+(winner===r?' · correct':' · wrong')+' · '+selected.name;
 $('#match').textContent=D.ids[winner].map(v=>D.vocab[v]).join('');
 $('#summary').replaceChildren();
 metric('Rank of correct record',selected.ranks[current]+' / 1,024');
 metric('Cosine after unpacking',D.reopen[r][slot].toFixed(3));
 metric('Cosine after re-encoding',D.rewrite[r][slot].toFixed(3));
 for(const [key,z] of Object.entries(D.keys)){
  const tr=$('#key-'+key);
  tr.classList.toggle('chosen',method===key);
  tr.querySelector('button').setAttribute('aria-pressed',method===key);
  tr.children[1].textContent=z.ranks[current];
 }
}
for(const [key,z] of Object.entries(D.keys)){
 const row=elt('tr'),action=elt('button',z.name),name=elt('td');
 row.id='key-'+key;
 action.onclick=()=>{method=key;render()};
 name.append(action);
 const performance=elt('td',pct(z.rate));
 const bar=elt('span',null,'bar');bar.style.width=(80*z.rate)+'px';performance.prepend(bar);
 row.append(name,elt('td'),performance,elt('td',pct(z.ten)),elt('td',pct(z.clean)));
 $('#stats tbody').append(row);
}
for(let j=0;j<4;j++){
 const btn=elt('button',j+1);
 btn.onclick=()=>{current=record(current)*4+j;render()};
 $('#segment').append(btn,' ');
}
$('#row').onchange=e=>{
 const n=Math.max(1,Math.min(1024,Math.floor(Number(e.target.value)||1)));
 current=(n-1)*4+current%4;render();
};
$('#previous').onclick=()=>{current=(current+4092)%4096;render()};
$('#next').onclick=()=>{current=(current+4)%4096;render()};
$('#lost').onclick=()=>selectExample(i=>complete(i)&&correct('Original',i)&&
                                  correct('Reencode',i)&&!correct('Reopen',i),'Reopen');
$('#restore').onclick=()=>selectExample(i=>!correct('Shortcut',i)&&correct('Source',i),'Source');
$('#broken').onclick=()=>selectExample(i=>!complete(i),'Reencode');
$('#failed').onclick=()=>selectExample(i=>!correct('Original',i),'Original');
$('#lost').click();
