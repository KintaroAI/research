const dense=['Full','Boundary','Inside','Pairs','PairsInside'];
const tree=['Ordered','Split','Mixed','Sibling','Coin','Noise'];
const panel=$('#panel'),model=$('#model'),vectors=$('#vectors'),policy=$('#policy');
const family=$('#family');
const usingReader=()=>family.value==='dense';
const data=()=>D.panels[panel.value], key=k=>usingReader()?k:vectors.value+k+policy.value;
const stats=k=>data().path[key(k)];
const m=()=>stats(model.value);
let i=0,order=[0,1,2,3],mode='blind';
const guess=()=>D.paths[m().paths[i]],answer=()=>data().truth[i];
const letters=x=>x.map(j=>'ABCD'[j]).join(' → ');
const same=(a,b)=>a.every((x,k)=>x===b[k]);
function move(n,d){
  [order[n],order[n+d]]=[order[n+d],order[n]];
  mode='blind';draw();
  const row=$('#tiles').children[n+d],btn=row.querySelector('button:not(:disabled)');
  if(btn)btn.focus({preventScroll:true});
}
function draw(){
  if(mode==='model')order=guess().slice();
  if(mode==='original')order=answer().slice();
  const d=data(),truth=answer(),show=mode!=='blind';
  $('#row').textContent=(i+1)+' / '+d.text.length;
  $('#details').textContent='Story '+d.rows[i]+' · '+({
    Gap:'Sixteen subwords were omitted between pieces.',
    Sentence:'The pieces start just after a likely sentence ending.',
    Contiguous:'The pieces touch. Look for words that cross the cut.'
  })[panel.value];
  const tiles=$('#tiles');tiles.replaceChildren();
  order.forEach((t,k)=>{
    let li=elt('li',null,'block'+(show?(truth[k]===t?' right':' off'):''));
    li.append(elt('b','ABCD'[t]),elt('blockquote',d.text[i][t]));
    const actions=elt('div');
    for(const j of [-1,1]){
      let b=elt('button',j===1?'↓':'↑');
      b.setAttribute('aria-label','Move '+('ABCD'[t])+(j===1?' later':' earlier'));
      b.disabled=k+j<0||k+j>=4;b.onclick=()=>move(k,j);actions.append(b);
    }
    li.append(actions);tiles.append(li);
  });
  const info=$('#solution');info.replaceChildren();
  if(!show)info.append('Choose an order with the arrows. The letters reflect the shuffle.');
  else {
    let ok=same(truth,order),explain=mode==='model'?model.value+' chose ':mode==='original'?'Original order · ':'You chose ';
    info.append(elt('strong',explain+letters(order)+(ok?' · Exact match':' · Different order')));
    if(usingReader()){
      const costs=m().cost[i],index=D.paths.findIndex(p=>same(order,p));
      const total=costs[index],best=Math.min(...costs);
      info.append(elt('div','Cost of this order · '+total.toFixed(2)+' bits · '+(total-best).toFixed(2)+' above the lowest','sub'));
    }else{
      const scores=m().scores[i];
      const link=order.slice(1).map((x,j)=>scores[order[j]][x]);
      info.append(elt('div','Link scores for this order · '+link.map(v=>v.toFixed(3)).join('  /  '),'sub'));
    }
    const twin=usingReader()?'StudentSplit':'Full';
    info.append(elt('div',(usingReader()?'Tree · Split with student targets':'Dense · Full')+' chose '+letters(D.paths[d.path[twin].paths[i]]),'sub'));
    if(mode==='original')info.append(elt('div','Start positions · '+d.origins[i].map(x=>x+1).join(', '),'sub'));
  }
  const bars=$('#bars'),r=m().rates;bars.replaceChildren();
  for(const [field,label] of [['exact','All four in order'],['edges','Correct links'],['precedence','Pairwise order']]){
    const t=elt('div');t.append(elt('div',pct(r[field]),'big'),elt('small',label));bars.append(t);
  }
  $('#note').textContent='All '+d.n.toLocaleString('en-US')+' stories · '+(usingReader()?'Dense language model · '+model.value:vectors.value+' targets · '+policy.selectedOptions[0].text);
  let table=elt('table'),tr=elt('tr');
  for(let h of ['Model','Exact order','Links','First piece','Last piece'])tr.append(elt('th',h));
  table.append(tr);
  for(let k of (usingReader()?dense:tree)){
    const rates=stats(k).rates;
    tr=elt('tr',null,k===model.value?'selected':'');
    tr.append(elt('td',k));
    const cell=elt('td',null,'name'),bar=elt('span',null,'bar');bar.style.width=100*rates.exact+'px';
    cell.append(bar,elt('span',pct(rates.exact),'num'));tr.append(cell);
    for(let field of ['edges','first','last'])tr.append(elt('td',pct(rates[field])));
    table.append(tr);
  }
  $('#chart').replaceChildren(table);
}
function story(j){i=(j+data().text.length)%data().text.length;order=[0,1,2,3];mode='blind';draw()}
function find(right){
  for(let j=1;j<=data().text.length;j++){
    i=(i+1)%data().text.length;
    if(same(guess(),answer())===right){mode='model';draw();return}
  }
  $('#solution').textContent='No such example in this sample.';
}
for(let [id,state] of [['check','mine'],['real','original'],['predict','model']]){
  $('#'+id).onclick=()=>{mode=state;draw()};
}
$('#prev').onclick=()=>story(i-1);$('#next').onclick=()=>story(i+1);$('#shuffle').onclick=()=>story(i);
$('#correct').onclick=()=>find(true);$('#incorrect').onclick=()=>find(false);
family.onchange=()=>{
  for(const s of [policy,vectors])s.parentElement.style.display=usingReader()?'none':'';
  model.replaceChildren(...(usingReader()?dense:tree).map(k=>new Option(k,k)));
  model.value=usingReader()?'Full':'Split';
  draw();
};
panel.onchange=()=>story(0);model.onchange=vectors.onchange=policy.onchange=draw;
draw();
