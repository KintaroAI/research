const fmt=n=>n.toLocaleString('en-US'),mb=n=>(n/1e6).toFixed(2)+' MB';
const size=$('#size'),slider=$('#slider'),group=$('#group'),query=$('#query');
for(const n of Object.keys(D.views))size.add(new Option(fmt(+n),n));
size.value='98304';
['Lion','Apple','Tree','Foot','Jar','Ocean','Queen','Kite'].forEach((s,i)=>query.add(new Option(s,i)));
function bar(row,v,style=''){
  let x=elt('td'),track=elt('div',null,'track '+style),fill=elt('div');
  fill.style.width=(v*100)+'%';track.append(fill);x.append(track);row.append(x,elt('td',pct(v)));
}
function draw(){
  const n=+size.value,w=D.widths[slider.value],z=D.views[n],v=z[w].Grouped,c=v.parents+v.leaves;
  $('#beam').textContent=w;
  $('#work').textContent=fmt(c);
  $('#split').textContent=fmt(v.parents)+' parents + '+fmt(v.leaves)+' passages';
  $('#kept').textContent=pct(v.recall);
  $('#range').textContent='95% interval · '+v.ci.map(pct).join(' – ');
  $('#bytes').textContent=mb(v.storage);
  $('#inside').textContent=mb(v.storage-n*52)+' in parent vectors';
  const table=$('#comparison');table.replaceChildren();
  D.widths.forEach((b,i)=>{
    let r=z[b].Grouped,row=elt('tr'),cell=elt('td'),btn=elt('button',b);
    btn.setAttribute('aria-pressed',b===w);btn.onclick=()=>{slider.value=i;draw();table.rows[i].querySelector('button').focus()};
    if(b===w)row.className='selected';cell.append(btn);
    row.append(cell,elt('td',fmt(r.parents+r.leaves)));bar(row,r.recall);bar(row,z[b].Order.recall,'order');table.append(row);
  });
  $('#random').textContent='A uniform sample of '+fmt(Math.min(c,n))+' passages would find '+(100*Math.min(c/n,1)).toFixed(2)+'% on average.';
  const sample=z[w][group.value].cases[query.value];
  $('#input').textContent=D.examples[query.value];
  $('#case').textContent='Top-ten recall for this query · '+pct(sample.recall);
  const results=$('#results');results.replaceChildren();
  for(const [k,score,hit] of sample.found){
    let row=elt('div'),p=elt('p');
    if(hit>0)p.append(elt('span',hit===1?'✓':'✓ '+pct(hit),'accent'));
    p.append(D.passages[k]);row.append(elt('small',score.toFixed(3)),p);results.append(row);
  }
}
for(let x of [size,slider,group,query])x.oninput=draw;
draw();
