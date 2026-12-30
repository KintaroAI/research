const count=x=>x.toLocaleString('en-US');
const delta=x=>Math.abs(x).toFixed(5)+(x<0?' extra bits':' bits saved');
function draw(){
  const m=$('#search').value, pick=$('#policy');
  if(m!=='W64')pick.value='Guard';
  pick.disabled=m!=='W64';
  const r=D.methods[m][pick.value],p=r.present,a=r.absent;
  const work=m==='Rare'?'80.35 index entries visited on average':
    count(D.costs[m][0]+D.costs[m][1])+' vectors compared';
  $('#work').textContent=work+' per question. Additional rules were measured only for 64 branches.';
  $('#path').replaceChildren();
  for(const [label,n] of [['In shortlist',p.found],['Selected',p.selected],['Accepted',p.good]]){
    const row=elt('div'),metric=elt('div',label+' · '+count(n)+' / 3,840  ('+pct(n/3840)+')');
    const track=elt('div'),bar=elt('div');
    bar.style.cssText='height:13px;background:#00725f;border-radius:4px;width:'+pct(n/3840);
    track.style.cssText='border-radius:4px;background:#e3ebe9;margin:.2rem 0 .8rem';
    track.append(bar);row.append(metric,track);$('#path').append(row);
  }
  $('#error').textContent=count(p.refused)+' correct winners were declined. '+
    count(p.wrong)+' wrong passages were accepted. When the source was absent, '+count(a.opens)+' were accepted.';
  $('#yes').textContent=delta(p.saved);$('#no').textContent=delta(a.saved);
}
for(const rule of $('#policy').options){
  const row=elt('tr'),r=D.methods.W64[rule.value],p=r.present;
  for(const item of [rule.text,p.good,p.wrong,p.saved.toFixed(5),r.absent.opens])
    row.append(elt('td',String(item)));
  $('tbody').append(row);
}
for(const [i,x] of D.samples.entries())$('#example').add(new Option(x.label+' · '+(i%5+1),i));
function example(){
  const x=D.samples[$('#example').selectedIndex];
  const verb=k=>x.accept.includes(k)?'opened':'declined';
  $('#result').textContent='Question '+count(x.question)+' · '+(x.available?'Source present':'Source absent')+
    ' · '+(x.correct?'Correct match':'Wrong match')+' · Original rule '+verb('Guard')+' · Trained similarity rule '+verb('Joint4');
  $('#old').textContent=x.chosen;$('#context').textContent=x.context;$('#new').textContent=x.continuation;
  $('#gain').textContent='Effect of opening this passage · '+delta(x.gain)+' per subword.';
}
$('#search').onchange=draw;$('#policy').onchange=draw;
$('#example').onchange=example;
$('#next').onclick=()=>{$('#example').selectedIndex=($('#example').selectedIndex+1)%D.samples.length;example()};
example();draw();
