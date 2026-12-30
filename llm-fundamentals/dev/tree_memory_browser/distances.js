const labels={Split:'Local',Near:'More adjacent practice',Blend:'Half adjacent, half separated',
 Far:'Separated practice',Stage:'Stage',Link:'Link'};
const frac=x=>(100*x).toFixed(2)+'%';
function bar(text,n,shade,parent){
  const box=elt('div'),label=elt('div',text+' · '+frac(n)),v=elt('div');
  v.style.cssText='height:14px;width:'+pct(n)+';background:'+shade+';border-radius:4px';
  box.style.cssText='margin-bottom:.6rem';
  box.append(label,v);parent.append(box);
}
function redraw(){
  const j=$('#placement').selectedIndex,k=$('#score').selectedIndex;
  $('#bars').replaceChildren();$('#track').replaceChildren();
  for(let i=0;i<4;i++){
    const q=elt('div',String.fromCharCode(65+i));
    q.style.cssText='background:#dcf1ec;color:#12584b;text-align:center;border-radius:4px;padding:8px 0;flex:16';
    $('#track').append(q);
    if(i<3&&j>0){
      const gap=elt('div',j===4?'…':[0,8,16,32][j]+'');
      gap.style.cssText='border:1px dashed #c1aaa1;color:#844425;text-align:center;flex:'+([0,8,16,32,12][j]);
      $('#track').append(gap);
    }
  }
  $('#meaning').textContent=(j===4?'6,291 sets of sentence openings. Gaps vary.':'8,192 stories. Each outlined gap shows missing subwords.')+
    ' Chance on this measure is '+(k?'25%':'4.17%')+'.';
  for(const [id,t] of Object.entries(labels))bar(t,D.ref[id][j][k],
    ['Stage','Link'].includes(id)?'#315fad':'#00725f',$('#bars'));
}
function slide(threshold){
  let total=0,distance=0;
  $('#value').textContent=threshold.toFixed(4);
  $('tbody').replaceChildren();
  for(const [name,[h,a,b]] of Object.entries(D.tasks)){
    const n=h.length,near=name==='Contiguous';
    let used=0,hit=0;
    for(let j=0;j<n;j++){
      const select=h[j]>=threshold;
      if(select)used++;
      hit+=select?a[j]:b[j];
    }
    total+=hit/n/2;
    distance+=(near?used:n-used)/n/2;
    const tr=elt('tr'),mean=arr=>arr.reduce((x,y)=>x+y,0)/n;
    for(const t of [near?'Touching':'16 missing',frac(used/n),frac(hit/n),frac(mean(a)),frac(mean(b))])
      tr.append(elt('td',t));
    $('tbody').append(tr);
  }
  $('#cards').replaceChildren();
  for(const [s,x] of [['Correct orders',total],['Correct layouts',distance]]){
    const box=elt('div');box.append(elt('div',s),elt('p',frac(x),'big'));$('#cards').append(box);
  }
}
const limits=Object.values(D.tasks).flatMap(task=>task[0]);
$('#limit').min=Math.floor(10*Math.min(...limits))/10-.1;
$('#limit').max=Math.ceil(10*Math.max(...limits))/10+.1;
$('#placement').onchange=$('#score').onchange=redraw;
$('#limit').oninput=e=>slide(Number(e.target.value));
$('#reset').onclick=()=>{$('#limit').value=D.threshold;slide(D.threshold)};
redraw();$('#reset').click();
