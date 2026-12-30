const fill=(node,values)=>Object.entries(values).forEach(([k,v])=>node.add(new Option(v,k)));
fill($('#source'),D.names);
fill($('#example'),D.examples.map(e=>e.title));
const bits=(v,digits=3)=>Math.abs(v).toFixed(digits)+' bits '+(v>=0?'saved':'lost');
const signed=v=>(v>=0?'+':'−')+Math.abs(v).toFixed(5);
const rate=p=>(100*p).toPrecision(3)+'%';
function trace(row,view,rule){
  let w=view.accept?1:0;
  if(rule==='Soft')w=w ? .75 : .0625;
  if(rule==='Half')w*=.5;
  const weights=[w],gain=[];
  let total=0;
  row.short.forEach((x,i)=>{
    const ratio=2**(x-view.bits[i]),q=(1-w)+w*ratio;
    total+=Math.log2(q);
    if(rule==='Soft')w=w*ratio/q;
    weights.push(w);gain.push(total);
  });
  return {weights,gain};
}
function plot(w,n){
  const x=i=>3+614*i/32,y=v=>130-120*v;
  const svg=$('#weightPlot');
  svg.replaceChildren();
  const add=(name,attrs)=>{
    const e=document.createElementNS('http://www.w3.org/2000/svg',name);
    Object.entries(attrs).forEach(([k,v])=>e.setAttribute(k,v));svg.append(e);
  };
  for(const v of [0,.25,.5,.75,1])
    add('line',{x1:0,x2:620,y1:y(v),y2:y(v),stroke:v===.5?'#94a7a4':'#d6e3df'});
  for(const [a,b,c] of [[0,n-1,'#006956'],[n-1,n,'#b96300'],[n,32,'#99b7ae']])
    if(b>a)add('polyline',{points:w.slice(a,b+1).map((v,i)=>x(i+a)+','+y(v)).join(' '),fill:'none',stroke:c,'stroke-width':3});
  add('line',{x1:x(n-1),x2:x(n-1),y1:0,y2:140,stroke:'#b96300','stroke-dasharray':'4 4'});
  add('circle',{cx:x(n-1),cy:y(w[n-1]),r:4,fill:'#006956'});
}
function render(){
  const name=$('#source').value,rule=$('#rule').value,which=$('#bank').value;
  const example=D.examples[+$('#example').value],row=example[which],view=row[name];
  const [yes,no]=D.metrics[name+rule],n=+$('#move').value,i=n-1;
  for(const [sel,v] of [['#yes',yes],['#no',no]]){
    $(sel).textContent=bits(v,5);$(sel).classList.toggle('low',v<0);
  }
  $('#actual').textContent=example.actual;
  $('#picked').textContent=(view.right?'Correct record':'Different record')+' · Original decision '+(view.accept?'accepted':'declined');
  $('#recent').textContent=example.text;
  $('#memory').textContent=view.text;
  $('#step').textContent='Subword '+n+' of 32';
  $('#number').textContent=n;
  $('#word').textContent=example.next[i];
  $('#past').textContent=example.next.slice(0,i).join('');
  $('#future').textContent=example.next.slice(n).join('');
  const {weights,gain}=trace(row,view,rule);
  plot(weights,n);
  $('#before').textContent=pct(weights[i]);
  $('#after').textContent=pct(weights[n]);
  $('#gain').textContent=bits(gain[i]);
  const a=2**-row.short[i],b=2**-view.bits[i],p=(1-weights[i])*a+weights[i]*b;
  $('#chances').textContent='The recent text gave this answer '+rate(a)+' probability. Adding the passage gave it '+rate(b)+'. The selected rule gave it '+rate(p)+'.';
  $('#explain').textContent=rule==='Soft'?'Start at 75% after acceptance or 6.25% after rejection. After revealing the answer, multiply each weight by its probability for that answer. Make the two weights sum to one again.':
    rule==='Hard'?'The original decision uses only the winning passage view after acceptance and recent text alone after rejection.':'Accepted passages receive half the weight. Rejected passages remain closed.';
  $('#comparison').textContent='Bits saved per new subword on the full panel with the true passage '+(which==='present'?'available.':'missing.')+' Negative values mean higher cost.';
  const table=$('#grid tbody');table.replaceChildren();
  Object.entries(D.names).forEach(([key,label])=>{
    const tr=elt('tr');tr.append(elt('td',label));
    for(const r of ['Hard','Half','Soft']){
      const v=D.metrics[key+r][+(which==='missing')],td=elt('td',signed(v));
      if(v<0)td.classList.add('low');
      if(r===rule&&key===name)td.classList.add('selected');
      tr.append(td);
    }
    table.append(tr);
  });
}
document.querySelectorAll('select,input').forEach(e=>e.addEventListener('input',render));
$('#weightPlot').addEventListener('click',e=>{
  const b=e.currentTarget.getBoundingClientRect();
  $('#move').value=1+Math.round(32*(e.clientX-b.left)/b.width);render();
});
render();
