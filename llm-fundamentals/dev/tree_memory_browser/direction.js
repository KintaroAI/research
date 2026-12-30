const menu=$('#model'),row=$('#row'),part=$('#piece'),N=D.cases.length;
let i=0,s=0,ask=0;
for(const k of Object.keys(D.models))menu.add(new Option(k,k));
const scores=(j,p)=>D.models[menu.value].scores[j][p];
const pick=a=>Number(a[1]>a[0]);
function draw(){
  const q=scores(i,s),winners=q.map(pick),choice=winners[ask],changed=winners[0]!==winners[1];
  row.value=i+1;part.value=s;
  $('#location').textContent='Retained passage '+(i+1)+' of '+N+' · original row '+D.source[i];
  $('#visible').textContent=D.cases[i][1+s];
  $('#backward').setAttribute('aria-pressed',ask===0);
  $('#forward').setAttribute('aria-pressed',ask===1);
  $('#pieces').replaceChildren();
  ['Previous','Next'].forEach((label,k)=>{
    let j=s+2*k,x=elt('div',null,'block'+(choice===k?' focus':''));
    x.append(elt('small','ABCD'[j]+' · '+label+(k===ask?' · Requested':'')),
       elt('blockquote',D.cases[i][j]),elt('p',(k===choice?'Selected · ':'')+q[ask][k].toFixed(6)));
    $('#pieces').append(x);
  });
  $('#result').textContent=(choice===ask?'Correct. ':'Incorrect. ')+(changed?
    'The model changes its choice when you reverse the request.':'The model selects the same passage both ways.');
  const yes=q[0][0]+q[1][1],no=q[0][1]+q[1][0];
  const correct=yes>no,labels=s===0?['A','C']:['B','D'];
  $('#joint').textContent=(correct?'Correct. ':'Incorrect. ')+labels[+!correct]+
    ' comes before the visible passage and '+labels[+correct]+' comes after, according to the joint score.';
  $('#explain').textContent='True order '+yes.toFixed(6)+' · Reversed order '+no.toFixed(6);
  const table=$('#stats tbody');table.replaceChildren();
  for(const [k,m] of Object.entries(D.models)){
    let tr=elt('tr',null,menu.value===k?'focus':'');
    tr.append(elt('td',k));
    for(const c of ['left','right','balanced','both','flips','paired'])tr.append(elt('td',pct(m.stats[c])));
    tr.append(elt('td',m.stats.displaced==null?'—':pct(m.stats.displaced)));
    table.append(tr);
  }
}
function find(test){
  for(let j=1;j<=N*2;j++){
    let k=(i*2+s+j)%(N*2),p=Math.floor(k/2);
    const z=scores(p,k%2);
    if(test(...z.map(pick),z)){i=p;s=k%2;draw();return}
  }
  $('#result').textContent='No such case for this model.';
}
$('#rescue').onclick=()=>find((a,b,z)=>a===b&&a!==ask&&z[0][0]+z[1][1]>z[0][1]+z[1][0]);
$('#findSame').onclick=()=>find((a,b)=>a===b);
$('#findBoth').onclick=()=>find((a,b)=>a===0&&b===1);
$('#findNeither').onclick=()=>find((a,b)=>a===1&&b===0);
$('#backward').onclick=()=>{ask=0;draw()};
$('#forward').onclick=()=>{ask=1;draw()};
$('#prev').onclick=()=>{i=(i+N-1)%N;draw()};
$('#next').onclick=()=>{i=(i+1)%N;draw()};
row.onchange=()=>{i=Math.min(N,Math.max(1,Math.round(+row.value)||1))-1;draw()};
part.onchange=()=>{s=+part.value;draw()};
menu.onchange=draw;
draw();
