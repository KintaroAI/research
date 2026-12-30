const palette=['#376299','#a53e65','#006654','#8051a3','#ab4e1b','#136e8c','#665323','#605b60'];
const fields={
 'Binary-Matched':'Active symbols · same contexts','Binary-Natural':'Active symbols · natural',
 'Context':'Hidden noun','ContextRaw':'Before symbol selection · hidden noun',
 'Continuous-Matched':'Continuous · same contexts','Continuous-Natural':'Continuous · natural',
 'Isolated':'Active symbols · noun alone','IsolatedRaw':'Continuous · noun alone',
 'Key-Matched':'Search key · same contexts','Message-Matched':'Stored message · same contexts',
 'Key-Natural':'Search key · natural','Message-Natural':'Stored message · natural',
 'Key-Context':'Search key · hidden noun','Message-Context':'Stored message · hidden noun',
 'Table':'Input embedding','Natural':'Natural text',
 'Binary-Split0':'Active symbols · even galleries','Binary-Split1':'Active symbols · odd galleries',
 'Continuous-Split0':'Continuous · even galleries','Continuous-Split1':'Continuous · odd galleries'
};
const lex=$('#writer'),kind=$('#variant'),noun=$('#noun'),depth=$('#depth'),view=$('#window');
let active=32+10,branches,nodes,m;
const category=i=>Math.floor(i/4)%8;
const text=i=>D.terms[i];
for(let t of D.terms.slice().sort())noun.add(new Option(t,D.terms.indexOf(t)));
D.categories.forEach((s,k)=>{
  const p=elt('span'),b=elt('b','● ');b.style.color=palette[k];p.append(b,s);$('#legend').append(p);
});
function svg(tag,attrs,body){
  let n=document.createElementNS('http://www.w3.org/2000/svg',tag);
  Object.entries(attrs).forEach(([k,v])=>n.setAttribute(k,v));
  if(body!==undefined)n.textContent=body;
  return n;
}
function tree(){
  let t=svg('svg',{viewBox:'0 0 490 1600','aria-label':'Noun groups'}),p=0;
  function place(i){
    let n=nodes[i];
    if(i<64){n.x=350;n.y=13+p++*25;return}
    place(n.a);place(n.b);
    n.x=12+(126-i)*5.15;n.y=(nodes[n.a].y+nodes[n.b].y)/2;
  }
  place(126);
  const chosen=nodes[branches[+depth.value]],inside=new Set(chosen.leaves);
  nodes.slice(64).forEach(n=>{
    let a=nodes[n.a],b=nodes[n.b],sel=n.leaves.every(i=>inside.has(i));
    t.append(svg('path',{d:'M'+a.x+' '+a.y+' H'+n.x+' V'+b.y+' H'+b.x,
      fill:'none',stroke:sel?'#007358':'#b2c1c5','stroke-width':sel?2.8:1.4}));
  });
  nodes.slice(0,64).forEach(n=>{
    let k=n.leaves[0],y=n.y,g=svg('g',{class:'node','data-k':k});
    g.append(svg('rect',{x:347,y:y-11,width:141,height:22,rx:4,
      fill:k===active?'#184544':inside.has(k)?'#ddf6e8':'transparent'}));
    g.append(svg('circle',{cx:359,cy:y,r:4.8,fill:palette[category(k)],stroke:'white'}));
    g.append(svg('text',{x:371,y:y+5.4,fill:k===active?'white':palette[category(k)],
      'font-size':16,'font-weight':k===active?700:500},text(k)));
    g.onclick=()=>select(k);t.append(g);
  });
  view.replaceChildren(t);
}
function update(){
  let node=nodes[branches[+depth.value]],n=node.leaves.length,cat=category(active),
      correct=node.leaves.filter(i=>category(i)===cat).length;
  $('#source').textContent=D.categories[cat]+' · '+(active<32?'Set 1':'Set 2');
  $('#focus').textContent=text(active);
  $('#nearest').textContent='Nearest in the other set · '+m.votes[active].map(text).join(', ');
  $('#details').textContent=correct+' of '+n+' in '+D.categories[cat].toLowerCase()+
    (n>1?' · average similarity at merge '+node.score.toFixed(3):'');
  const chips=$('#chips');chips.replaceChildren();
  node.leaves.forEach(i=>{
    let b=elt('button',text(i),i===active?'current':'');
    b.onclick=()=>select(i);chips.append(b);
  });
  $('#purity').textContent=pct(m.purity);$('#right').textContent=pct(m.hit);
  $('#null').textContent='Average purity with shuffled categories · '+pct(m.null);
  $('#shrink').disabled=+depth.value===0;$('#grow').disabled=depth.value===depth.max;
  tree();
}
function select(k){
  active=k;noun.value=k;
  branches=[m.order.indexOf(k)];
  nodes.slice(64).forEach((n,i)=>{if(n.leaves.includes(k))branches.push(i+64)});
  depth.max=branches.length-1;
  depth.value=branches.findLastIndex(i=>nodes[i].leaves.length<=6);
  if(+depth.value===0)depth.value=1;
  update();
  let y=nodes[branches[0]].y;
  view.scrollTop=y*view.firstChild.clientHeight/1600-view.clientHeight/2;
}
function loadTree(){
  const key=kind.value;
  m=D.models[lex.value+'-'+key];
  nodes=m.order.map(v=>({leaves:[v]}));
  m.merges.forEach(([a,b,score])=>nodes.push({a,b,score,leaves:[...nodes[a].leaves,...nodes[b].leaves]}));
  $('#description').textContent=key.includes('Context')?
    'Replace each marked word with “thing”. Average the remaining contexts over 24 passages per word.':
    key.endsWith('Natural')?'Average 24 real occurrences per noun, with the noun still visible.':
    key==='Table'?'Compare each word’s own input vector without any surrounding text.':
    key.startsWith('Isolated')?'Feed just one repeated word into the encoder.':
    key.includes('Split')?'Insert each word into the same 384 contexts and average the responses.':
    'Insert each word into the same 768 contexts and average the responses. These edits can sound unnatural.';
  select(active);
}
function variants(){
  const old=kind.value;kind.replaceChildren();
  for(const [key,name] of Object.entries(fields)){
    if(D.models[lex.value+'-'+key])kind.add(new Option(name,key));
  }
  if(D.models[lex.value+'-'+old])kind.value=old;
  loadTree();
}
lex.onchange=variants;kind.onchange=loadTree;noun.onchange=()=>select(+noun.value);
depth.oninput=update;$('#shrink').onclick=()=>{depth.stepDown();update()};
$('#grow').onclick=()=>{depth.stepUp();update()};
variants();
