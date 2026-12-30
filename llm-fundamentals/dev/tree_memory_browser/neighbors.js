let story=0;
const names={Adjacent:'16 shared symbols · 18 bytes',Fit:'Dictionary vectors · 48 bytes'};
const byGroup=w=>Math.floor(w/4);
const item=w=>D.words[w];
const group=w=>D.groups[byGroup(w)];
for(let k=0;k<8;++k){
  const g=elt('optgroup');g.label=D.groups[k];
  for(let j=k*4;j<k*4+4;++j)g.append(new Option(item(j),j));
  $('#word').append(g);
}
function choose(w,flip=false){
  $('#word').value=w;
  if(flip)$('#pos').value=1-Number($('#pos').value);
  story=0;show();
}
for(const w of ['princess','lion','river','leg','tree','apple','doll']){
  const b=elt('button',w);b.onclick=()=>choose(D.words.indexOf(w));$('#shortcuts').append(b);
}
function badge(word,query){
  const same=byGroup(word)===byGroup(query);
  return elt('span',(same?'✓ ':'')+group(word),same?'ok':'tag');
}
function quote(i,edit){
  const [w,,left,right]=D.rows[i],x=elt('blockquote');
  x.append('…'+left,elt('mark',edit?'thing':item(w)),right+'…');return x;
}
function chips(items,same=false){
  const root=elt('div',null,same?'same chips':'chips');
  for(let v of items)root.append(elt('code',v));return root;
}
function show(){
  const word=+$('#word').value, pos=+$('#pos').value, edit=+$('#edit').checked, key=$('#method').value;
  const matches=D.rows.map((r,i)=>[r,i]).filter(([[w,p]])=>w===word&&p===pos);
  const i=matches[story][1];
  $('#title').textContent='Closest to “'+item(word)+'” across stories';
  $('#averages').replaceChildren();
  for(let k in names){
    const block=elt('section',null,'block'),m=D.methods[k],s=m.links[edit][pos][word];
    const top=s.map((_,j)=>j).filter(j=>j!==word).sort((a,b)=>s[b]-s[a]).slice(0,3);
    block.append(elt('h3',names[k]),elt('p','All 32 words, both directions · '+pct(m.combined[edit])+' related in the nearest three','sub'));
    for(let j of top){
      const line=elt('div',null,'rank'),div=elt('div'),b=elt('button',item(j));b.onclick=()=>choose(j,true);
      div.append(b,elt('span',s[j].toFixed(3)+' cosine','sub'));line.append(div,badge(j,word));block.append(line);
    }
    $('#averages').append(block);
  }
  $('#where').textContent='Story '+(story+1)+' of 12';
  const [hits,scores,prec,tied]=D.methods[key].stories[edit][i],box=$('#sample');
  box.replaceChildren(elt('b',item(word)+' · '+group(word)),quote(i,edit));
  if(key==='Adjacent')box.append(elt('small','Active symbol IDs'),chips(D.codes[edit][i]));
  box.append(elt('span',pct(prec),'big'),elt('span',' related among the nearest ten in this example'));
  box.append(elt('p',pct(D.methods[key].pooled[edit])+' across 768 queries · 9.7% expected by chance','sub'));
  if(tied)box.append(elt('p','Another '+tied+' tied at the cutoff. The score divides credit across all ties.','sub'));
  $('#hits').replaceChildren();
  hits.forEach((h,j)=>{
    const tile=elt('article'),w=D.rows[h][0];
    tile.append(elt('b',(j+1)+'. '+item(w)+'  '),badge(w,word),quote(h,edit));
    if(key==='Adjacent'){
      const common=D.codes[edit][i].filter(u=>D.codes[edit][h].includes(u));
      tile.append(elt('small',common.length+' shared symbol IDs'),chips(common,true));
    }else tile.append(elt('small','Cosine similarity '+scores[j].toFixed(3)));
    $('#hits').append(tile);
  });
}
for(let k of ['#word','#pos'])$(k).onchange=()=>{story=0;show()};
$('#method').onchange=$('#edit').onchange=show;
$('#next').onclick=()=>{story=(story+1)%12;show()};
$('#back').onclick=()=>{story=(story+11)%12;show()};
choose(D.words.indexOf('princess'));
