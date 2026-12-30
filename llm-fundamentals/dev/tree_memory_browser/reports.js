for(const [field,values] of [['topic',D.map(x=>x.topic)],['state',D.map(x=>x.result)]])
 for(const value of [...new Set(values)].sort())$('#'+field).add(new Option(value,value));
let view='report';
function reading(row){
 $('#reading').hidden=!row;
 if(!row)return;
 $('#badge').textContent=row.id+' · '+row.topic+' · '+row.result;
 for(const k of ['plan','report'])$('#'+k).setAttribute('aria-pressed',k===view);
 $('#paper').innerHTML=row[view];
 for(const a of $('#paper').querySelectorAll('a.location')){
  a.removeAttribute('href');
  a.textContent+=' ('+a.title+')';
 }
 $('#paper').querySelectorAll('a[href^="#F"]').forEach(a=>{
   a.onclick=e=>{e.preventDefault();clearForm();pick(a.hash.slice(1));$('#reading').scrollIntoView()};
 });
 const code=elt('a','Source at '+row.tag);
 code.href=row.url;code.target='_blank';code.rel='noopener';
 const offline=elt('a','Download tagged sources');
 offline.href='sources.zip';offline.download='sources.zip';
 $('#where').replaceChildren(code,elt('span',' · '),offline,elt('div',row.commit),elt('div','Under ~/data/research/ · '+row.file),elt('div','SHA-256 · '+row.sha256));
}
function clearForm(){
 for(const id of ['find','state','topic'])$('#'+id).value='';
}
function pick(id){
 if(location.hash!=='#'+id)location.hash=id;
 view='report';draw(id);
}
function draw(id){
 const q=$('#find').value.toLowerCase().trim();
 const shown=D.filter(x=>(!$('#state').value||$('#state').value===x.result)&&
    (!$('#topic').value||$('#topic').value===x.topic)&&
    (!q||[x.id,x.title,x.summary,x.report,x.plan].join(' ').toLowerCase().includes(q)));
 const selected=shown.find(x=>x.id===id)||shown[0];
 $('#total').textContent=shown.length+' of '+D.length+' studies';
 const nav=$('#list'),scroll=nav.scrollTop;nav.replaceChildren();
 if(!shown.length)nav.append('No matching study.');
 for(const x of shown){
   const button=elt('button',x.title,x===selected?'picked':'');
   button.setAttribute('aria-pressed',x===selected);
   button.append(elt('span',x.result+' · '+x.topic));
   button.onclick=()=>pick(x.id);nav.append(button);
 }
 nav.scrollTop=scroll;
 reading(selected);
 for(const k of ['plan','report'])$('#'+k).onclick=()=>{view=k;reading(selected)};
}
for(const id of ['find','topic','state'])$('#'+id).oninput=()=>draw(location.hash.slice(1));
$('#reset').onclick=()=>{clearForm();draw(location.hash.slice(1))};
window.onhashchange=()=>{view='report';draw(location.hash.slice(1))};
draw(location.hash.slice(1));
