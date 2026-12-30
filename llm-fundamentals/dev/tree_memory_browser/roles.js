const tests=['Gave / received','Sold / bought','Lent / borrowed','Charged / paid','One name'];
const methods={
 Directed:['Directed','F378 compares two 32-value summaries. It learned which descriptions kept the people in the same roles.'],
 Displaced:['Displaced','The same training schedule exchanged the correct partners for half the synthetic events.'],
 F375:['First-symbol fit','F375 learned to match arbitrary first symbols. This tests whether that skill recovers roles.'],
 Content:['Content key','A frozen 128-value search key for a duplicated message. It received no role training.'],
 Raw:['Raw message','Direct similarity between two 512-value messages before a separate search network reads them.'],
 Initial:['Untrained','The same small network as Directed at initialization. The tree writer was already trained.'],
 LM:['Language model','F258 chooses the less surprising answer after the original sentence and “In other words,”. It sees the words directly.'],
 Mention:['First name','Keep the first person mentioned in the original sentence first. This rule ignores the verb.'],
 Preposition:['“From” rule','Take the second person after seeing “from” anywhere in the sentence. Otherwise take the first.'],
 Script:['Role script','Take the second person if the sentence contains “from” or “paid”. This hand-written rule covers every test here.']
};
const $model=$('#model'), $names=$('#names'), $item=$('#item');
const code=['A','B','tie'];
let test=0, bit=8, method='Directed';
function panel(t){return t===4?'One':t===3?'Charge':'Two'}
function lookup(t,b,n,o){
  const key=panel(t), group=(key==='Two'?t*32:0)+o*8+n;
  return {key,i:key==='One'?group*8+(b&7):group*32+b};
}
function story(key,i,m){
  const d=D.panels[key], [q,a,b,y]=d.trials[i], pick=d.picks[m][i], other=d.picks[m][i^1];
  return {q:d.text[q],answers:[d.text[a],d.text[b]],y,pick,other,
          wins:Number(pick===y)+Number(other===(1-y))};
}
const slices=[['One',false],['Two',false],['Two',true],['Charge',false],['Charge',true]];
function tally(key,inv,m){
  const p=D.panels[key], v=p.picks[m];
  if(!v)return null;
  let hit=0, both=0, n=0;
  for(let i=0;i<v.length;i+=2){
    if(key!=='One'&&Boolean((i>>3^i>>4)&1)!==inv)continue;
    const y=p.trials[i][3];
    const a=v[i]===2?.5:Number(v[i]===y), b=v[i+1]===2?.5:Number(v[i+1]===1-y);
    hit+=a+b; both+=Number(a+b===2); n+=2;
  }
  return {hit,both,n};
}
const totals=Object.fromEntries(Object.keys(methods).map(m=>[m,slices.map(([k,v])=>tally(k,v,m))]));
function rate(v,strict){return v?strict?2*v.both/v.n:v.hit/v.n:null}
function count(v,strict=false){return (strict?v.both:v.hit).toLocaleString('en-US')+' / '+(strict?v.n/2:v.n).toLocaleString('en-US')}
function appendWords(box,sentence,pair){
  box.replaceChildren();
  for(const token of sentence.split(/(\s+)/)){
    box.append(pair.includes(token)?elt('span',token,'role'):document.createTextNode(token));
  }
}
function storyLabels(key,i,pair){
  const object=D.objects[+$item.value], who=pair[i&1], target=pair[1-(i&1)];
  $('#route').textContent=key==='One'?who+' carries the '+object+' to school.':
    'The '+object+' goes from '+who+' to '+target+'.'+(key==='Charge'?' Assume one completed sale.':'');
  $('#prompt').textContent=key==='One'?'Which sentence names the same person?':'Which sentence describes the same event?';
  $('#swap').textContent=key==='One'?'Switch person':'Swap actors';
  $('#frame').hidden=$('#flip').hidden=key==='One';
  $('#record').textContent='Saved choice '+(i+1)+' of '+D.panels[key].trials.length.toLocaleString('en-US')+
    ' in '+({One:'the one-person test',Two:'the three verb pairs',Charge:'the sale test'})[key]+
    '. Each sentence has eight subwords. The answers keep their order when the people switch.';
}
function choose(t,b,n,o,m,scroll=false,storeLink=true){
  test=t; bit=b; method=m; $names.value=n; $item.value=o;
  $('#qp').checked=!!(b&4); $('#rp').checked=!!(b&2);
  const {key,i}=lookup(t,b,n,o);
  if(!D.panels[key].picks[method])method='Directed';
  [...$('#mode').children].forEach((node,j)=>node.setAttribute('aria-pressed',String(j===t)));
  const lm=$model.querySelector('option[value="LM"]');
  lm.disabled=key==='Charge';
  lm.textContent=lm.disabled?'Language model · no result':methods.LM[0];
  $model.value=method;
  $('#method').textContent=methods[method][1];
  const s=story(key,i,method), names=D.names[n];
  appendWords($('#query'),s.q,names);
  storyLabels(key,i,names);
  $('#answers').replaceChildren();
  for(let slot=0;slot<2;slot++){
    const yes=slot===s.y, box=elt('div',null,'option'+(yes?' good':''));
    const status=elt('span',null,'tag');
    status.append(elt('span',code[slot],'key'),yes?'Same event':key==='One'?'Other person':'Roles swapped');
    const quote=elt('blockquote');
    appendWords(quote,s.answers[slot],names);
    box.append(status,quote,elt('div',slot===s.pick?methods[method][0]+' chose '+code[slot]:'',
                              'chosen '+(yes?'won':'lost')));
    $('#answers').append(box);
  }
  const message=s.pick===2?'The scores are tied.':s.pick===s.y?'Correct.':'Missed.';
  const reason=key==='One'?'Match the name.':((b>>3^b>>4)&1)?
    'The verb changes, so the two names must switch places.':'The same verb keeps the names in the same order.';
  $('#reaction').textContent=message+' '+reason;
  $('#pair').textContent='After switching the original '+(key==='One'?'person':'actors')+
    ', the same method gives '+(s.other===2?'a tie':code[s.other])+'. It gets '+s.wins+' of 2 right.';
  table();
  const hash='#panel='+key+'&case='+(i+1)+'&method='+method;
  if(storeLink&&location.hash!==hash&&location.protocol!=='about:')history.replaceState(null,'',hash);
  if(scroll)$('#given').scrollIntoView({block:'start'});
}
function update(m=method,scroll=false){choose(test,bit,+$names.value,+$item.value,m,scroll)}
function table(){
  const strict=$('#measure').value==='strict';
  const inverse=(bit>>3^bit>>4)&1, column=test===4?0:(test===3?3:1)+inverse;
  const body=$('#bench tbody');
  body.replaceChildren();
  for(const [m,[name]] of Object.entries(methods)){
    const row=elt('tr',null,m===method?'chosenLine':'');
    const button=elt('button',name), cell=elt('td');
    button.onclick=()=>{
      if(m==='LM'&&test===3)test=0;
      update(m,true);
    };
    cell.append(button); row.append(cell);
    totals[m].forEach((v,j)=>{
      const td=elt('td',v?pct(rate(v,strict)):'—',m===method&&column===j?'on':'');
      if(v)td.title=count(v,strict);
      row.append(td);
    });
    body.append(row);
  }
  const subset=totals[method][column], verb=strict?' pairs with both answers correct.':' correct choices.';
  $('#sample').textContent='Highlighted cell · '+methods[method][0]+' · '+count(subset,strict)+verb+
    (test===3?' Selecting the language model opens its gift test.':'');
  $('#strictText').textContent=strict?
    'Both queries use the same alternatives. A pair only counts if the method changes its answer and gets both right.':
    'Each choice earns one point for a match and half for a tie. Switching the actors keeps both options fixed and changes which is correct.';
  const seq=totals[method].slice(2).filter((x,j)=>j!==1&&x);
  $('#example').disabled=!seq.some(x=>x.both>0);
  $('#example').textContent=$('#example').disabled?'No reversal pair solved':'Show a reversal pair solved';
}
function search(){
  const trials=[];
  for(const t of [0,1,2,3]){
    const key=panel(t);
    if(!D.panels[key].picks[method])continue;
    for(let o=0;o<4;o++)for(let n=0;n<8;n++)for(let b=8;b<24;b+=2){
      const i=lookup(t,b,n,o).i;
      if(story(key,i,method).wins===2)trials.push([t,b,n,o]);
    }
  }
  if(!trials.length)return;
  const current=trials.findIndex(([t,b,n,o])=>test===t&&(bit&30)===b&&+$names.value===n&&+$item.value===o);
  const own=trials.find(a=>a[0]===test);
  const next=current<0?(own||trials[0]):trials[(current+1)%trials.length];
  choose(...next,method,true);
}
function growth(){
  const groups=[
    ['New symbols','Familiar patterns · both orders',2048,D.pilot.Directed,D.pilot.Displaced],
    ['New wording','Gave, sold, lent · opposite verbs',1536,totals.Directed[2].hit,totals.Displaced[2].hit],
    ['Same “for”','Charged, paid · opposite verbs',512,totals.Directed[4].hit,totals.Displaced[4].hit]];
  for(const [title,note,n,d,c] of groups){
    const box=elt('div',null,'block'), plot=elt('div',null,'plot');
    box.append(elt('h3',title),elt('p',note,'sub'),plot);
    for(const [name,value] of [['Directed',d],['Displaced',c]]){
      const line=elt('div',null,'line'), bar=elt('div',null,'bar');
      const fill=elt('div',null,name==='Directed'?'trained':'');
      line.append(elt('span',name),elt('b',(value/n*100).toFixed(2)+'%'));
      fill.style.width=(value/n*100)+'%'; bar.append(fill);plot.append(line,bar);
    }
    const gap=100*(d-c)/n;
    box.append(elt('div',(gap>=0?'+':'−')+Math.abs(gap).toFixed(2)+' points','gain '+(gap>=0?'won':'lost')));
    box.append(elt('small',d.toLocaleString('en-US')+' vs '+c.toLocaleString('en-US')+' of '+n.toLocaleString('en-US')));
    $('#growth').append(box);
  }
}
for(const [i,title] of tests.entries()){
  const button=elt('button',title);
  button.onclick=()=>{test=i; update()};
  $('#mode').append(button);
}
for(const [key,[name]] of Object.entries(methods))$model.add(new Option(name,key));
D.names.forEach((x,i)=>$names.add(new Option(x.join(' / '),i)));
D.objects.forEach((x,i)=>$item.add(new Option(x,i)));
$model.onchange=()=>update($model.value);
$names.onchange=$item.onchange=()=>update();
for(const [selector,val] of [['#swap',1],['#flip',8],['#frame',16]]){
  $(selector).onclick=()=>{bit^=val; update()};
}
for(const [selector,val] of [['#qp',4],['#rp',2]]){
  $(selector).onchange=()=>{bit^=val; update()};
}
$('#again').onclick=()=>choose(0,8,0,0,'Directed');
$('#measure').onchange=table;
$('#example').onclick=search;
$('#recognition').textContent=count(totals.Directed[0]);
function openCase(){
  const params=new URLSearchParams(location.hash.slice(1));
  const key=params.get('panel'), i=Number(params.get('case'))-1, m=params.get('method');
  if(!Object.hasOwn(D.panels,key)||!Number.isInteger(i)||i<0||i>=D.panels[key].trials.length){
    choose(0,8,0,0,'Directed');
    return;
  }
  const step=key==='One'?8:32, group=Math.floor(i/step);
  const t=key==='One'?4:key==='Charge'?3:Math.floor(group/32);
  choose(t,i%step,group%8,Math.floor(group/8)%4,Object.hasOwn(methods,m)?m:'Directed');
}
growth();
openCase();
window.addEventListener('hashchange',openCase);
