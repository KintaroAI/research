const F=D.transfer, S=D.scale, writers=['Copy','Sibling','Split'], scales=['Start','Child','Both','Parent'];
const samples=['Contiguous','Gap'], ids=['transfer','scale'];
const routes={
  Direct:'Predict directly from one summary per 32 subwords.',
  Original:'Keep the original 16-subword halves. Link the last half of one piece to the first half of another.',
  Reopen:'Recover the two child messages from the parent and link their boundaries.',
  Reencode:'Decode the words first, then write both halves again before linking them.',
  Displaced:'Use boundary forecasts from another story against this story’s original halves.'
};
const distances={Contiguous:'Touching',Gap8:'Gap 8',Gap:'Gap 16',Gap32:'Gap 32',Sentence:'Sentence starts'};
const rationale={
  Start:'before extra training',Child:'predict at 16',Both:'half weight each',Parent:'predict at 32',
  Copy:'restore text',Sibling:'add hidden neighbor',Split:'add direction and matching',Random:'shuffled labels'
};
const decimal=v=>(v*100).toFixed(2)+'%';
const num=v=>v.toLocaleString('en-US');
const delta=v=>(v<0?'−':v>0?'+':'')+(Math.abs(v)*100).toFixed(2);
const ci=t=>'['+t.ci95.map(delta).join(', ')+']';
const v=id=>$('#'+id).value;
const say=(id,s)=>{$('#'+id).textContent=s};
const show=(id,yes)=>{$('#'+id).hidden=!yes};
const cell=(tag,s,scope)=>{const x=elt(tag,s);if(scope)x.scope=scope;return x};
const TD=s=>cell('td',s);
const TH=s=>cell('th',s,'row');
const rating=(d,k='wins')=>d[k]/(d.n*(k==='wins'?1:3));
const count=(d,k='wins')=>num(d[k])+' / '+num(d.n*(k==='wins'?1:3));

let mode=location.hash==='#scale'?'scale':'transfer', at=0;

function sectionTable(parent,title,headers,rows){
  const box=elt('div',null,'scroll'), table=elt('table');
  box.tabIndex=0;box.setAttribute('aria-label',title);
  table.setAttribute('aria-label',title);
  const line=table.createTHead().insertRow();
  line.append(...headers.map(t=>cell('th',t,'col')));
  const body=table.createTBody();
  for(const [name,...values] of rows){
    const r=body.insertRow(); r.append(TH(name),...values.map(TD));
  }
  box.append(table);parent.append(elt('h3',title),box);
}
function bar(x,col){
  const box=TD(),stack=elt('div',null,'slot'),rail=elt('div',null,'rail');
  const fill=elt('div',null,'fill '+col),marker=elt('div',null,'marker');
  rail.setAttribute('aria-hidden','true');fill.style.width=(x*100)+'%';
  marker.style.left=(100/(v('metric')==='wins'?24:4))+'%';
  rail.append(fill,marker);stack.append(rail,elt('span',decimal(x)));box.append(stack);
  return box;
}
function draw(title,headers,rows,focus){
  const table=$('#plot'), primary=v('metric')==='wins';
  table.replaceChildren();
  table.setAttribute('aria-label',title+' · '+(primary?'Exact order':'Directed links correct'));
  table.createTHead().insertRow().append(...headers.map(h=>cell('th',h,'col')));
  const body=table.createTBody();
  for(const [name,left,right,last] of rows){
    const line=body.insertRow(), label=TH(name), end=TD(decimal(last));
    if(name===focus)line.className='featured';
    label.append(elt('small',rationale[name]));end.className='mainvalue';
    line.append(label,bar(rating(left,v('metric')),'a'),bar(rating(right,v('metric')),'b'),end);
  }
  const legend=$('#legend');
  legend.replaceChildren();
  for(const [style,label] of [['dot',headers[1]],['dot b',headers[2]],['pin','Chance '+decimal(1/(primary?24:4))]]){
    const x=elt('span');x.append(elt('i',null,style),label);legend.append(x);
  }
  legend.append(elt('span','Bars run from 0 to 100%.','shade'));
}
function card(title,effect,detail){
  const node=elt('div',null,'block');
  node.append(elt('h3',title),elt('div',delta(effect.mean)+' points','big'+(effect.mean<0?' loss':'')),
    elt('small','Paired 95% interval '+ci(effect)),elt('p',detail,'sub'));
  $('#compare').append(node);
}
function setup(modeName,title,words,steps,desc){
  say('tag',modeName);say('heading',title);say('intro',words);say('caption',desc);
  const wire=$('#wire');
  wire.replaceChildren();
  for(const [text,style] of steps){
    if(wire.children.length)wire.append(' → ');
    wire.append(elt('span',text,style));
  }
  for(const key of ['compare','training','counts','outcome'])$('#'+key).replaceChildren();
}
function details(...paragraphs){$('#training').append(...paragraphs.map(t=>elt('p',t)))}
function describe(text,highlight){
  $('#outcome').append(elt('b',highlight+' '),text);
}
function transferStudy(){
  const main=v('bank')==='Main', joint=v('reader')==='Joint', exact=v('metric')==='wins';
  const prefix=main?'':'Old', arm=v('reader'), report=F.summary[v('bank')], near=F.panels[prefix+'Contiguous'].scores;
  const far=F.panels[prefix+'Gap'].scores, metric=v('metric'), n=near.CopyJoint.n;
  const label=x=>x==='Random'?'SplitRandom':x+arm;
  const avg=x=>.5*(rating(near[label(x)],metric)+rating(far[label(x)],metric));
  setup('F388 · '+(main?'Primary comparison':'Secondary check'),
    'Can a new reader use the skill?',
    'All three writers learned to copy. Two also practiced predicting hidden neighbors. We froze each writer and trained a new reader on its messages. Each piece has 16 subwords.',
    [['16 subwords',''],['Message','output'],['New reader','blind']],
    'The new reader gets the messages alone. The original prediction heads stay out of the test.');
  const names=joint?[...writers,'Random']:writers;
  const plotted=names.map(k=>[k,near[label(k)],far[label(k)],avg(k)]);
  draw('Reader transfer',['Writer','Touching','Gap 16','Mean'],plotted,'Split');
  say('chartCaption',num(n)+' stories, each tested twice. Gap 16 omits 16 subwords between every two pieces. '+
    (exact?'All four pieces must be in their original order.':'Each correct directed link earns one of three points.')+
    ' The mean gives both placements equal weight.'+(joint?' Random uses Split messages with shuffled order labels.':''));
  const e=report.effects;
  if(joint&&exact){
    const pure=e['SiblingJoint-CopyJoint'], full=e['SplitJoint-CopyJoint'];
    describe('Sibling gained '+delta(rating(near.SiblingJoint)-rating(near.CopyJoint)).slice(1)+
      ' points over Copy on touching pieces and '+delta(pure.gap.mean).slice(1)+' with gaps. Split recognized the spacing '+
      decimal(report.distance)+' of the time, yet recovered only '+decimal(rating(far.SplitJoint))+
      ' of interrupted orders. The target was 15%.','Predicting a hidden neighbor mainly helped when pieces touched.');
    card('Sibling vs Copy · mean',pure.mean,'Hidden prediction alone. Gap change '+delta(pure.gap.mean)+' points '+ci(pure.gap)+'.');
    card('Split vs Copy · mean',full.mean,'With direction and matching. Gap change '+delta(full.gap.mean)+' points '+ci(full.gap)+'.');
  }else if(exact){
    describe('This reader learns the 24 orders directly. Adding distance labels and a second output changes the Split mean by '+
      delta(e['SplitJoint-SplitOne'].mean.mean)+' points.','Order-only training.');
    card('Split vs Copy · mean',e['SplitOne-CopyOne'].mean,'Both use order alone.');
    card('Split vs Copy · gap 16',e['SplitOne-CopyOne'].gap,'Just the interrupted versions.');
  }else{
    describe('Split changes correct links by '+delta(avg('Split')-avg('Copy'))+
      ' percentage points on average versus Copy. The planned decisions use exact orders.','Partial credit.');
  }
  const change=joint?'The joint reader scores 48 combinations of order and distance. It adds the probability of each order across distances.':
    'This reader scores the 24 possible orders. It gets no distance label during training.';
  say('decision',(joint&&exact?'Both writer comparisons passed. ':'')+change+
    ' The test gives neither reader the spacing. '+(main?'':'These 8,192 stories also appear in the two-level study.'));
  details(
    'A writer turns each fragment into a message independently. During copying practice the model restores a passage with eight randomly changed subwords. All writers began from the same tree and used the same reconstruction inputs for 8,192 updates.',
    'Each 16-subword message occupies 1,024 bytes. The same 16 IDs would take 28 bytes packed at 14 bits each. Recovering text and producing a useful representation are separate tests.',
    'Sibling also predicts the representation of a hidden 16-subword neighbor. A slowly updated teacher sees just that hidden piece. Split uses separate forecasts for previous and next, compares directions and learns which fragments are neighbors.',
    'New readers learn from the order of 262,144 windows in four passes. Each batch mixes touching pieces with gaps of 16. Joint also learns the gap label and adds 33,924 parameters. Random keeps the true distance label and changes the target order at random.',
    'The primary comparison uses 3,840 open stories. The 8,192-story check uses different passage lengths and selection rules. It can change the available clues near a story’s ending.'
  );
  const info=$('#counts'), tally=plotted.map(([k,l,r])=>[k,count(l,metric),count(r,metric),decimal(avg(k))]);
  sectionTable(info,exact?'Complete orders':'Correct links',['Writer','Touching','Gap 16','Mean'],tally);
  if(joint){
    const detection=names.map(k=>{
      const a=near[label(k)], b=far[label(k)];
      return [k,decimal(1-a.far/a.n),decimal(b.far/b.n),decimal(.5*(1-a.far/a.n+b.far/b.n))];
    });
    sectionTable(info,'Recognizing distance',['Writer','Touching','Gap 16','Mean'],detection);
    info.append(elt('p','Distance accuracy compares the two predictions after summing over all orders. The separate deployment check for Split '+(report.deployed?'passed':'missed a target')+
      '. It requires at least 50% exact on touching pieces, 15% exact on gap 16 and 80% correct distance.'));
  }
  const contrasts=[['SiblingJoint-CopyJoint','Sibling vs Copy · joint'],['SplitJoint-CopyJoint','Split vs Copy · joint'],
    ['SplitJoint-SplitRandom','Split vs random labels'],['SplitOne-CopyOne','Split vs Copy · order alone'],
    ...writers.map(k=>[k+'Joint-'+k+'One',k+' · joint vs order alone'])];
  sectionTable(info,'Exact order differences in percentage points',['Comparison','Mean','95% interval','Gap 16','95% interval'],
    contrasts.map(([k,t])=>[t,delta(e[k].mean.mean),ci(e[k].mean),delta(e[k].gap.mean),ci(e[k].gap)]));
  info.append(elt('p','The planned comparison uses the joint reader. A writer must gain five points over Copy on average, with a positive lower bound. Its gap loss may reach two points, with a lower bound above −2. Split must also beat random labels by ten points, with a positive lower bound.'));
  if(main){
    sectionTable(info,'What the frozen writer could recover',['Writer','Touching pieces','Gap 16 pieces'],
      writers.map(k=>[k,...samples.map(p=>{const d=F.read[k][p];return num(Math.round(d.exact*d.count))+' / '+num(d.count)})]));
    info.append(elt('p','Each count requires all 16 subwords. These exact copies check the input path. Ordering uses the messages directly.'));
    const baselines=[['New reader · Split joint',decimal(rating(near.SplitJoint)),decimal(rating(far.SplitJoint)),decimal(report.means.SplitJoint)]];
    for(const [k,label] of [['Split','Original forecasts'],['Link','Trained only for gaps'],['Switch','Switch readers'],['Blend','Blend scores'],['Flag','True spacing supplied']]){
      baselines.push([label,...F.bench[k].map(decimal)]);
    }
    sectionTable(info,'Earlier F384 readers on the same stories',['Reader','Touching','Gap 16','Mean'],baselines);
    info.append(elt('p','The F384 switch selects between the original local forecasts and a reader trained only on gaps. The blend combines their scores. Supplying true spacing gives the local reader the touching pieces and the other reader the gaps.'));
    sectionTable(info,'Exact order at other spacings',['Writer','Gap 8','Gap 32','Sentence starts'],
      names.map(k=>[k,...['Gap8','Gap32','Sentence'].map(p=>decimal(rating(F.panels[p].scores[label(k)])))]));
    info.append(elt('p','Sentence starts use '+num(F.panels.Sentence.scores.SplitJoint.n)+' stories with four suitable openings. The gap size varies.','sub'));
  }
}
function scaleStudy(){
  const key=v('space'), route=v('route'), metric=v('metric'), exact=metric==='wins', adjacent=key==='Contiguous';
  const forecast=(size,k)=>S.panels[size+key].scores[k][size==='Short'?'Direct':route];
  setup('F373 · Same forecasts at two sizes','Can one model use both levels?',
    'Start from the Split model, already trained to copy and predict. Continue copying in every run. Vary the size of the hidden piece the model practices predicting.',
    [['16 + 16',''],['32','output'],['Forecast','blind']],
    'Two short messages merge into one parent. The direct test predicts from that parent without reopening it.');
  const plotted=scales.map(k=>[k,forecast('Short',k),forecast('Long',k),forecast('Long',k).pieceCount/(4*forecast('Long',k).n)]);
  draw('Two levels',['Training','16 subwords','32 subwords','32 copied'],plotted,'Both');
  say('chartCaption','Same 8,192 stories, four pieces per story. '+(adjacent?'The pieces touch. ':'Each pair is separated by 16 omitted subwords. ')+
    (exact?'Score all four pieces as a unit. ':'Count correct links out of three. ')+
    '“32 copied” counts 32-subword pieces decoded perfectly from the parent. It checks the stored message.');
  const changes=S.checks.Both.contrasts.Child;
  const diff=size=>delta(rating(forecast(size,'Both'),metric)-rating(forecast(size,'Child'),metric));
  if(route==='Direct'&&exact&&adjacent){
    describe('Compared with Child, training at both sizes raised exact 32-subword ordering from '+
      decimal(rating(forecast('Long','Child')))+' to '+decimal(rating(forecast('Long','Both')))+
      '. At 16 subwords it kept '+decimal(rating(forecast('Short','Both')))+
      ' accuracy. Training only on parents left '+decimal(rating(forecast('Short','Parent')))+'.',
      'The same forecasts worked at two levels.');
    card('Both vs Child · 16 subwords',changes.ShortContiguous,'Passed the ten-point loss limit.');
    card('Both vs Child · 32 subwords',changes.LongContiguous,'Passed the 15-point gain target.');
  }else if(route!=='Direct'){
    const paths=S.panels['Long'+key].scores.Both;
    describe('For the two-level model, this route scores '+decimal(rating(paths[route],metric))+
      ' on 32-subword pieces. Reading the parent directly scores '+decimal(rating(paths.Direct,metric))+
      '. The training comparison uses direct forecasts on touching pieces.',routes[route]);
  }else{
    describe('Both versus Child moved '+diff('Short')+' points at 16 subwords and '+diff('Long')+
      ' points at 32. The planned comparison uses exact orders on touching pieces read directly.','Diagnostic view.');
  }
  say('decision',(route==='Direct'?routes[route]:'')+' The 16-subword column always uses direct forecasts. Longer pieces contain more text and fewer training alternatives.');
  details(
    'Start is the unchanged Split model. Child continues prediction at 16 subwords only. Parent continues at 32 only. Both averages those objectives. Each keeps the same copying weight, altered words and 12,288 updates.',
    'Only the level weights change. Each update has 64 pairs at the smaller size and 32 pairs at the larger one. The predictions use the same weights, with no level flag supplied to them. The underlying tree includes depth information.',
    'Each piece gets a forecast for what came before and another for what followed. A link scores how well each end predicts the other. The model adds the three link scores for every arrangement and selects the largest total.',
    'Reading two original halves costs 2,048 bytes per 32-subword piece versus 1,024 for one parent in these experiments. Packing the same text as 14-bit IDs would take 56 bytes. Rebuilding the halves also requires a full decode and a second encoding pass.'
  );
  const info=$('#counts');
  sectionTable(info,exact?'Complete orders':'Correct links',['Training','16 subwords','32 subwords','32 copied'],
    plotted.map(([k,a,b])=>[k,count(a,metric),count(b,metric),num(b.pieceCount)+' / '+num(4*b.n)]));
  const comparisons=[];
  for(const [k,ctrl] of [['Both','Child'],['Parent','Child'],['Both','Parent']]){
    const z=S.checks[k].contrasts[ctrl];
    const a=z.ShortContiguous, b=z.LongContiguous;
    comparisons.push([k+' vs '+ctrl,delta(a.mean),ci(a),delta(b.mean),ci(b)]);
  }
  sectionTable(info,'Exact order differences in points, touching pieces read directly',['Comparison','16','95% interval','32','95% interval'],comparisons);
  info.append(elt('p','Relative to Child, a successful model needs 40% exact on 32-subword pieces and a 15-point gain with a positive lower bound. It must reach 45% exact at 16 and lose at most ten points, with the lower bound above −10. It must also recover 95% of whole 32-subword pieces and 85% of fresh 64-subword messages.'));
  sectionTable(info,'Exact order of 16-subword pieces',['Training','Touching','Gap 16','Sentence starts'],
    scales.map(k=>[k,...['Contiguous','Gap','Sentence'].map(p=>decimal(rating(S.panels['Short'+p].scores[k].Direct)))]));
  info.append(elt('p','Sentence starts use '+num(S.panels.ShortSentence.scores.Both.Direct.n)+' eligible stories. These pieces can have irregular gaps.','sub'));
  const choices=['Direct','Original','Reopen','Reencode','Displaced'];
  sectionTable(info,'Exact order from 32-subword pieces · '+distances[key].toLowerCase(),['Training','Parent','Original halves','Reopen','Rebuild','Wrong story'],
    scales.map(k=>[k,...choices.map(r=>decimal(rating(S.panels['Long'+key].scores[k][r])))]));
  sectionTable(info,'Direct forecasts on 32-subword pieces with exact readback',['Training','Four intact pieces','Exact order on intact'],
    scales.map(k=>{const x=forecast('Long',k);return [k,num(x.allIntact)+' / '+num(x.n),num(x.intactWins)+' / '+num(x.allIntact)]}));
}
function archive(){
  const metric=v('recUnit'), writer=v('recWriter'), denominator=metric==='exact'?2048:2048*64;
  const label=writer==='split'?'Starting Split':'F314 Eight';
  const result=$('#recResult');result.replaceChildren();
  say('readback','Old messages · 0 of 2,048 restored exactly after training');
  const tally=scales.map(k=>[k,...['new',writer].map(w=>{
    const z=S.memory[k][w][metric];
    return decimal(z/denominator)+' ('+num(z)+')';
  })]);
  sectionTable(result,'Same passages, different writer',['Decoder','Current writer',label],tally);
  const x=S.memory.Both, item=metric==='exact'?'complete messages':'subwords';
  say('recText','The model trained at both levels recovered '+num(x.new[metric])+' of '+
    num(denominator)+' '+item+' from its own writer and '+num(x[writer][metric])+
    ' from '+label+'. The training objective included only fresh messages.');
}
function active(){
  const transfer=mode==='transfer', key=transfer?v('place'):v('space'), size=transfer?'Short':v('size');
  const transferPanel=(v('bank')==='Main'?'':'Old')+key;
  const main=transfer&&v('bank')==='Main', z=S.panels[size+key];
  const data=main?F.panels[transferPanel].examples:z.examples;
  const primary=transfer?'Copy':'Child', selected=transfer?v('pick'):v('pickScale');
  const result=k=>transfer?F.panels[transferPanel].scores[k+v('reader')]:
    z.scores[k][size==='Long'?v('route'):'Direct'];
  return {key,size,data,transfer,main,labels:[primary,selected],results:[result(primary),result(selected)]};
}
function identify(story,i){
  const values=story.results.map(s=>D.paths[s.choice[i]]);
  const answer=story.data.truth[i];
  const wins=values.map(v=>v.every((x,j)=>x===answer[j]));
  return {values,answer,diff:Number(wins[1])-Number(wins[0])};
}
function row(label,x,truth,known){
  const item=elt('div',null,'line'), path=elt('div',null,'path');
  const matches=x.every((p,i)=>truth[i]===p);
  let score=0;
  x.forEach((p,i)=>{
    if(i>0){
      const link=truth.indexOf(p)-truth.indexOf(x[i-1])===1;
      const arrow=elt(link?'strong':'i','→');arrow.setAttribute('aria-hidden','true');path.append(arrow);
      score+=Number(link);
    }
    path.append(elt('span','ABCD'[p],known?'truth':truth[i]===p?'right':''));
  });
  const outcome=known?'Published order':matches?'Exact order':score+' of 3 links';
  item.append(elt('h3',label),path,elt('span',outcome,'state '+(known?'':matches?'won':'lost')));
  $('#orders').append(item);
}
function jump(sign){
  const context=active();
  for(let step=1;step<=D.sample;step++){
    const i=(at+step)%D.sample;
    if(identify(context,i).diff===sign){at=i;example();return}
  }
}
function example(){
  const context=active(), {key,size,data,transfer,main,labels}=context;
  const {answer,values}=identify(context,at);
  $('#number').value=String(at+1);
  show('pickLabel',transfer);show('placeLabel',transfer);
  show('pickScaleLabel',!transfer);show('sizeLabel',!transfer);
  const progress=Array.from({length:D.sample},(_,j)=>identify(context,j).diff);
  for(const [name,sign] of [['fix',1],['cost',-1]]){
    const x=$('#'+name), found=progress.some(y=>y===sign);
    x.disabled=!found;
    x.textContent=found?(sign===1?'Find a gain':'Find a loss'):(sign===1?'No gains in sample':'No losses in sample');
  }
  const unit=size==='Short'?16:32;
  say('panel',(main?'3,840 primary stories':'8,192 shared stories')+' · '+unit+' subwords · '+distances[key]);
  say('sample','Story '+(at+1)+' of the first '+D.sample+' examples. '+labels[0]+' is the baseline. '+
    (transfer?(v('reader')==='Joint'?'Both readers learned order and distance.':'Both readers learned only order.'):
       size==='Long'?routes[v('route')]:'Both use direct 16-subword forecasts.')+
    ' Gains and losses compare exact orders.');
  $('#orders').replaceChildren();
  row('Original',answer,answer,true);
  for(let j=0;j<2;j++)row(labels[j],values[j],answer,false);
  const selection=+v('arrange');
  const order=[answer,...values,[0,1,2,3]][selection];
  const text=$('#story');text.replaceChildren();
  for(const [j,index] of order.entries()){
    if(j&&key==='Gap'&&selection===0)text.append(elt('div','16 subwords omitted','gap'));
    const box=elt('div',null,'piece');
    box.append(elt('span','ABCD'[index]),elt('p',data.text[at][index]));
    text.append(box);
  }
  say('note','The letters are random display slots. The reader receives no story positions. '+
    'A link counts when a piece immediately follows its true predecessor. '+
    'The words shown are the original fragments and can start or stop inside a word. '+
    (main?'The two-level study uses a different sample.':'For the same 16-subword fragments in the other study, select the secondary sample and the same spacing.'));
}
function drawPage(){
  const transfer=mode==='transfer';
  for(const name of ids)$('#'+name).setAttribute('aria-pressed',String(name===mode));
  for(const key of ['readerLabel','bankLabel'])show(key,transfer);
  for(const key of ['spaceLabel','routeLabel'])show(key,!transfer);
  show('archive',!transfer);
  if(transfer)transferStudy();else{scaleStudy();archive()}
  example();
}
for(const name of ids){
  $('#'+name).onclick=()=>{
    mode=name;drawPage();
    if(location.hash!=='#'+name)history.replaceState(null,'','#'+name);
  };
}
$('#recUnit').onchange=$('#recWriter').onchange=archive;
window.addEventListener('hashchange',()=>{
  const name=location.hash.slice(1);
  if(ids.includes(name)&&mode!==name){mode=name;drawPage()}
});
for(const id of ['metric','bank','reader','route'])$('#'+id).onchange=drawPage;
for(const id of ['space','place'])$('#'+id).onchange=()=>{
  $(id==='space'?'#place':'#space').value=v(id);
  drawPage();
};
for(const id of ['arrange','pickScale','size','pick'])$('#'+id).onchange=example;
$('#number').max=String(D.sample);
$('#number').onchange=()=>{at=Math.min(D.sample-1,Math.max(0,Math.floor(+v('number')||1)-1));example()};
$('#prev').onclick=()=>{at=(at+D.sample-1)%D.sample;example()};
$('#next').onclick=()=>{at=(at+1)%D.sample;example()};
$('#fix').onclick=()=>jump(1);
$('#cost').onclick=()=>jump(-1);
drawPage();
