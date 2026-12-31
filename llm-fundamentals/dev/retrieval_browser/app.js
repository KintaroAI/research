"use strict";
const data=JSON.parse(document.querySelector('#payload').textContent);
const el=id=>document.getElementById(id);
const num=v=>v.toLocaleString("en-US"), fixed=(v,k=5)=>v.toFixed(k).replace('-','−');
const pct=(x,k=1)=>(100*x).toFixed(k)+'%';
const esc=s=>String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const sign=(x,k=4)=>`<span class="metric ${x<0?'loss':''}">${x>0?'+':''}${fixed(x,k)}</span>`;
function chooser(id,options,initial,handler){
  const box=el(id);
  const buttons=options.map((name,i)=>{
    const b=document.createElement('button'); b.textContent=name;
    b.addEventListener('click',()=>show(i));box.append(b);return b;
  });
  function show(i){buttons.forEach((b,j)=>b.setAttribute('aria-pressed',String(j===i)));handler(i);}
  show(initial);
}
function table(headers,rows,focus=''){
  return `<div class="scroller" tabindex="0"><table><thead><tr>${headers.map(h=>'<th scope="col">'+h+'</th>').join('')}</tr></thead>
  <tbody>${rows.map(r=>`<tr class="${r[0]===focus?'focus':''}">${r.map(c=>'<td>'+c+'</td>').join('')}</tr>`).join('')}</tbody></table></div>`;
}
function stat(title,share,small){
  return `<div class="stat"><div class="tag">${title}</div><div class="big">${pct(share)}</div>
  <div class="track"><div class="bar" style="width:${Math.max(0,Math.min(100,100*share))}%"></div></div><small>${small}</small></div>`;
}
const rules=data.rules;
const descriptions=[
 'Original skips the read when 512 recent tokens explained visible text at least 16 times as well as 96 recent tokens.',
 'Positive also requires the adaptive local predictor to have beaten the 512-token model since the last reset.',
 'The two-bit rule requires at least 4 to 1 evidence for the adaptive local predictor before opening a passage.',
 'The four-bit rule requires at least 16 to 1 evidence for the adaptive local predictor before opening a passage.',
 'Last 64 uses a four-bit threshold over only the two preceding blocks.',
 'Periodic allows one opportunity out of four, subject to the original check.',
 'Skipping all passages leaves local adaptation and literal phrase voting in place. It is the reference for the passage gains.'
];
function policy(i){
  const a=rules[0],b=rules[i];
  el('definition').textContent=descriptions[i];
  let metrics=stat('Ordinary calls saved',1-b.unedited/a.unedited,
    `${num(b.unedited)} of ${num(a.unedited)} lookups on unedited TinyStories`);
  metrics+=stat('Ending gain kept',b.net[0]/a.net[0],
    `${fixed(b.net[0])} of ${fixed(a.net[0])} bits after 32–96 returning tokens`);
  if(data.immediate)metrics+=stat('Immediate gain kept',b.immediate[0]/a.immediate[0],
    `${fixed(b.immediate[0])} of ${fixed(a.immediate[0])} bits from the first token back`);
  el('measures').innerHTML=metrics;
  el('interpret').textContent=`On the earlier interrupted stories this rule would call ${num(b.interrupted)} times, compared with ${num(a.interrupted)} under Original. On the plays it would call ${num(b.plays)} times out of ${num(a.plays)} original calls.`;
  if(!data.immediate)return;
  const name=['Original','Positive','Two bits','Four bits','Last 64','Periodic','No passages'][i];
  const h=['First 32','33–64','65–96','97–128'];
  const chart=[a,b].map((v,r)=>v.by32.map((cost,j)=>{
    const height=cost*3060, x=120+175*j+58*r;
    if(r===1 && i===0)return '';
    return `<rect x="${x-23}" y="${181-height}" width="46" height="${Math.max(0,height)}" rx="3" fill="${r?'#b6552c':'#6b8190'}"/>
    <text x="${x}" y="${172-height}" fill="#253f44">${fixed(cost,3)}</text>`;
  }).join('')).join('');
  el('quarters').innerHTML=`<h3>Where memory helped after a return</h3>
    <small>Bits saved on interrupted text against the same reader without passages. Blue is Original. ${i?'Orange is '+name+'.':''}</small>
    <svg viewBox="0 0 810 220" role="img" aria-label="Savings by time since return. Original ${a.by32.map(x=>fixed(x,4))}. ${name} ${b.by32.map(x=>fixed(x,4))}." style="font:16px ui-monospace,monospace;text-anchor:middle">
    <path d="M40 181H784M40 104H784M40 28H784" stroke="#d8dfdb" stroke-width="1"/>
    ${chart}${h.map((s,j)=>`<text x="${149+175*j}" y="206" fill="#526665">${s}</text>`).join('')}
    </svg>
    <small>On ${num(b.touch)} of 1,536 returns a read overlapped the earlier source in the next 128 positions. The estimated source-specific gain is ${fixed(b.immediate[0])} with a 95% interval of ${fixed(b.immediate[1])} to ${fixed(b.immediate[2])}.</small>`;
}
chooser('policy',['Original','Positive','Two bits','Four bits','Last 64','Periodic','No passages'],3,policy);
if(data.exceptions){
  const x=data.exceptions;
  el('alarmTable').innerHTML=`<p>Keep the four-bit rule and grant an extra call if the 96-token model explained a suffix of the preceding 32 tokens better. A lower threshold improves early recall at the cost of false alarms.</p>`+
    table(['Rule','Intact calls','Benefit kept','Source-specific gain'],x.map(v=>[v.name,num(v.calls),pct(v.net/x[0].net),fixed(v.net)]),'Lower')+
    `<p class="note">On these transposed histories none of the exceptions kept 80% of Original within 2,926 intact calls. Match checks phrase votes. Either accepts a match or a four-bit suffix. <a href="#F581">Read F581</a></p>`;
}else el('alarms').hidden=true;
const trials=data.triggers;
if(trials.length){
  const titles={F582:'Initial test',F584:'New stories',F586:'Sentence breaks',F588:'Missing middle',F589:'Different story'};
  const rows=['Original','Four bits','Peak','Total','Suffix','Detect'];
  chooser('trial',trials.map(v=>titles[v.id]),Math.min(1,trials.length-1),i=>{
    const t=trials[i],items=t.rows,a=items[0],d=items.at(-1),p=items[2];
    const content=items.map((v,j)=>[rows[j],num(v.calls),pct(v.calls/a.calls),num(v.interrupted),
        num(v.touch),fixed(v.net),pct(v.net/a.net)]);
    const band=v=>fixed(v.margin[1],5)+' to '+fixed(v.margin[2],5);
    const note={F582:'The detector was fitted and calibrated on earlier text. The runs here reuse previously tested stories.',
       F584:'The same detector and thresholds ran unchanged on a separate shard.',
       F586:'Both the original sentence and the interruption end with a period before the return.',F588:'The source and all 128 returning subwords belong to one story. The interruption ends in an earlier part of that story.',F589:'The same first 768 stories as the missing-middle test, with the interruption now ending in a different story. Source and continuation belong together.'}[t.id];
    el('gates').innerHTML='<p>'+num(a.n)+' returns. '+note+' <a href="#'+t.id+'">Read '+t.id+'</a></p>'+
      table(['Rule','Intact calls','Share used','Calls with interruption','Contact','Bits saved','Gain kept'],content,'Detect')+
      '<p class="aside">The goal was to keep at least 80% of the gain while using at most 25% of intact calls. The margin above 80% was '+sign(d.margin[0],5)+' for Detect (95% interval '+band(d)+') and '+sign(p.margin[0],5)+' for Peak ('+band(p)+').</p>'+
      '<p class="note">Bits saved per subword after subtracting the missing-source control. Total uses the sum of the last 32 costs. Suffix uses the largest advantage of the shorter model on a recent suffix. All triggers use thresholds from the same calibration budget.</p>';
  });
}else el('triggers').hidden=true;
if(data.paired){
  const pair=data.paired,labels=['Same story','Different story'];
  el('paired').innerHTML='<h3>When a bigger gain still means a worse prediction</h3>'+
    '<p>The first 768 jobs in the last two tests have the same source and target words. In one version the recent text still includes the beginning of that story. In the other we moved the entire background back to a period in another story.</p>'+
    table(['Recent ending','No passage','With Detect','Reads','Source gain'],pair.map((v,i)=>
      [labels[i],fixed(v.never),fixed(v.cost),num(v.calls),fixed(v.gain,6)]))+
    '<p class="aside">Lower prediction cost is better. With a different story at the end, the passage helped '+fixed(pair[1].gain/pair[0].gain,1)+' times as much, yet the reader still spent '+fixed(pair[1].cost-pair[0].cost,3)+' more bits per token. A useful clue nearby made the first task much easier.</p>'+
    '<p class="note">Costs cover the first 128 returning tokens, averaged over matching jobs. The last column subtracts the gain with the source removed. This comparison changes the background as a whole. <a href="#F588">F588</a> and <a href="#F589">F589</a></p>';
  const s=data.sample;
  el('paired').innerHTML+=`<details><summary>See the same return with two different clues</summary>
    <p class="note">Example 4 has a short introduction. We placed the same ${s.width} subwords 4,096 positions back in each version.</p>
    <div class="tile"><div class="tag">Earlier source</div><p class="story">${esc(s.source)}</p></div>
    <h3>After 4,096 intervening subwords</h3>
    <div class="grid"><div class="tile"><div class="tag">Recent text in F588</div><p class="story">${esc(s.same)}</p></div>
    <div class="tile"><div class="tag">Recent text in F589</div><p class="story">${esc(s.other)}</p></div></div>
    <div class="tile"><div class="tag">Actual continuation in both</div><p class="story">${esc(s.actual)}</p></div>
    <p class="note">Only the final phrases of the interruptions are shown. These are observed words from the open story, shown to explain the test.</p></details>`;
}else el('paired').hidden=true;
if(data.bucket){
  const labels=['Uncapped Detect','Every fourth','Save one','Save eight'];
  chooser('rate',['1 in 16 jobs','1 in 2 jobs','Every job'],0,i=>{
    const x=data.bucket[i],r=x[3];
    el('budgets').innerHTML=table(['Policy','Spend','Always inside budget','Return calls','Gain kept'],
      x.map((v,j)=>[labels[j],pct(v.calls/v.possible,2),v.valid?'Yes':'No',num(v.onreturn),pct(v.fraction)]),labels[3])+
      '<p class="aside">Saving up to eight calls kept '+pct(r.fraction)+' of the gain from the earlier source. Saving just one kept '+pct(x[2].fraction)+'. The margin over the 80% goal was '+sign(r.margin[0],5)+' bits per returning token (95% interval '+fixed(r.margin[1])+' to '+fixed(r.margin[2])+').</p>';
  });
}else el('budgetSection').hidden=true;
if(data.latency){
  const tags=['Intact','Interrupted'];
  chooser('kind',tags,0,i=>{
    const v=data.latency[tags[i]],d=v.rows[2],a=v.rows[0];
    el('times').innerHTML=table(['Policy','Reads','ms / batch','Time saved'],
      v.rows.map(x=>[x.name,num(x.calls),fixed(x.time*1000,1),pct(1-x.ratio)]),'Detect')+
      '<p class="aside">Detect skipped '+pct(1-d.calls/a.calls)+' of the reads and saved '+pct(1-d.ratio)+' of total forecast time. Common work alone took '+fixed(v.common*1000,0)+' ms. Building the indexes for these windows took another '+fixed(v.build*1000,0)+' ms before the timed rounds.</p>';
  });
}else el('speedSection').hidden=true;
if(!data.bucket&&!data.latency)el('spending').hidden=true;

const examples=data.examples.items;
let which=0,mode=1,step=0;
examples.forEach((x,i)=>el('example').add(new Option(x.label,i)));
function chooseExample(i){
  which=i;
  const v=examples[which];
  const contact=v.blocks.findIndex(b=>b.offset>=0&&b.calls[1]&&b.text[1]);
  const any=v.blocks.findIndex(b=>b.offset>=0&&b.calls[0]);
  step=contact>=0?contact:Math.max(0,any);
  showStory();
}
function showStory(){
  const v=examples[which],b=v.blocks[step], issued=b.calls[mode];
  const color=x=>x.calls[mode]?(x.text[1]?'hit':'miss'):'skip';
  const label=x=>x.offset>=0?('+'+x.offset):('−'+Math.abs(x.offset));
  el('episode').innerHTML=`<h3>Source · ${num(v.gap)} tokens before the return</h3><div class="story">${esc(v.prefix)}</div>
    <small>Reporting row ${v.index+1} of 2,048. Middle result by the four-bit rule’s ending gain among ${v.pool} matching examples.</small>`;
  el('steps').innerHTML=v.blocks.map((x,i)=>`<button aria-pressed="${i===step}" class="${color(x)}" data-step="${i}" aria-label="At ${label(x)}, ${color(x)}">${label(x)}</button>`).join('');
  el('position').textContent=`Step ${step+1} of ${v.blocks.length} · ${issued?(b.text[1]?'Source reached':'Other passage'):'No new read'}`;
  el('prev').disabled=!step;el('next').disabled=step===v.blocks.length-1;
  const [pre,focus,post]=b.text;
  let block=issued?esc(pre)+(focus?'<mark>'+esc(focus)+'</mark>':'')+esc(post):
    'The reader skipped this lookup. Earlier forecasts can still influence its current odds.';
  const reason=!b.calls[0]?'The original local check declined the read.':
    mode===1 ? `The shorter predictor had saved ${fixed(b.lead,2)} bits before this step. The threshold is 4 bits.`:
    'The original policy permitted this read. It has no additional cumulative threshold.';
  const saved=v.blocks.reduce((s,x)=>s+x.saved[mode],0);
  el('window').innerHTML=`<div class="grid"><div class="tile"><div class="tag">32 recent subwords</div>
    <p class="story">${esc(b.context)}</p><small>${reason}</small></div>
    <div class="tile"><div class="tag">${issued?'128 retrieved subwords':'Skipped'}</div>
    <p class="story">${block}</p>${issued?`<small>Positions ${num(b.left)}–${num(b.left+127)}. Green marks overlap with the source.</small>`:''}</div></div>
    <div class="tile"><div class="tag">What actually came next</div>
    <p class="story">${esc(b.outcome)}</p></div>
    <p class="aside">${b.scored?`This step saved ${sign(b.saved[mode],2)} bits on ${b.scored} scored subwords.`:'This step precedes the scored ending.'}
    The whole ending saved ${sign(saved,2)} bits versus the same reader without passage calls.</p>`;
}
el('example').onchange=e=>chooseExample(+e.target.value);
el('steps').onclick=e=>{if(e.target.dataset.step){step=+e.target.dataset.step;showStory();el('steps').children[step].focus({preventScroll:true});}};
el('prev').onclick=()=>{step--;showStory();};
el('next').onclick=()=>{step++;showStory();};
chooser('mode',['Original','Four bits'],1,i=>{mode=i;showStory();});
chooseExample(0);
const [old,now]=data.examples.contacts;
el('exampleNotes').textContent=`A step can begin before the first word back. The outcome is the observed continuation used for scoring. Each forecast sees only prior words. Across 2,048 interrupted stories, Original reached ${num(old[0])} sources with a median delay of ${old[2]} tokens among hits. Four bits reached ${num(now[0])} with a median of ${now[2]}. The examples illustrate selected outcomes, including losses.`;

const names={Even:'Tree',RareKeys:'Literal',Mix:'Mixed',Sample:'Sampled lists',Half:'Half on pairs',Fill:'Pairs first',Wide:'Two full searches'};
function banks(i){
  const rows=data.banks.rows[i],n=[3072,6144][i];
  const head=['Search','Top 16','Top 2','Top 1','Bits saved','ms / 128'];
  const lines=rows.map(r=>[names[r.name],num(r.shortlist),num(r.two),num(r.one),fixed(r.mean,6),(r.ms?fixed(r.ms,1):'—')]);
  const chosen=rows.find(r=>r.name===(i?'Half':'Mix'));
  el('bank').innerHTML=table(head,lines,names[chosen.name])+
    `<p>${i?'The pair rule spends up to half of the lexical visits on unordered pairs of rare subwords, then uses sampled postings for the rest.'+(data.banks.bigrecent?' Recent text alone took '+fixed(data.banks.bigrecent,1)+' ms. A dash means timing was unavailable.':''):'The mixed search alternates candidates from two narrower searches. Recent text alone took '+fixed(data.banks.recent,1)+' ms.'}</p>
    <p class="aside">The highlighted method opened the right passage ${num(chosen.two)} times in ${num(n)} cases. With the source present it saved ${fixed(chosen.present)} bits per token. With the source missing it saved ${fixed(chosen.absent)} on average, yet ${num(chosen.harmed)} of ${num(n)} continuations lost probability.</p>`;
}
chooser('bankMode',['49,152 passages','98,304 passages'],1,banks);
function corpus(i){
  const m=data.effects[i?'Plays':'Stories'];
  const labels={Speaker:'Speaker lines',Whole:'Whole words',OtherLetters:'Other letter pieces',NoLetters:'No letters'};
  const lines=m.rows.map(x=>[labels[x.name],num(x.n),sign(x.saved/x.n,5),sign(x.saved,1)]);
  el('words').innerHTML=table(['Group','Subwords','Gain per ID','Bits saved'],lines,'Whole words')+
    `<p>Across ${num(m.n)} subwords, phrase votes saved ${fixed(m.total/m.n,6)} bits per token beyond a model that already knows token frequencies and one-step transitions.</p>`+
    (i?`<p class="aside">Speaker lines account for ${pct(m.rows[0].saved/m.total)} of the gain. Whole words outside those lines became harder to predict.</p>`:
     '<p class="aside">Whole words improved slightly. The additional gain fell short of the 0.001-bit target on these tokens.</p>');
}
chooser('corpus',['TinyStories','Shakespeare'],1,corpus);

const list=data.reports;
const papers=new Map(list.map(x=>[x.id,x]));
el('count').textContent=list.length;
const statuses=[...new Set(list.map(x=>x.status))].sort();
el('totals').textContent=`${list.length} tagged comparisons. ${statuses.map(s=>list.filter(x=>x.status===s).length+' '+s).join(', ')}. Each outcome refers to the study’s own criteria. Some successful studies also found important limitations.`;
statuses.forEach(x=>el('status').add(new Option(x[0].toUpperCase()+x.slice(1),x)));
for(const v of [...new Set(list.map(x=>x.group))].sort()) el('area').add(new Option(v,v));
function filter(){
  const v=el('search').value.trim().toLowerCase();
  const status=el('status').value,group=el('area').value;
  const matches=list.filter(x=>(!status||x.status===status)&&(!group||x.group===group)&&
    [x.id,x.title,x.finding,x.group].join(' ').toLowerCase().includes(v));
  el('listCount').textContent=`Showing ${matches.length} of ${list.length} studies, newest first`;
  el('list').innerHTML=matches.reverse().map(x=>`<a class="entry" href="#${x.id}">
    <div><span class="tag">${x.id} · ${x.group}</span><span class="status ${x.status}">${x.status}</span></div>
    <div><strong>${esc(x.title)}</strong><small>${esc(x.finding)}</small></div></a>`).join('')||
    '<p>No studies match. Try a shorter keyword or choose all areas.</p>';
}
el('search').oninput=el('status').onchange=el('area').onchange=filter;
filter();
const modal=el('report');
let openPaper=null,tab=0,from='';
function paint(){
  if(!openPaper)return;
  el('reportTitle').textContent=openPaper.id;
  el('paper').innerHTML=(tab?openPaper.plan:openPaper.report)+
    `<hr><p class="note">${openPaper.tag} · <code>${openPaper.revision}</code></p><p class="note">Archive <code>${openPaper.raw}</code><br>SHA-256 <code>${openPaper.sha256}</code></p>`;
  modal.scrollTop=0;
}
chooser('paperMode',['Report','Plan'],0,i=>{tab=i;paint();});
function route(){
  const x=papers.get(location.hash.slice(1));
  if(!x){if(modal.open)modal.close();return;}
  openPaper=x;el('paperMode').children[0].click();
  if(!modal.open)modal.showModal();
  modal.scrollTop=0;
}
window.addEventListener('hashchange',route);
document.addEventListener('click',e=>{
  const a=e.target.closest('a');
  if(!a)return;
  if(a.classList.contains('location')){
    e.preventDefault();
    const path=a.getAttribute('title');
    const loc=document.createElement('code');loc.textContent=path;a.replaceWith(loc);
    return;
  }
  if(!papers.has(a.hash.slice(1)))return;
  if(!modal.open)from=location.hash;
});
el('close').onclick=()=>modal.close();
modal.addEventListener('close',()=>{
  if(papers.has(location.hash.slice(1)))history.replaceState(null,'',location.pathname+location.search+from);
  openPaper=null;
});
route();
