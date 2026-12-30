'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function inspect(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const tab=await browser.newPage({offline:true});
  const errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  assert.deepEqual(errors,[]);
  assert.equal(await tab.locator('#totals tr').count(),14);
  assert.equal(await tab.locator('#chart .rail').count(),3);
  const checked=await tab.evaluate(()=>{
   let cases=0;
   for(const k of Object.keys(labels)){
    const a=D.answers[k];
    if(a.words.length!==D.n*8||a.quote.length!==D.n*8||a.address.length!==D.n||a.offered.length!==D.n)throw Error('Malformed records');
    for(let i=0;i<D.n;i++){
     const e=example(i,k);
     if(e.pos>=D.count||e.same>8||e.cue.length!==8||e.words.length!==8||e.quote.length!==8)throw Error('Incomplete records');
     if(e.correct&&(!e.offered||!e.quote.every((v,j)=>v===e.cue[j])))throw Error('Wrong recovered location');
     if(e.joint!==((i===e.pos)&&e.words.every((v,j)=>v===e.target[j])))throw Error('Inconsistent joint');
     if(e.pos<D.n&&!e.quote.every((v,j)=>v===questions[16*e.pos+j]))throw Error('Changed example');
     cases++;
    }
   }
   return cases;
  });
  assert.equal(checked,4096*14);
  for(const cut of [1,16,128]){
    await tab.click('[data-cut="'+cut+'"]');
    for(let step=0;step<5;step++){
      await tab.evaluate(k=>{$('#scale').value=k;chart()},step);
      const marks=await tab.locator('#chart b').allInnerTexts();
      if(cut>1&&step===0)assert(marks.every(s=>s==='100.00%'));
      if(cut===16&&step===4)assert.equal(marks[0],'61.53%');
    }
  }
  await tab.click('#prev');assert.equal(await tab.inputValue('#story'),'512');
  await tab.click('#next');assert.equal(await tab.inputValue('#story'),'1');
  await tab.fill('#story','9000');await tab.press('#story','Enter');
  assert.equal(await tab.inputValue('#story'),'512');
  for(const tag of ['restored','lost','new','copied']){
    await tab.click('#'+tag);
    const [a,b,c]=await tab.evaluate(()=>['Sum1','Sum16','Grouped16'].map(k=>example(cursor,k).joint));
    if(tag==='restored')assert(!a&&b);
    if(tag==='lost')assert(b&&!c);
    if(tag==='new')assert(!b&&c);
    if(tag==='copied')assert(await tab.evaluate(()=>{const r=example(cursor,$('#reader').value);return r.correct&&!r.joint}));
  }
  for(const tag of await tab.evaluate(()=>Object.keys(labels))){
    await tab.click('tr[data-tag="'+tag+'"] button');
    assert.equal(await tab.inputValue('#reader'),tag);
    const answer=await tab.evaluate(()=>text(example(cursor,$('#reader').value).words));
    assert.equal(await tab.textContent('#answer'),answer);
    assert.equal(await tab.locator('#totals tr.live').count(),1);
  }
  for(const width of [320,375,430,640,930,1440]){
    await tab.setViewportSize({width,height:720});
    assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  assert.deepEqual(errors,[]);
  console.log('Verified',checked,'question-reader combinations, 15 shortlist settings, 4 jumps, 14 rows and six offline viewport sizes');
 }finally{await browser.close()}
}
inspect().catch(e=>{console.error(e);process.exitCode=1});
