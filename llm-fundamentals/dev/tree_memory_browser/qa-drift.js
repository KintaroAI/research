'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function go(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try {
  const tab=await browser.newPage({offline:true}),errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  assert.match(await tab.innerText('#survived'),/64 of 64/);
  assert.match(await tab.innerText('#winner'),/wrong/);
  await tab.click('#key-Reencode button');
  assert.match(await tab.innerText('#winner'),/correct/);
  await tab.click('#restore');assert.match(await tab.innerText('#winner'),/correct/);
  await tab.click('#key-Shortcut button');assert.match(await tab.innerText('#winner'),/wrong/);
  await tab.click('#broken');assert((await tab.locator('#copy mark').count())>0);
  await tab.click('#failed');assert.match(await tab.innerText('#winner'),/wrong/);
  await tab.fill('#row','1024');await tab.press('#row','Tab');
  await tab.click('#next');assert.equal(await tab.inputValue('#row'),'1');
  await tab.click('#previous');assert.equal(await tab.inputValue('#row'),'1024');
  const count=await tab.evaluate(()=>{
   let n=0;
   for(let r=0;r<1024;r++)for(const [key,s] of Object.entries(D.keys)){
    const idx=r*4+(r%4);
    if((s.first[idx]===r)!==(s.ranks[idx]===1))throw Error('Mismatch at '+r);
    n++;
   }
   for(let row of [0,4,19,278,871,1023]){
    current=row*4;
    for(let btn of $('#segment').children){
     btn.click();
     if($('#input').querySelectorAll('mark').length!==16)throw Error('Highlight');
     for(let [key,s] of Object.entries(D.keys)){
      $('#key-'+key+' button').click();
      if($('#match').textContent!==D.ids[s.first[current]].map(i=>D.vocab[i]).join(''))throw Error('Winner');
      if($('#stats tr.chosen').children[1].textContent!==String(s.ranks[current]))throw Error('Ranking');
     }
    }
   }
   return n;
  });
  assert.equal(count,6144);
  for(const width of [320,375,480,700,920,1440]){
   await tab.setViewportSize({width,height:720});
   assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  assert.deepEqual(errors,[]);console.log('Passed',count,'ranks and interactive examples');
 }finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
