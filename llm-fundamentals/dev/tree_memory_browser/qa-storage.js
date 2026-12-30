'use strict';
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
async function verify(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const tab=await browser.newPage({offline:true,viewport:{width:1200,height:960}});
  const errors=[];tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  tab.on('pageerror',e=>errors.push(e.message));
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  assert.match(await tab.innerText('#bytes'),/186.5 B/);
  await tab.click('#next');assert.match(await tab.innerText('#count'),/^2 of/);
  await tab.click('#prev');assert.match(await tab.innerText('#count'),/^1 of/);
  if(process.env.QA_SCREENSHOT)await tab.screenshot({path:process.env.QA_SCREENSHOT,fullPage:true});
  await tab.evaluate(()=>{
   for(const k of keys)for(const group of ['present','missing']){
    choose(k);
    $('#group').value=group;
    for(const f of ['lost','found','same','change','all']){
     $('#filter').value=f;filter();
     const ids=new Set(options);
     let n=0;
     for(const [i,j] of active().entries()){
      const v=base.winner[j],w=D.arms[k].winner[j];
      if(!D.text[v]||!D.text[w]||!D.text[i]||!D.query[i]||!D.future[i])throw Error('Missing record');
      const match=f==='all'||f==='change'&&v!==w||f==='same'&&v===w||f==='lost'&&i===v&&v!==w||f==='found'&&i===w&&v!==w;
      if(ids.has(i)!==match)throw Error('Filter error');
      n+=Number(match);
     }
     if(n!==options.length||$('#trial').hidden!==!n)throw Error('Miscount');
     if(n){
      index=n-1;story();
      if($('#sources .win p').textContent!==D.text[D.arms[k].winner[active()[options[index]]]])throw Error('Wrong finalist');
     }
    }
   }
  });
  await tab.click('#chooseFull');assert.match(await tab.innerText('#bytes'),/506.4 B/);
  await tab.click('#chooseTwo');assert.match(await tab.innerText('#bytes'),/133.1 B/);
  await tab.selectOption('#filter','lost');assert.match(await tab.innerText('#count'),/No matches/);
  await tab.selectOption('#group','present');assert.match(await tab.innerText('#count'),/^1 of/);
  await tab.fill('#id','3840');await tab.press('#id','Enter');
  assert.equal(await tab.inputValue('#id'),'3840');
  await tab.click('#answers summary');assert.ok(await tab.isVisible('#target'));
  for(const width of [320,375,680,768,1280]){
   await tab.setViewportSize({width,height:760});
   assert.ok(await tab.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Overflow '+width);
  }
  assert.deepEqual(errors,[]);
  console.log('Verified paired examples, filters, all 23,040 selections, responsive layout and offline access');
 }finally{await browser.close()}
}
verify().catch(e=>{console.error(e);process.exit(1)});
