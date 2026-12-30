'use strict';
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
async function verify(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const tab=await browser.newPage({offline:true,viewport:{width:1024,height:850}});
  const errors=[];tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  tab.on('pageerror',e=>errors.push(e.message));
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  const count=()=>tab.locator('#matches').textContent();
  assert.equal(await count(),'1 of 26');
  await tab.click('#next');assert.equal(await count(),'2 of 26');
  await tab.selectOption('#filter','repaired');assert.equal(await count(),'1 of 76');
  await tab.click('#prev');assert.equal(await count(),'76 of 76');
  assert.equal(await tab.locator('#readers .block').count(),4);
  const sources=()=>tab.locator('#readers .source mark').count();
  assert.ok(await sources()>0);
  await tab.getByRole('button',{name:'Both'}).click();
  await tab.selectOption('#filter','lost');
  assert.equal(await count(),'1 of 1870');
  await tab.getByRole('button',{name:'Fixed'}).click();
  assert.equal(await count(),'1 of 2048');
  await tab.selectOption('#filter','lost');
  assert.equal(await count(),'No matching records');
  await tab.fill('#record','2048');await tab.press('#record','Enter');
  assert.equal(await count(),'2048 of 2048');
  if(await tab.isVisible('#two')){
   await tab.click('#two');
   assert.equal(await tab.locator('#readers .block').count(),5);
   for(const n of ['Latest','First','Pair']){
    await tab.getByRole('button',{name:n,exact:true}).click();
    const expected={Latest:199,First:19,Pair:15}[n];
    assert.equal(await tab.evaluate(k=>D.methods[k].read.old.lost,n),expected);
    await tab.selectOption('#filter','lost');
    assert.equal(await count(),expected?'1 of '+expected:'No matching records');
   }
  }
  await tab.setViewportSize({width:375,height:720});
  await tab.selectOption('#filter','all');
  assert.ok(await tab.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  assert.deepEqual(errors,[]);
  console.log('Verified record filters, lost and repaired messages, offline reads and narrow screen');
 }finally{await browser.close()}
}
verify().catch(e=>{console.error(e);process.exit(1)});
