'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function run(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try{
    const page=await browser.newPage({offline:true}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    assert.equal(await page.innerText('#yes'),'0.01281 bits saved');
    assert.match(await page.innerText('#path'),/762 \/ 3,840/);
    assert.equal(await page.locator('tbody tr').count(),6);
    for(const [name,n] of Object.entries({Rare:1109,W16:1103,W64:1494,W128:1607,Scan:1730})){
      await page.selectOption('#search',name);
      assert.ok((await page.innerText('#path')).includes(n.toLocaleString('en-US')));
      assert.equal(await page.isDisabled('#policy'),name!=='W64');
    }
    await page.selectOption('#search','W64');
    for(const rule of ['Guard','Gain','Price2','Price4','Initial4','Joint4']){
      await page.selectOption('#policy',rule);
      if(rule==='Guard')assert.equal(await page.innerText('#yes'),'0.00700 bits saved');
    }
    assert.equal(await page.locator('#example option').count(),20);
    for(let n=0;n<20;n++){
      for(const id of ['old','context','new','gain'])assert.ok((await page.innerText('#'+id)).length>1);
      await page.click('#next');
    }
    for(const width of [320,375,600,920,1280]){
      await page.setViewportSize({width,height:800});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),String(width));
    }
    assert.deepEqual(errors,[]);console.log('Checked five budgets, six rules and twenty cases.');
  }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
