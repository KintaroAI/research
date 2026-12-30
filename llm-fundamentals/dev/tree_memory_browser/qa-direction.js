'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function go(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try{
    const page=await browser.newPage({offline:true}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    assert.match(await page.innerText('#visible'),/Sue had/);
    for(let k of await page.locator('#model option').allTextContents()){
      await page.selectOption('#model',k);
      await page.click('#findBoth');
      await page.click('#backward');
      const passage=await page.innerText('#visible');
      assert.match(await page.innerText('#result'),/^Correct/);
      await page.click('#forward');
      assert.equal(await page.innerText('#visible'),passage);
      assert.match(await page.innerText('#result'),/^Correct/);
      await page.click('#findNeither');
      assert.match(await page.innerText('#result'),/^Incorrect/);
      await page.click('#findSame');
      assert.match(await page.innerText('#result'),/same passage/);
    }
    await page.selectOption('#model','Ordered');
    await page.click('#rescue');
    assert.match(await page.innerText('#result'),/^Incorrect/);
    assert.match(await page.innerText('#joint'),/^Correct/);
    assert.match(await page.innerText('#stats'),/78\.3%/);
    for(let width of [320,375,640,960,1200]){
      await page.setViewportSize({width,height:740});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log('Direction checks passed');
  }finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
