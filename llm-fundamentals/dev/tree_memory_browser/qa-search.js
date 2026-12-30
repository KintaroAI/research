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
    assert.equal(await page.innerText('#work'),'430');
    assert.equal(await page.innerText('#kept'),'72.3%');
    await page.locator('#comparison button').last().click();
    assert.equal(await page.innerText('#work'),'1,470');
    assert.equal(await page.innerText('#kept'),'89.7%');
    await page.selectOption('#size','384');
    await page.selectOption('#query','7');
    await page.selectOption('#group','Order');
    assert.match(await page.innerText('#input'),/kite/);
    await page.locator('#comparison button').first().click();
    assert.equal(await page.locator('#results>div').count(),3);
    for(let width of [320,375,640,960,1200]){
      await page.setViewportSize({width,height:740});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log('Budget explorer checks passed');
  }finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
