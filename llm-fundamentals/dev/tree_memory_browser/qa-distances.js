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
    assert.match(await page.innerText('#bars'),/Link · 17.64%/);
    for(let k=0;k<2;k++)for(let j=0;j<5;j++){
      await page.selectOption('#placement',{index:j});await page.selectOption('#score',{index:k});
      assert.equal(await page.locator('#bars>div').count(),6);
      assert.equal(await page.locator('#track>div').count(),j?7:4);
    }
    for(const [key,total] of [['Home','29.79%'],['End','12.32%']]){
      await page.press('#limit',key);
      assert.equal(await page.locator('#cards .big').first().innerText(),total);
    }
    await page.click('#reset');
    assert.deepEqual(await page.locator('#cards .big').allInnerTexts(),['28.74%','66.94%']);
    for(const width of [320,375,600,920,1280]){
      await page.setViewportSize({width,height:800});
      assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),String(width));
    }
    assert.deepEqual(errors,[]);console.log('Ten layouts and metrics, two switch extremes and pilot passed.');
 }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
