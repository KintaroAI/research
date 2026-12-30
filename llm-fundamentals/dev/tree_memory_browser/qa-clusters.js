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
    assert.equal(await page.innerText('#purity'),'39.4%');
    assert.equal(await page.innerText('#focus'),'violin');
    assert.equal(await page.locator('#window .node').count(),64);
    assert.equal(await page.locator('#chips button').count(),6);
    await page.click('#shrink');
    assert.equal(await page.locator('#chips button').count(),5);
    await page.selectOption('#variant','Context');
    assert.equal(await page.innerText('#right'),'67.2%');
    await page.selectOption('#writer','Bag');
    assert.equal(await page.innerText('#right'),'75.0%');
    await page.locator('[data-k="0"]').click();
    assert.equal(await page.innerText('#focus'),'bus');
    for(const k of await page.locator('#writer option').evaluateAll(items=>items.map(x=>x.value))){
      await page.selectOption('#writer',k);
      for(const s of await page.locator('#variant option').evaluateAll(items=>items.map(x=>x.value))){
        await page.selectOption('#variant',s);
        assert.equal(await page.locator('#window .node').count(),64);
      }
    }
    await page.selectOption('#writer','Paired');
    await page.selectOption('#variant','Key-Matched');
    assert.equal(await page.innerText('#right'),'59.4%');
    await page.selectOption('#variant','Message-Matched');
    assert.equal(await page.innerText('#right'),'31.3%');
    await page.selectOption('#variant','Key-Context');
    assert.match(await page.innerText('#description'),/thing/);
    for(let width of [320,375,640,960,1200]){
      await page.setViewportSize({width,height:740});
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log('Clustering checks passed');
  }finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
