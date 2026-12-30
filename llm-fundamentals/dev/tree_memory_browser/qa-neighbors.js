'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');

async function run(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try {
    const page=await browser.newPage({offline:true});
    const errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    assert.equal(await page.locator('#word option').count(),32);
    assert.deepEqual((await page.locator('.rank button').allTextContents()).slice(0,3),['prince','king','queen']);
    await page.locator('.rank button').first().click();
    assert.equal(await page.inputValue('#pos'),'1');
    await page.locator('#shortcuts button',{hasText:'tree'}).click();
    await page.locator('#back').click();
    assert.equal(await page.textContent('#where'),'Story 12 of 12');
    await page.locator('#edit').check();
    assert.deepEqual(await page.locator('mark').allTextContents(),Array(11).fill('thing'));
    await page.locator('#next').click();
    assert.equal(await page.textContent('#where'),'Story 1 of 12');
    await page.selectOption('#method','Fit');
    assert.equal(await page.locator('.chips').count(),0);
    for(const width of [375,1280]){
      await page.setViewportSize({width,height:930});
      const n=await page.evaluate(()=>{
        let n=0;
        for(let w=0;w<32;w++)for(const key of ['Adjacent','Fit']){
          $('#method').value=key;
          $('#edit').checked=(w%2===0);
          choose(w);
          if(document.documentElement.scrollWidth>innerWidth)throw Error('Overflow '+w);
          if($('#hits').children.length!==10||$('#sample mark').textContent!==(w%2===0?'thing':item(w)))throw Error('Bad exemplar '+w);
          n++;
        }
        return n;
      });
      assert.equal(n,64);
    }
    assert.deepEqual(errors,[]);
    console.log('Word neighborhoods passed offline, desktop and mobile');
  } finally {await browser.close()}
}
run().catch(err=>{console.error(err);process.exitCode=1});
