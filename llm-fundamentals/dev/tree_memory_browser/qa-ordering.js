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
  const letters=()=>tab.locator('#tiles b').allTextContents();
  await tab.click('[aria-label="Move A later"]');assert.deepEqual(await letters(),['B','A','C','D']);
  await tab.click('#check');assert.match(await tab.innerText('#solution'),/You chose B/);
  await tab.click('#shuffle');assert.deepEqual(await letters(),['A','B','C','D']);
  await tab.click('#predict');
  const seen=await tab.evaluate(()=>{
    let n=0;
    function choose(f,opt){f.value=opt;f.onchange()}
    for(let c of [...panel.options]){
      choose(panel,c.value);mode='model';
      for(let x of [...model.options])for(let y of [...policy.options])for(let z of [...vectors.options]){
        choose(model,x.value);choose(policy,y.value);choose(vectors,z.value);
        if($('#tiles').children.length!==4||!same(guess(),order))throw Error('Unexpected configuration');
        n++;
      }
    }
    return n;
  });
  assert.equal(seen,72);
  await tab.click('#real');assert.match(await tab.innerText('#solution'),/Start positions/);
  await tab.selectOption('#panel','Contiguous');await tab.selectOption('#model','Ordered');
  await tab.click('#correct');assert.match(await tab.innerText('#solution'),/Exact match/);
  await tab.click('#incorrect');assert.match(await tab.innerText('#solution'),/Different order/);
  await tab.selectOption('#family','dense');
  for(let p of ['Gap','Sentence','Contiguous']){
    await tab.selectOption('#panel',p);await tab.click('#predict');
    for(let k of ['Full','Inside','Boundary','Pairs','PairsInside']){
      await tab.selectOption('#model',k);
      assert.match(await tab.innerText('#solution'),/0.00 above the lowest/);
      assert.match(await tab.innerText('#solution'),/Tree · Split/);
    }
  }
  await tab.selectOption('#family','tree');
  assert.match(await tab.innerText('#solution'),/Dense · Full/);
  for(const width of [320,375,480,700,920,1440]){
    await tab.setViewportSize({width,height:720});
    assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  assert.deepEqual(errors,[]);console.log('Passed',seen,'ordering settings');
 } finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
