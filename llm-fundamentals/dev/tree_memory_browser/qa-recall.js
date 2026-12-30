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
    assert.equal(await page.innerText('#present .big'),'0.01038 bits saved');
    assert.equal(await page.innerText('#absent .big'),'0.00019 extra bits');
    assert.match(await page.innerText('#absent'),/68 opened/);
    assert.match(await page.innerText('#present'),/104 raised/);
    assert.match(await page.innerText('#path'),/1,135 of 4,096/);
    assert.match(await page.innerText('#work'),/302 vector/);
    assert.equal(await page.locator('#example option').count(),7);
    assert.equal(await page.locator('#list button').count(),4);
    assert.equal(await page.locator('#tape button').count(),32);
    assert.match(await page.innerText('#summary'),/Opens #1, the original/);
    const initial=await page.innerText('#outcome');
    await page.locator('#list button').nth(1).click();
    assert.match(await page.innerText('#view'),/Other story · preview only/);
    assert.equal(await page.innerText('#outcome'),initial);
    await page.locator('#tape button').last().click();
    assert.match(await page.innerText('#surprise'),/Subword 32/);
    await page.locator('#reveal summary').click();
    assert((await page.innerText('#gap')).length>15);
    await page.selectOption('#example','1');
    assert.match(await page.innerText('#outcome'),/extra bits/);
    assert.match(await page.innerText('#summary'),/the original passage/);
    await page.selectOption('#example','3');
    assert.match(await page.innerText('#outcome'),/Refused/);
    await page.check('#forced');
    assert.match(await page.innerText('#outcome'),/If forced open.*bits saved/);
    await page.selectOption('#example','4');
    assert.equal(await page.getAttribute('#no','aria-pressed'),'true');
    assert.match(await page.innerText('#summary'),/source is missing/);
    assert.match(await page.innerText('#outcome'),/extra bits/);
    const sameQuery=await page.innerText('#query');
    await page.click('#yes');
    assert.equal(await page.innerText('#query'),sameQuery);
    await page.selectOption('#example','5');
    assert.match(await page.innerText('#outcome'),/bits saved/);
    await page.selectOption('#example','6');
    assert.match(await page.innerText('#outcome'),/Refused/);
    await page.check('#forced');
    assert.match(await page.innerText('#outcome'),/extra bits/);
    await page.selectOption('#mode','Price');
    assert.equal(await page.innerText('#absent .big'),'0.05973 extra bits');
    await page.selectOption('#size','384');
    assert.match(await page.innerText('#work'),/174 vector/);
    assert.deepEqual(await page.locator('#adjacency b').allTextContents(),['96.72%','96.02%','29.31%']);
    await page.locator('[data-n="32"]').click();
    assert.deepEqual(await page.locator('#adjacency b').allTextContents(),['100.00%','99.99%','90.30%']);
    await page.locator('[data-n="96"]').click();
    assert.deepEqual(await page.locator('#adjacency b').allTextContents(),['100.00%','100.00%','97.45%']);
    const total=await page.evaluate(()=>{
      let n=0;
      for (const elem of example.options){
        example.value=elem.value;example.onchange();
        for(const a of size.options)for(const b of lookup.options)for(const c of mode.options){
          size.value=a.value;lookup.value=b.value;mode.value=c.value;
          for(const pair of [['yes','present'],['no','absent']]){
            const [btn,location]=pair;
            document.getElementById(btn).click();
            const item=D.banks[a.value].lookup[b.value],ex=D.stories[+elem.value];
            const t=item.trials[+elem.value][location],use=c.value!=='Guard'||t.accepted;
            if(location==='absent'&&t.candidates.includes(ex.id))throw Error('Source leaked');
            const x=c.value==='First'?t.first:t.priced;
            const values=ex.suffix.map((score,i)=>use?score-x[i]:0);
            const gain=values.reduce((a,b)=>a+b)/32;
            const line=document.querySelector('#outcome').textContent;
            if(use&&!line.includes(Math.abs(gain).toFixed(5)))throw Error(line);
            if(use===line.includes('Refused'))throw Error(line);
            const cls=name=>document.querySelectorAll('#tape button.'+name).length;
            if(cls('good')!==values.filter(g=>g>1e-10).length)throw Error('Token benefit');
            if(cls('bad')!==values.filter(g=>g< -1e-10).length)throw Error('Token harm');
            if(document.getElementById('query').textContent!==ex.query)throw Error('Query changed');
            if(document.querySelectorAll('#list button[aria-pressed=true]').length!==1)throw Error('Preview');
            n++;
          }
        }
      }
      return n;
    });
    assert.equal(total,420);
    for(const width of [320,375,520,720,820,1180]){
      await page.setViewportSize({width,height:740});
      await page.selectOption('#example','4');
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    }
    assert.deepEqual(errors,[]);
    console.log('Verified 420 views, continuation colors, seven examples, joins, six viewport widths and offline access.');
  }finally{await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
