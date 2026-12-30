// Optional. SHOTS=1 WIDTHS=375,1280 node qa-edit.js edits.html
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
(async()=>{
  const file=pathToFileURL(process.argv[2]).href;
  const shots=process.env.SHOTS==='1';
  if(shots)fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking','--disable-component-update']});
  try{
    for(const width of (process.env.WIDTHS||'320,375,430,680,740,768,830,980,1280,1440').split(',').map(Number)){
      const page=await browser.newPage({viewport:{width,height:1080},offline:true});
      const errors=[];
      page.setDefaultTimeout(4000);
      page.on('pageerror',e=>errors.push(e.message));
      page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push(r.url())});
      await page.goto(file);
      const text=s=>page.locator(s).textContent();
      const count=s=>page.locator(s).count();
      const set=(id,v)=>page.selectOption('#'+id,String(v));
      async function checkpoint(section){
        assert.deepEqual(errors,[]);
        const info=await page.evaluate(()=>{
          const overflow=[...document.querySelectorAll('button, .group, .line, #totals, .box, .matrix, .card')]
            .filter(n=>n.clientWidth&&n.scrollWidth>n.clientWidth+1)
            .map(n=>[n.id||n.className,n.scrollWidth-n.clientWidth]);
          return [document.documentElement.scrollWidth-window.innerWidth,overflow];
        });
        assert(info[0]<=1,width+' page overflow '+section+' '+info);
        assert.deepEqual(info[1],[],width+' overflow '+section);
        if(!shots)return;
        await page.locator('#'+section).evaluate(e=>e.scrollIntoView());
        await page.screenshot({path:'.run/'+section+'-'+width+'.png'});
      }
      await checkpoint('top');
      assert.equal(await text('#sentence'),'Max found a girl in the woods.');
      const expected=['dog','dog','dog','bird','girl','park','cat','cat','cat'];
      for(let j=0;j<=8;j++){
        await page.locator('#steps button').nth(j).click();
        assert.equal(await text('#sentence'),'Max found a '+expected[j]+' in the woods.');
        assert.equal(await page.inputValue('#strength-slider'),String(j));
      }
      await page.focus('#strength-slider');
      await page.keyboard.press('ArrowLeft');
      assert.equal(await page.inputValue('#strength-slider'),'7');
      assert.equal(await text('#step-rate b'),'2,240 / 2,560');
      await page.click('[data-case="2328,8"]');
      assert.equal(await text('#sentence'),'Alex found his friend in the woods.');
      await page.click('[data-case="32,8"]');
      assert.equal(await text('#sentence'),'finally found a cat in the woods.');
      assert.equal(await count('#sentence .error'),1);
      const kateLink=await page.getAttribute('#edit-link','href');
      await set('pair',11);
      await set('place',1);
      await set('end',7);
      assert.equal(await text('#baseline'),'Kate found a small princess near school.');
      await page.evaluate(x=>location.hash=x,kateLink);
      await page.waitForFunction(()=>document.getElementById('pair').value==='0');
      assert.equal(await text('#baseline'),'Kate found a dog in the woods.');
      await checkpoint('edit');
      await page.click('[data-case="0,4"]');
      assert.equal(await count('#policies .line'),9);
      assert.equal(await text('#policies .line:nth-child(3) .phrase'),'Max found a house in the woods.');
      await checkpoint('transfer');
      for(const k of ['F259Mean','F259Vector','F263Mean','F263Vector','G4'])await set('reader',k);
      await set('mode','readers');
      assert.equal(await count('#policies .line'),5);
      await set('policy','Direct');
      assert.equal(await text('#policies .line:first-child .phrase'),'Max found a cat in the woods.');
      await checkpoint('word');
      assert.equal(await count('#occurrence option'),19);
      assert.equal(await text('#single tr:nth-child(3) td:nth-child(3)'),'·said ×');
      await page.click('[data-id="9451"]');
      assert.equal(await count('#occurrence option'),3);
      await page.selectOption('#occurrence',{index:2});
      const wordLink=await page.getAttribute('#word-link','href');
      await page.fill('#search','Fifi');
      assert.equal(await text('#focus-word'),'·Fifi · ID 5872');
      await page.fill('#search','8281');
      assert.equal(await text('#focus-word'),'·Kate · ID 8281');
      await page.fill('#search','<script>injection');
      assert(await page.isDisabled('#matches'));
      await page.evaluate(x=>location.hash=x,wordLink);
      await page.waitForFunction(()=>document.getElementById('matches').value==='9451');
      assert.equal(await page.locator('#occurrence').evaluate(el=>el.selectedIndex),2);
      await checkpoint('loss');
      assert.equal(await count('#lost-list option'),810);
      assert((await text('#totals')).includes('763 / 776'));
      await set('chain','Vector');
      assert.equal(await count('#lost-list option'),1041);
      await set('chain','Deep');
      assert.equal(await count('#lost-list option'),475);
      await set('chain','Mean');
      await set('band','hundreds');
      assert.equal(await count('#lost-list option'),611);
      await set('band','common');
      assert(await page.isDisabled('#inspect'));
      await page.click('#bars-thousands button');
      assert.equal(await count('#lost-list option'),811);
      const inspect=await page.inputValue('#lost-list');
      await page.click('#inspect');
      assert.equal(await page.inputValue('#matches'),inspect);
      if(await count('#repair')){
        await page.click('[data-id="8281"]');
        assert.equal(await count('#repair-rows tr'),10);
        assert.equal(await text('#repair-rows tr:first-child td:first-of-type'),'·said ×');
        await checkpoint('repair');
        await set('path','root');
        assert.equal(await text('#repair-rows tr:first-child td:first-of-type'),'·even ×');
        await page.click('#rescued');
        assert.equal(await text('#current-word'),'·boom · ID 6846');
        assert.equal(await text('#repair-rows tr:nth-child(6) td:first-of-type'),'·boom ✓');
        await page.click('#damaged');
        assert.equal(await text('#current-word'),'Polly · ID 6471');
        assert.equal(await text('#repair-rows tr:first-child td:first-of-type'),'Polly ✓');
        assert((await text('#repair-rows tr:nth-child(6) td:first-of-type')).includes('×'));
        await set('arm','Vector');
        await set('subset',4);
        assert((await text('#repair-label')).includes('2,048'));
      }
      await page.evaluate(()=>location.hash='#edit?row=65536&step=-1&policy=%3Cimg%20src=x%3E');
      await page.waitForFunction(()=>document.getElementById('strength-slider').value==='4');
      assert.equal(await count('img'),0);
      assert.deepEqual(errors,[]);
      await page.close();
      console.log('Passed',width);
    }
    const page=await browser.newPage({javaScriptEnabled:false,offline:true});
    await page.goto(file);
    assert(await page.locator('noscript').last().isVisible());
    assert(!await page.locator('#strength-slider').isVisible());
    assert((await page.locator('body').innerText()).includes('810 of 5,281'));
    console.log('Passed static fallback');
  }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
