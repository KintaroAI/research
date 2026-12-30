// Optional offline checks. WIDTHS=375,1280 SHOTS=1 node qa-depth.js combined-depth.html
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');

(async()=>{
  const input=pathToFileURL(process.argv[2]).href;
  const shots=process.env.SHOTS==='1';
  if(shots)fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:[
    '--disable-gpu','--disable-background-networking','--disable-component-update']});
  try {
    for(const width of (process.env.WIDTHS||'320,375,430,650,768,830,940,1280,1440').split(',').map(Number)) {
      const page=await browser.newPage({viewport:{width,height:1024}});
      const errors=[];
      page.on('pageerror',e=>errors.push(e.stack));
      page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push(r.url())});
      page.setDefaultTimeout(4000);
      await page.context().setOffline(true);
      await page.goto(input+'#storage');
      const has=async id=>await page.locator('#'+id).count();
      const set=(name,index)=>page.selectOption('#'+name,{index});
      const go=async id=>{
        const link=page.locator('nav a[href="#'+id+'"]');
        if(await link.count())await link.click();
        else await page.evaluate(id=>location.hash=id,id);
        await page.waitForSelector('#'+id,{state:'visible'});
        await page.locator('#'+id).evaluate(n=>n.scrollIntoView({block:'start'}));
      };
      const check=async title=>{
        assert.deepEqual(errors,[]);
        const metrics=await page.evaluate(()=>{
          const over=Array.from(document.querySelectorAll('[data-chapter="storage"] .tablewrap, #span-rows button, .next-option, .storage-card'))
            .filter(n=>n.clientWidth&&n.scrollWidth>n.clientWidth+1)
            .map(n=>[n.getAttribute('aria-label')||n.className,n.scrollWidth-n.clientWidth]);
          return {wide:document.documentElement.scrollWidth-window.innerWidth,over};
        });
        assert(metrics.wide<=1,title+' · page overflow '+JSON.stringify(metrics));
        assert.deepEqual(metrics.over,[],width+' · '+title+' overflow');
      };
      const shot=async (id,suffix='')=>{
        await check(id);
        if(!shots)return;
        await page.locator('#'+id).evaluate(n=>n.scrollIntoView({block:'start'}));
        await page.screenshot({path:'.run/depth-'+id+suffix+'-'+width+'.png'});
      };
      const bookmark=async (id,selector,changeTo)=>{
        const choice=await page.inputValue('#'+selector);
        const link=await page.getAttribute('#'+id+' a.bookmark','href');
        assert(link.startsWith('#'+id+'?'));
        await set(selector,changeTo);
        await page.evaluate(link=>location.hash=link,link);
        await page.waitForFunction(({selector,choice})=>document.getElementById(selector).value===choice,{selector,choice});
        await check(id+' bookmark');
      };
      const finished=[];
      await go('storage');
      assert.equal(await page.locator('nav a').count(),8);
      assert.equal(await page.locator('nav a[aria-current]').textContent(),'Storage');
      assert.equal(await page.locator('.chapter:visible').count(),1);
      await shot('storage');
      if(await has('long-row')){
        assert.equal(await page.locator('.span-button').count(),6);
        assert.equal(await page.locator('.span-chunks').count(),63);
        assert.equal(await page.locator('.span-leaf').count(),192);
        assert.equal(await page.locator('.span-button[aria-pressed=true]').count(),1);
        assert((await page.locator('#long-text').innerText()).length>300);
        await shot('long-text');
        const initial=await page.locator('#long-text').innerText();
        await page.locator('.span-button').nth(2).click();
        assert.equal(await page.inputValue('#long-span'),'2');
        assert((await page.locator('#long-status').innerText()).includes('8,192 bytes'));
        await page.locator('button[data-for=long-row][data-step="1"]').click();
        assert.notEqual(await page.locator('#long-text').innerText(),initial);
        await set('long-window',4);
        assert((await page.locator('#long-text').innerText()).includes('193–256'));
        assert((await page.locator('#long-text').innerText()).includes('/ 64 correct'));
        for(let i=0;i<4;i++)await set('long-state',i);
        if(await page.locator('#long-reader option').count()>1)await set('long-reader',1);
        await bookmark('storage','long-state',0);
        finished.push('depth');
      }
      await go('rates');
      await shot('rates');
      if(await has('rate-reader')){
        const options=await page.locator('#rate-reader option').allTextContents();
        assert(options.includes('Hybrid')&&options.includes('Trit'));
        await shot('rate-status');
        const before=await page.innerText('#rate-text');
        await page.locator('button[data-for=rate-row][data-step="-1"]').click();
        assert.notEqual(await page.innerText('#rate-text'),before);
        for(let i=0;i<options.length;i++)await set('rate-reader',i);
        assert.equal(await page.locator('#rate-price .storage-bar').count(),0);
        await set('rate-reader',options.indexOf('Trit'));
        await bookmark('rates','rate-reader',0);
        finished.push('rates');
        if(await page.locator('#rate-price .storage-bar').count()){
          assert.equal(await page.locator('#rate-price .storage-bar').count(),2);
          await shot('rate-price');
          finished.push('repair');
        }
      }
      await go('repair');
      await shot('repair');
      await go('context');
      await shot('context');
      if(await has('next-step')){
        const options=await page.locator('#next-reader option').allTextContents();
        assert.equal(await page.locator('#next-targets button').count(),16);
        assert.equal(await page.locator('#next-options .next-option').count(),6);
        assert((await page.innerText('#next-options')).includes('Last 62 exact'));
        await shot('next-targets');
        await page.locator('#next-targets button').nth(9).click();
        assert.equal(await page.inputValue('#next-step'),'9');
        assert.equal(await page.locator('#next-targets .revealed').count(),9);
        assert.equal(await page.locator('#next-targets [aria-pressed=true]').count(),1);
        await set('next-row',7);
        for(const k of ['Last 1 exact','Hybrid','Trit','Hybrid + 8'])await set('next-reader',options.indexOf(k));
        await bookmark('context','next-step',0);
        finished.push('prediction');
      }
      await page.evaluate(()=>document.querySelectorAll('[data-chapter="storage"] details').forEach(n=>n.open=true));
      await check('expanded tables');
      for(const id of ['tree','lookup','compact','evidence','storage'])await go(id);
      await check('switch chapters');
      assert.equal(await page.locator('.chapter:visible').count(),1);
      console.log(width,'✓',...finished);
      await page.close();
    }
    const fallback=await browser.newPage({javaScriptEnabled:false});
    await fallback.context().setOffline(true);
    await fallback.goto(input);
    assert.equal(await fallback.locator('.chapter:visible').count(),8);
    assert.equal(await fallback.locator('.storage-widget:visible').count(),0);
    console.log('No-script fallback ✓');
    await fallback.close();
  } finally {
    await browser.close();
  }
})().catch(err=>{console.error(err);process.exitCode=1});
