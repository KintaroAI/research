// Optional offline Playwright checks for the natural text browser.
const assert=require('node:assert/strict');
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
(async()=>{
  const input=pathToFileURL(process.argv[2]).href;
  const shots=process.env.SHOTS==='1';
  if(shots)fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking','--disable-component-update']});
  try{
    for(const width of (process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number)) {
      const page=await browser.newPage({viewport:{width,height:920}});
      const errors=[];
      page.setDefaultTimeout(4000);
      page.on('pageerror',e=>errors.push(e.stack));
      page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push(r.url())});
      await page.context().setOffline(true);
      await page.goto(input);
      const has=async id=>await page.locator('#'+id).count();
      const set=(name,index)=>page.selectOption('#'+name,{index});
      const go=async key=>{
        const link=page.locator('nav a[href="#'+key+'"]');
        if(await link.count())await link.click();
        else await page.evaluate(key=>location.hash=key,key);
        await page.waitForSelector('#'+key,{state:'visible'});
      };
      const check=async label=>{
        assert.deepEqual(errors,[]);
        const outcome=await page.evaluate(()=>{
          const over=Array.from(document.querySelectorAll('.tablewrap')).filter(
             n=>n.clientWidth&&n.scrollWidth>n.clientWidth+1).map(n=>n.getAttribute('aria-label'));
          return {wide:document.documentElement.scrollWidth-window.innerWidth,over};
        });
        assert(outcome.wide<=1,label+': page overflows '+JSON.stringify(outcome));
        assert.deepEqual(outcome.over,[],label+' overflow');
      };
      const shot=async (name,key=name)=>{
        await check(name);
        if(!shots)return;
        if(key)await page.locator('#'+key).evaluate(el=>el.scrollIntoView({block:'start'}));
        await page.screenshot({path:'.run/nat-'+name+'-'+width+'.png'});
      };
      await shot('start',null);
      const combined=await page.locator('body.natural-combined').count();
      if(combined)await go('lookup');
      await shot('lookup');
      if(await has('problem')) {
        assert.equal(await page.locator('#episode option').count(),128);
        assert.equal(await page.locator('.natural-candidate').count(),2);
        assert.equal(await page.locator('.natural-candidate.target').count(),1);
        assert((await page.locator('#lookup-example').textContent()).includes('hide and seek'));
        await shot('pair','lookup-example');
        const names=await page.locator('#search-method option').allTextContents();
        for(let j=0;j<names.length;j++) {
          await set('search-method',j);
          assert((await page.locator('.search-status').textContent()).includes(names[j]));
          await check(names[j]);
        }
        for(const label of ['F284 · Synopsis','F289 · Both']) {
          if(!names.includes(label))continue;
          await set('search-method',names.indexOf(label));
          const first=page.locator('.natural-candidate.chosen').first();
          assert((await first.locator('.decoded-head').first().textContent()).includes(label));
          if(names.includes('Mean · Open')){
            assert((await first.locator('.decoded-head').last().textContent()).includes('Frozen Mean'));
            await first.locator('summary.decoded-head').click();
            assert.equal(await first.locator('.decoded .natural-text:visible').count(),2);
          }
          await shot(label.slice(0,4)+'-key','lookup-example');
          await set('search-method',names.indexOf(label+' · root'));
          await set('problem',2);
          await set('episode',511);
          await set('direction',1);
          assert((await page.locator('.search-status').textContent()).includes(label+' · root'));
          await set('problem',0);
          await set('episode',0);
          await set('direction',0);
          await set('source',0);
        }
        if(names.includes('Mean · Open')) {
          await set('search-method',names.indexOf('Mean · Open'));
          assert.equal(await page.locator('#lookup-example .child-note').count(),2);
          assert.equal(await page.locator('#lookup-example .decoded').count(),2);
          assert.equal(await page.locator('.natural-candidate.target strong').first().textContent(),'B');
          assert.equal(await page.locator('.natural-candidate.chosen strong').first().textContent(),'D');
          assert.equal(await page.locator('.natural-candidate.chosen .decoded .change').count(),0);
          assert.equal(await page.locator('.natural-candidate.chosen .decoded .natural-text').textContent(),
                       await page.locator('.natural-candidate.chosen > .natural-text').textContent());
          await set('search-method',names.indexOf('Character trigrams'));
          assert.equal(await page.locator('.natural-candidate.chosen strong').first().textContent(),'B');
          if(names.includes('F283 · Synopsis')){
            await set('search-method',names.indexOf('F283 · Synopsis'));
            await shot('supervised','lookup-example');
            assert((await page.locator('.search-status').textContent()).includes('59.67%'));
            assert((await page.locator('.natural-candidate.chosen').first().textContent()).includes('Opened text · Mean'));
          }
          await set('search-method',names.indexOf('Mean · Open'));
        }
        await set('episode',8);
        await set('source',2);
        await shot('nine','lookup-example');
        await shot('choices','lookup-comparison');
        await set('problem',1);
        assert.equal(await page.locator('.natural-candidate').count(),4);
        await set('direction',1);
        await set('source',3);
        assert((await page.locator('#lookup-example .natural-query').textContent()).includes('Story D'));
        await shot('reverse','lookup-example');
        await set('problem',2);
        assert.equal(await page.locator('#episode option').count(),512);
        await set('episode',511);
        await page.locator('[data-for="episode"][data-step="1"]').click();
        assert.equal(await page.locator('#episode').inputValue(),'0');
        await page.locator('[data-for="episode"][data-step="-1"]').click();
        assert.equal(await page.locator('#episode').inputValue(),'511');
        await page.locator('#lookup-comparison button').first().click();
        assert.equal(await page.locator('#lookup-example .decoded').count(),0);
        await check('random reverse');
        const link=await page.locator('#lookup .bookmark').first().getAttribute('href');
        const prior=await page.locator('#lookup-example').textContent();
        await set('problem',0);
        await page.evaluate(link=>location.hash=link,link);
        await page.waitForFunction(s=>document.getElementById('lookup-example').textContent===s,prior);
        await check('restore bookmark');
      }
      if(await has('reader-fit')){
        await go('retention');
        await shot('retention');
        await shot('reader-output');
        for(let i=0;i<await page.locator('#reader-fit option').count();i++){
          await set('reader-fit',i);
          await set('reader-row',i%8);
          assert.equal(await page.locator('.reader-outputs article').count(),4);
          await set('reader-source',1);
          assert.equal(await page.locator('.reader-outputs article').count(),2);
          const link=await page.locator('#retention .bookmark').getAttribute('href');
          await set('reader-source',0);
          await page.evaluate(link=>location.hash=link,link);
          await page.waitForFunction(()=>document.getElementById('reader-source').value==='1');
          await set('reader-source',0);
        }
        await page.locator('#retention details').evaluateAll(nodes=>nodes.forEach(d=>d.open=true));
        await check('reader controls and tables');
        const label=await page.locator('#reader-fit option:checked').textContent();
        if(await page.locator('#reader-match').isVisible()){
          await page.locator('#reader-match').click();
          await page.waitForFunction(label=>document.querySelector('.search-status').textContent.includes(label),label);
          await check('return to gallery');
        }
      }
      for(const name of ['scores','benchmark','training','bridge','evidence']) {
        await go(name);
        await page.locator('#'+name+' details').evaluateAll(nodes=>nodes.forEach(d=>d.open=true));
        await shot(name);
        for(const id of ['animal-case','matched-row']){
          if(!(await page.locator('#'+id).isVisible()))continue;
          const n=await page.locator('#'+id+' option').count();
          for(let i=0;i<n;i++)await set(id,i);
          await check(id);
        }
      }
      await page.evaluate(()=>location.hash='f278');
      await page.waitForSelector('#f278',{state:'visible'});
      if(await has('problem')){
        await page.locator('#f278 span a').click();
        await page.waitForSelector('#lookup',{state:'visible'});
      }
      assert.deepEqual(errors,[]);
      await page.close();
      const fallback=await browser.newPage({javaScriptEnabled:false,viewport:{width,height:960}});
      await fallback.context().setOffline(true);
      await fallback.goto(input);
      assert.equal(await fallback.locator('.live:visible').count(),0);
      assert.equal(await fallback.locator('#scores:visible').count(),1);
      await fallback.close();
      console.log(width,'px passed',combined?'combined':'standalone');
    }
  } finally {await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
