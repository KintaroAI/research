// Optional Playwright QA for a complete F285 + F290 page. No network or model.
'use strict';
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const {pathToFileURL} = require('node:url');
const fs = require('node:fs');

(async()=>{
  const input=pathToFileURL(process.argv[2]||'meaning.html').href;
  const shots=process.env.SHOTS==='1';
  if(shots)fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:[
    '--disable-gpu','--disable-background-networking','--disable-component-update']});
  const errors=[];
  async function open(width,js=true){
    const page=await browser.newPage({viewport:{width,height:1024},javaScriptEnabled:js});
    page.on('pageerror',e=>errors.push(String(e.stack||e)));
    page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push(r.url())});
    page.on('console',item=>{if(item.type()==='error')errors.push(item.text())});
    page.setDefaultTimeout(5000);
    await page.context().setOffline(true);
    await page.goto(input);
    return page;
  }
  try{
    for(const width of (process.env.WIDTHS||'320,375,430,650,768,830,940,1280,1440').split(',').map(Number)){
      const page=await open(width);
      const txt=s=>page.locator(s).textContent();
      const texts=s=>page.locator(s).allTextContents();
      const n=s=>page.locator(s).count();
      const set=(id,value)=>page.selectOption('#'+id,{value:String(value)});
      const options=id=>page.locator('#'+id+' option').evaluateAll(a=>a.map(x=>x.value));
      const click=s=>page.locator(s).click();
      const navigate=async hash=>{
        await page.evaluate(hash=>{location.hash=hash},hash);
        await page.waitForSelector(hash.split('?')[0],{state:'visible'});
        await page.waitForFunction(v=>location.hash===v,hash);
      };
      const check=async place=>{
        assert.deepEqual(errors,[]);
        const dashboard=await page.evaluate(()=>{
          const all='.choice,.table,.fragment,.source,.controls,.edit,.status,.bar,.records,.breakdown,summary';
          const overflow=Array.from(document.querySelectorAll(all)).filter(x=>
            x.clientWidth>0&&x.scrollWidth>x.clientWidth+1).map(x=>[x.tagName,x.className,x.scrollWidth-x.clientWidth]);
          return {width:document.documentElement.scrollWidth-window.innerWidth,overflow};
        });
        assert(dashboard.width<=1,width+' · '+place+' page overflow '+dashboard.width);
        assert.deepEqual(dashboard.overflow,[],width+' · '+place+' element overflow');
      };
      const capture=async(target,key)=>{
        if(!shots)return;
        await page.locator(target).evaluate(n=>n.scrollIntoView({block:'start'}));
        await page.screenshot({path:'.run/'+key+width+'.png'});
      };
      assert.equal(await n('.chapter:visible'),1);
      assert.equal(await n('#handoffs:visible'),1);
      assert.equal(await n('a[href="index.html"]'),2);
      assert.match(await txt('#h-source'),/Today Tim gave a small dog to Tom/);
      assert.match(await txt('#h-source-head'),/Query Q2/);
      assert.match(await txt('#h-status'),/Synopsis chose P4 · Correct P2/);
      assert.match(await txt('#h-choices .target .line strong'),/^P2/);
      assert.match(await txt('#h-choices .target mark'),/Tom received a little puppy from Tim/);
      assert.match(await txt('#h-choices .chosen mark'),/Tim received a little puppy from Tom/);
      assert.equal(await n('#h-choices .choice'),2);
      assert.equal(await n('#h-choices details'),4);
      await check('handoff first');
      await capture('#example','example');
      const before=await texts('#h-choices .choice > .fragment');
      await click('#h-swap');
      assert.match(await txt('#h-source'),/Today Tom gave a small dog to Tim/);
      assert.match(await txt('#h-status'),/Synopsis chose P4 · Correct P4/);
      assert.match(await txt('#h-summary'),/stays the same/);
      assert.equal(await n('#h-choices .target.chosen'),1);
      assert.deepEqual(await texts('#h-choices .choice > .fragment'),before);
      await click('#h-choices .chosen details:first-of-type summary');
      assert.equal(await n('#h-choices .chosen details[open] .fragment:visible'),1);
      assert(await n('#h-choices .chosen details[open] .fragment .miss')>0);
      await check('readback');
      await set('h-method','Word');
      assert.match(await txt('#h-status'),/tied/);
      assert.equal(await n('#h-choices .chosen'),2);
      await set('h-method','Flipped');
      assert.equal(await n('#h-choices .target.chosen'),0);
      await set('h-method','Oracle');
      assert.equal(await n('#h-choices .target.chosen'),1);
      await set('h-direction',1);
      await set('h-noun',23);
      await set('h-actors',7);
      await set('h-voice',1);
      await set('h-mood',0);
      await set('h-position',3);
      await set('h-test','both');
      await set('h-view','repeat_event');
      assert.match(await txt('#h-source mark'),/At the park, Ted handed a little box to Adam/);
      assert.match(await txt('#h-choices .target mark'),/Today Adam got a small box from Ted/);
      assert.equal(await n('#h-choices .choice'),4);
      assert.equal(await n('#h-choices .target.chosen'),1);
      assert.match(await txt('#h-source-head'),/Event P.*16 tokens/);
      const hand=await page.getAttribute('#h-link','href');
      for(const view of await options('h-view')){
        await set('h-view',view);
        assert.match(await txt('#h-source-head'),/event/.test(view)?/16 tokens/:/64 tokens/);
        assert.equal(await n('#h-choices .chosen.target'),1);
        assert.match(await txt('#h-choices .target mark'),/repeat/.test(view)?/box/:/container/);
      }
      await set('h-test','object');
      assert.equal(await n('#h-choices .choice'),2);
      await set('h-direction',0);
      await set('h-view','main');
      await click('#h-swap');
      if(width===320||width===1280){
        for(const method of await options('h-method')){
          await set('h-method',method);
          assert.equal(await n('#h-choices .target'),1);
          assert(await n('#h-choices .chosen')>0);
          assert.doesNotMatch(await txt('#h-choices'),/NaN|undefined/);
        }
      }
      await page.locator('#handoffs details').evaluateAll(nodes=>nodes.forEach(n=>n.open=true));
      await check('handoff switches');
      await capture('#handoff-scores','handoff-scores');

      await click('nav a[href="#animals"]');
      await page.waitForSelector('#animals:visible');
      assert.equal(await n('.chapter:visible'),1);
      assert.equal(await n('#animals:visible'),1);
      assert.equal((await txt('#a-query mark')).trim(),'cat');
      assert.match(await txt('#a-status'),/Synopsis chose kitten · Correct kitten/);
      assert.equal(await n('#a-choices .choice'),4);
      assert.equal(await n('#a-choices .target.chosen'),1);
      assert.equal(await n('#a-choices details'),4);
      await capture('#neighbors','neighbors');
      await check('animal first');
      await set('a-source',7);
      await set('a-episode',41);
      assert.equal((await txt('#a-query mark')).trim(),'pony');
      assert.match(await txt('#a-source-head'),/Episode 42 · B → A · pony → horse/);
      await click('#a-swap');
      assert.equal((await txt('#a-query mark')).trim(),'horse');
      assert.match(await txt('#a-source-head'),/Episode 42 · A → B · horse → pony/);
      for(const edit of await options('a-edit')){
        await set('a-edit',edit);
        const words=(await texts('#a-choices .choice > .fragment mark')).map(x=>x.trim());
        assert.equal((await txt('#a-query mark')).trim(),edit==='neutral'?'pet':'horse');
        assert.deepEqual(words,edit==='neutral'?Array(4).fill('pet'):
              edit==='same'?['cat','dog','rabbit','horse']:['kitten','puppy','bunny','pony']);
        assert.equal(await n('#a-choices details'),edit==='intact'?4:0);
        assert.equal(await n('#a-fixed:visible'),edit==='fixed'?1:0);
        assert.equal(await n('#a-choices .target'),1);
        if(edit==='fixed'){
          for(let j=0;j<4;j++){
            await set('a-fixed',j);
            const context=await page.locator('#a-choices .fragment').evaluateAll(rows=>rows.map(row=>
              Array.from(row.childNodes).map(x=>x.tagName==='MARK'?'•':x.textContent).join('')));
            assert.equal(new Set(context).size,1);
          }
          await capture('#neighbors','fixed');
        }
      }
      await set('a-view','contrast');
      await set('a-method','Next');
      assert.equal(await n('#a-options:visible'),0);
      assert.equal(await n('#a-choices .choice'),2);
      assert.equal(await n('#a-choices .target'),1);
      assert.match(await txt('#a-status'),/Same family wins|Another family wins|families tie/);
      assert.equal((await txt('#a-choices .target mark')).trim(),'pony');
      assert.notEqual((await txt('#a-choices .choice:not(.target) mark')).trim(),'pony');
      const saved=await page.getAttribute('#a-link','href');
      const comparison=await txt('#a-choices');
      await capture('#neighbors','contrast');
      await check('animal contrast');
      if(width===320||width===1280){
        for(const method of await options('a-method')){
          await set('a-method',method);
          assert.equal(await n('#a-choices .target'),1);
          assert(await n('#a-choices .chosen')>0);
          assert.doesNotMatch(await txt('#a-choices'),/NaN|undefined/);
        }
      }
      await set('a-method','Synopsis3');
      await set('a-view','five');
      assert.equal(await n('#a-choices .choice'),5);
      assert.equal(await n('#a-choices details'),5);
      assert.match(await txt('#a-status'),/4 MiB dictionary/);
      assert.match(await txt('#a-choices .choice:first-child .line strong'),/^#1/);
      await page.locator('#animals details').evaluateAll(nodes=>nodes.forEach(n=>n.open=true));
      await check('animal nearest and tables');
      await capture('#neighbors','five');
      await capture('#family-scores','family-scores');
      await set('a-method','Trigram');
      await set('a-view','four');
      assert(await page.isDisabled('#a-edit'));
      assert.equal(await page.inputValue('#a-edit'),'intact');
      await set('a-episode',0);
      await click('#a-swap');
      for(const [source,word] of [[0,'kitten'],[5,'horse']]){
        await click('.presets a[href$="source='+source+'"]');
        await page.waitForFunction(s=>document.querySelector('#a-source').value===String(s)
             &&document.querySelector('#a-view').value==='five',source);
        const labels=(await texts('#a-choices .choice > .fragment mark')).map(x=>x.trim());
        assert.deepEqual(labels,Array(5).fill(word));
      }
      await click('.presets a[href$="source=1"]');
      await page.waitForFunction(()=>document.querySelector('#a-source').value==='1');
      assert.match(await txt('#a-status'),/Another family wins/);
      assert.equal(await n('#a-choices .target.chosen'),0);
      await set('a-source',0);
      await click('.presets a[href$="source=1"]');
      assert.equal((await txt('#a-query mark')).trim(),'dog');
      await check('animal shortcuts');
      await click('nav a[href="#evidence"]');
      await page.waitForSelector('#evidence:visible');
      await check('evidence');
      assert.equal(await n('#evidence .records a'),6);
      assert.equal(await n('#evidence:visible'),1);
      await navigate(hand);
      await page.waitForFunction(()=>document.querySelector('#h-method').value==='Oracle');
      assert.match(await txt('#h-source mark'),/At the park, Ted handed a little box to Adam/);
      assert.equal(await n('#h-choices .target.chosen'),1);
      await navigate(saved);
      await page.waitForFunction(()=>document.querySelector('#a-method').value==='Next');
      assert.equal(await txt('#a-choices'),comparison);
      await click('footer a[href="#top"]');
      await page.waitForFunction(()=>location.hash==='#top');
      assert.equal(await n('#animals:visible'),1);
      await check('restored');
      await page.close();
      console.log(width+' px · offline examples, controls, links, details and layout passed');
    }
    const plain=await open(375,false);
    assert.equal(await plain.locator('.chapter:visible').count(),3);
    assert.equal(await plain.locator('.live:visible').count(),0);
    assert.match(await plain.locator('body').textContent(),/49.87%/);
    await plain.close();
    assert.deepEqual(errors,[]);
    console.log('Static fallback and offline checks passed');
  }finally{
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
