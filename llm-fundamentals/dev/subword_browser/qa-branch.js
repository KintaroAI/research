// Offline Chromium checks. Usage: node qa-branch.js branches.html
// Optional env vars: SHOTS=1 WIDTHS=320,375,768,1280
const assert = require('node:assert/strict');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const {chromium} = require('playwright');

async function recount(page) {
  // Exercise the actual controls and read the resulting 24 order labels. Never call a model.
  const checks = await page.evaluate(() => {
    const data = JSON.parse(document.getElementById('records').textContent);
    const set = (id,value) => {
      const node = document.getElementById(id);
      node.value = value;
      node.dispatchEvent(new Event('change'));
    };
    const result = [];
    for (const [model,arm] of Object.entries(data.arms)) {
      set('model',model);
      for (const button of document.querySelectorAll('button[data-method]')) {
        button.click();
        const method = button.dataset.method;
        let exact = 0, hit = 0, total = 0, ties = 0;
        for (let g=0; g<42; g++) {
          set('group',g);
          for (let j=0; j<8; j++) {
            set('pair',j);
            const word = document.querySelector('#query mark').textContent.trim();
            if (word !== data.animals[j]) throw Error('Query marker drift '+g+' '+j);
            for (const item of document.querySelectorAll('#orders button')) {
              total++;
              if (item.className === 'win') exact++;
              if (['win','partial'].includes(item.className)) hit++;
              if (item.className === 'tie') ties++;
            }
          }
        }
        result.push({model,method,total,ties,exact,hit,want:arm.rates[method]});
      }
    }
    return result;
  });
  assert.equal(checks.length,12);
  for (const {model,method,total,ties,exact,hit,want} of checks) {
    const label=model+' '+method;
    assert.equal(total,8064,label+' query count');
    assert.equal(ties,0,label+' has ties. Recheck credit separately before display.');
    assert.ok(Math.abs(exact/total-want.joint)<1e-12,label+' exact returns');
    assert.ok(Math.abs(hit/total-want.address)<1e-12,label+' matches');
  }
  console.log('Recounted 96,768 decisions across 12 model and search combinations.');
}

async function checkViewport(browser,url,width,shots,first) {
  const context = await browser.newContext({viewport:{width,height:900},deviceScaleFactor:1,offline:true});
  try {
    const page = await context.newPage();
    page.setDefaultTimeout(4500);
    const errors = [];
    page.on('request',r => { if (r.url().split('#')[0] !== url) errors.push('unexpected request '+r.url()); });
    page.on('pageerror',e => errors.push(e.message));
    page.on('console',m => {if (m.type()==='error') errors.push(m.text());});
    const text = css => page.locator(css).textContent();
    const check = async (name,selector) => {
      const overflow = await page.evaluate(() => {
        const failures = [];
        if (document.documentElement.scrollWidth > innerWidth+1) failures.push('page');
        for (const el of document.querySelectorAll('.sheet,.branch,.story,.leaf,.mode button,.orders button')) {
          if (el.clientWidth && el.scrollWidth>el.clientWidth+1) failures.push(el.id||el.className);
        }
        return failures;
      });
      assert.deepEqual(overflow,[],width+' '+name+' overflow');
      assert.deepEqual(errors,[],width+' '+name+' browser errors');
      if (shots && selector) {
        await page.evaluate(sel => document.querySelector(sel).scrollIntoView({block:'start'}),selector);
        await page.screenshot({path:'.run/branch-'+name+'-'+width+'.png'});
      }
    };
    const preset = async i => {
      const link = page.locator('#examples a').nth(i);
      const hash = await link.getAttribute('href');
      await link.click();
      await page.waitForFunction(h => document.getElementById('bookmark').hash === h,hash);
    };
    await page.goto(url);
    assert.equal(await page.locator('a[href="index.html"]').count(),2);
    assert.equal(await page.locator('#orders button').count(),24);
    assert.equal(await page.locator('#group option').count(),42);
    assert.equal(await page.locator('#pair option').count(),8);
    assert.equal(await page.locator('#order option').count(),24);
    assert.equal(await page.locator('#model option').count(),3);
    assert.equal(await text('#query mark'),'dog');
    assert.equal(await text('.leaf.target.chosen .kind'),'puppy');
    assert.equal(await text('.leaf.chosen .measure'),'+0.357');
    assert.equal(await text('#original'),await text('#recovered'));
    assert.equal(await text('#original'),await text('#separate'));
    assert.equal(await text('#root-count'),'16/16 unchanged');
    assert.match(await text('#stability'),/24 of 24/);
    assert.equal(await text('#results tr.active td:nth-child(2)'),'50.31%');
    assert.equal(await text('#results tr.active td:nth-child(3)'),'31.72%');
    await check('start','header');
    await page.locator('[data-method="Greedy"]').focus();
    await page.keyboard.press('Enter');
    assert.equal(await text('.leaf.chosen .kind'),'pony');
    assert.equal(await text('.leaf.target .measure'),'—');
    assert.equal(await page.locator('.leaf.pass').count(),2);
    assert.equal(await text('.branch.toprank .halfhead .measure'),'+0.187');
    assert.equal(await text('#results tr.active td:nth-child(3)'),'27.48%');
    assert.match(await text('#stability'),/in 0 of 24/);
    await check('early','.query');
    await page.click('#focus-slot');
    assert.equal(await text('#original mark'),'puppy');
    assert.match(await text('#inspect-note'),/skipped/);
    await page.click('#alternate');
    assert.equal(await text('.leaf.chosen .kind'),'puppy');
    await page.click('.leaf:last-child >> nth=1');
    assert.equal(await text('#original mark'),'pony');
    assert.equal(await text('#root-count'),'15/16 unchanged');
    await page.click('[data-method="Stored"]');
    assert.equal(await page.locator('.halfhead:visible').count(),0);
    assert.equal(await text('#results tr.active td:nth-child(3)'),'44.64%');
    assert.match(await text('#root'),/4,096 bytes/);
    await check('stored','.query');
    await page.click('[data-method="Retyped"]');
    assert.equal(await page.locator('.halfhead:visible').count(),2);
    assert.equal(await text('#results tr.active td:nth-child(3)'),'31.01%');
    await preset(0);
    assert.match(await text('#verdict'),/^Miss/);
    await preset(1);
    assert.equal(await text('#original mark'),'kitten');
    assert.equal(await text('#recovered mark'),'branch');
    assert.equal(await text('#separate mark'),'kitten');
    assert.equal(await page.locator('#orders .win').count(),9);
    assert.equal(await page.locator('#orders .partial').count(),15);
    await page.click('#token-details summary');
    assert.equal(await page.locator('#token-body tr').count(),16);
    assert.equal(await page.locator('#token-body td.changed').count(),1);
    await check('kitten','#compare');
    await preset(2);
    assert.equal(await text('.leaf.chosen .kind'),'rabbit');
    await page.click('#alternate');
    assert.match(await text('#verdict'),/^Miss/);
    await preset(3);
    assert.equal(await page.locator('#orders .win').count(),16);
    await page.locator('#orders .loss').first().click();
    assert.match(await text('#verdict'),/^Miss/);
    assert.equal(await page.locator('#orders .loss[aria-pressed=true]').count(),1);
    await check('orders','#orders-section');
    await preset(4);
    assert.equal(await text('#root-count'),'0/16 unchanged');
    assert.ok(await page.locator('#companion-line').isVisible());
    assert.equal(await text('#companion'),await text('#original'));
    assert.equal(await page.inputValue('#score-model'),'Next');
    await check('lost','#compare');
    await page.selectOption('#score-model','Mean');
    assert.equal(await page.inputValue('#model'),'Mean');
    assert.ok(!await page.locator('#companion-line').isVisible());
    await page.selectOption('#group','41');
    await page.selectOption('#pair','7');
    await page.selectOption('#order','23');
    await page.locator('.leaf').first().click();
    assert.equal(await text('#query mark'),'pony');
    assert.equal(await text('#original mark'),'horse');
    const link = await page.locator('#bookmark').getAttribute('href');
    const saved = await text('#compare');
    await page.selectOption('#pair','0');
    await page.goto(url+link);
    await page.waitForFunction(hash => document.getElementById('bookmark').hash === hash,link);
    assert.equal(await text('#compare'),saved);
    await page.evaluate(()=>document.querySelectorAll('details').forEach(d=>d.open=true));
    await check('results','#findings');
    await page.goto(url+'#case?m=__proto__&r=336&o=100&p=constructor&s=%3Cimg%3E');
    await page.waitForFunction(()=>document.getElementById('model').value==='Both');
    assert.equal(await text('#query mark'),'dog');
    assert.equal(await page.locator('img,iframe,form').count(),0);
    await check('invalid');
    if (first) {
      await recount(page);
      await check('all');
    }
    console.log(width+'px passed');
  } finally {
    await context.close();
  }
}

(async()=>{
  assert.ok(process.argv[2],'Pass the generated HTML path');
  const url = pathToFileURL(process.argv[2]).href;
  assert.ok(fs.statSync(process.argv[2]).size<5000000,'Size budget exceeded');
  const shots = process.env.SHOTS==='1';
  if (shots) fs.mkdirSync('.run',{recursive:true});
  const widths = (process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number);
  const browser = await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking','--disable-component-update']});
  try {
    const noJS = await browser.newPage({javaScriptEnabled:false,offline:true,viewport:{width:320,height:900}});
    await noJS.goto(url);
    assert.ok(!await noJS.locator('#case').isVisible());
    assert.equal(await noJS.locator('#results tr').count(),7);
    assert.match(await noJS.locator('#findings').textContent(),/31.72%/);
    await noJS.close();
    for (const [i,width] of widths.entries()) await checkViewport(browser,url,width,shots,i===0);
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1;});
