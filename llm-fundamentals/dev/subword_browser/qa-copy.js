// Node with Playwright. Run node qa-copy.js copy.html. Optional SHOTS=1 and WIDTHS=320,1280.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');

// Recount from the decoded data in Chromium independently of the UI's cached totals.
function recount(){
  const check=(ok,reason)=>{if(!ok) throw Error(reason)};
  check(truth.length===2048*64&&targets.length===7808,'truncated data');
  check(new Set(targets).size===7808,'duplicate marker');
  const panel=new Set(targets);
  check(truth.every(id=>panel.has(id)),'a passage subword cannot link to a marker');
  check(original[2].includes('boatman'),'initial passage');
  for(const [key,model] of Object.entries(data.models)){
    const {prediction,errors}=readers[key], stats=model.summary;
    let tokens=0,exact=0;
    for(let i=0;i<2048;i++){
      let misses=0;
      for(let j=i*64;j<(i+1)*64;j++){
        if(prediction[j]===truth[j]) tokens++;
        else misses++;
      }
      check(misses===errors[i],key+' sparse error count');
      if(!misses) exact++;
    }
    check(tokens===stats.correct&&exact===stats.exact,key+' passage totals');
    for(const name of ['leaf','old','root','fresh']){
      const readings=banks[key][name==='fresh'?'leaf':name];
      const hits=targets.filter((id,i)=>readings[i]===id&&(name!=='fresh'||primary[i])).length;
      check(hits===stats[name],key+' '+name+' marker totals');
    }
  }
  check(targets.filter((id,i)=>banks.F259.old[i]===id).length===5849,'F259 old marker count');
  return Object.keys(data.models);
}

async function verify(browser,url,width,shots){
  const page=await browser.newPage({viewport:{width,height:960}});
  const issues=[];
  page.setDefaultTimeout(5000);
  page.on('pageerror',e=>issues.push(e.message));
  page.on('console',m=>{if(m.type()==='error') issues.push(m.text())});
  page.on('request',r=>{if(r.url()!==url) issues.push('unexpected request '+r.url())});
  await page.context().setOffline(true);
  await page.goto(url);
  const text=sel=>page.locator(sel).textContent();
  const fill=(sel,q)=>page.locator(sel).fill(q);
  const select=(sel,q)=>page.locator(sel).selectOption(q);
  const click=sel=>page.locator(sel).click();
  async function inspect(label,selector){
    assert.deepEqual(issues,[],label);
    const sizes=await page.evaluate(()=>[document.documentElement,...document.querySelectorAll('table,canvas,.workspace,.sample')].
      filter(el=>el.clientWidth>0&&el.scrollWidth>el.clientWidth+1).map(el=>[el.id||el.tagName,el.clientWidth,el.scrollWidth]));
    assert.deepEqual(sizes,[],label+' overflow at '+width);
    if(!shots) return;
    if(selector) await page.locator(selector).evaluate(el=>el.scrollIntoView({block:'start'}));
    await page.screenshot({path:'.run/copy-'+label+'-'+width+'.png'});
  }
  const counts=()=>page.locator('#filters button b').allTextContents();
  const keys=await page.evaluate(recount);
  const dual=keys.includes('Dual');
  assert.deepEqual(keys,['Mean','Uniform','Four','Eight',...(dual?['Dual']:[])]);
  assert.deepEqual(await counts(),['842','22','183','1,001','2,048']);
  assert.equal(await text('#where'),'Passage 3');
  assert.equal(await text('#result'),'Repaired');
  assert.equal(await text('#text .bad'),' anymore');
  assert.equal(await text('#text .fixed'),'man');
  assert.equal(await text('#target'),'·Kate · #8281');
  assert.equal(await text('#context mark'),' Kate');
  assert.equal(await text('#answers tr:nth-child(5) td:nth-child(3) small'),'#1122');
  await inspect('overview');
  await inspect('passages','#passage .workspace');
  await click('#changes button');
  assert.match(await text('#target'),/#1786$/);
  assert.equal(await text('#count'),'1 of 1');
  await click('#next');
  assert.equal(await text('#counter'),'2 of 842');
  await click('#prev');
  assert.equal(await text('#where'),'Passage 3');
  await click('[data-scope="lost"]');
  assert.equal(await text('#counter'),'1 of 22');
  assert.equal(await text('#result'),'Lost');
  const firstLoss=await text('#where');
  await click('#swap');
  assert.equal(await text('#where'),firstLoss);
  assert.equal(await text('#result'),'Repaired');
  assert.deepEqual(await counts(),['22','842','183','1,001','2,048']);
  await click('#swap');
  await click('[data-scope="miss"]');
  assert.equal(await text('#result'),'Both missed');
  await click('[data-scope="exact"]');
  assert.equal(await text('#result'),'Both exact');
  assert.equal(await page.isVisible('#differences'),false);
  await click('[data-scope="all"]');
  await fill('#find','nO-VaLiD-PhRaSe');
  assert.equal(await page.isVisible('#empty'),true);
  assert.equal(await page.isDisabled('#next'),true);
  await fill('#find','BOATMAN');
  assert.equal(await text('#where'),'Passage 3');
  await fill('#jump','2048');
  await page.press('#jump','Enter');
  assert.equal(await text('#where'),'Passage 2,048');
  await click('#next');
  assert.equal(await text('#where'),'Passage 1');
  await page.press('#map','ArrowDown');
  assert.equal(await text('#where'),'Passage 65');
  await page.press('#map','ArrowRight');
  assert.equal(await text('#where'),'Passage 66');
  await page.locator('#map').click({position:{x:1,y:1}});
  assert.equal(await text('#where'),'Passage 1');
  await click('[data-reader="Four"]');
  assert.deepEqual((await counts()).slice(0,2),['672','46']);
  await select('#base','Uniform');
  assert.deepEqual((await counts()).slice(0,2),['536','56']);
  await select('#reader','Eight');
  assert.deepEqual((await counts()).slice(0,2),['700','26']);
  await click('[data-reader="Uniform"]');
  assert.equal(await page.inputValue('#base'),'Eight');
  assert.equal(await page.inputValue('#reader'),'Uniform');
  await click('#kate');
  await inspect('markers','#lookup');
  await fill('#word','#10000');
  assert.equal(await text('#count'),'No matches');
  assert.equal(await page.isVisible('#item'),false);
  await fill('#word','kAtE');
  assert.match(await text('#count'),/^1 of \d+$/);
  await fill('#word','#9451');
  assert.equal(await text('#target'),'Kate · #9451');
  await select('#group','overlap');
  assert.equal(await text('#count'),'1 of 588');
  const marker=await text('#target');
  await click('#showPassage');
  assert.equal(await page.locator('#text .highlight').count(),3);
  assert.equal(await page.locator('#text .highlight').first().textContent(),await text('#context mark'));
  await click('#backToMarker');
  assert.equal(await text('#target'),marker);
  assert.equal(await page.evaluate(()=>first[found[item]]===768*row+first[found[item]]%768),true);
  await select('#group','lost');
  assert.match(await text('#count'),/^1 of [1-9]\d+$/);
  await select('#group','miss');
  assert.equal(await text('#count'),'1 of 1');
  assert.match(await text('#target'),/#2201$/);
  await select('#group','root');
  assert.equal(await text('#count'),'1 of 324');
  await click('#back');
  assert.equal(await text('#count'),'324 of 324');
  await click('#forward');
  assert.equal(await text('#count'),'1 of 324');
  await select('#group','all');
  assert.equal(await text('#count'),'1 of 7,808');
  if(dual){
    await click('#dual summary');
    assert.equal(await page.locator('#dual li.pass').count(),5);
    await inspect('dual','#dual');
    await click('#showRare');
    assert.equal(await text('#count'),'1 of 126');
    await click('#showLoss');
    assert.equal(await text('#count'),'1 of 2');
    for(let i=0;i<2;i++){
      assert.equal(await page.locator('#answers tbody tr:first-child td.yes').count(),1);
      assert.equal(await page.locator('#answers tbody tr:last-child td:nth-child(3).no').count(),1);
      await click('#forward');
    }
    await select('#group','dual');
    assert.equal(await text('#count'),'1 of 7,691');
    await select('#group','still');
    assert.equal(await text('#count'),'1 of 81');
    await click('#compareDual');
    assert.equal(await page.inputValue('#base'),'Eight');
    assert.equal(await page.inputValue('#reader'),'Dual');
    assert.deepEqual((await counts()).slice(0,2),['103','159']);
    assert.equal(await text('#result'),'Lost');
  } else {
    assert.equal(await page.locator('#dual').count(),0);
  }
  await click('#notes summary');
  await inspect('methods','#notes');
  await page.close();
  console.log('Offline copy guide passed at '+width+' px for '+keys.length+' readers');
}

(async()=>{
  const url=pathToFileURL(process.argv[2]).href;
  const shots=process.env.SHOTS==='1';
  if(shots) fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking','--disable-component-update']});
  try{
    for(const width of (process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number)){
      await verify(browser,url,width,shots);
    }
    const disabled=await browser.newPage({javaScriptEnabled:false,viewport:{width:320,height:740}});
    await disabled.context().setOffline(true);
    await disabled.goto(url);
    assert.equal(await disabled.isVisible('#totals'),true);
    assert.equal(await disabled.isVisible('#map'),false);
    assert.match(await disabled.locator('#totals').textContent(),/7,807/);
    await disabled.close();
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
