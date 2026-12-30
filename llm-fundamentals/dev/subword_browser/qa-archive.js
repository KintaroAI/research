// Node with Playwright. Run node qa-archive.js archive.html. Optional SHOTS=1 and WIDTHS=320,1280.
'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const {chromium}=require('playwright');

// Independently score every decoded phrase, including shifted messages and the two disjoint groups.
function recount(){
  const check=(ok,label)=>{if(!ok) throw Error(label)};
  check(N===16384&&K===8&&truth.length===131072,'archive size');
  check(names.join(',')==='Old,Eight,Dual','model order');
  check(truth.every(id=>id<10000),'invalid source');
  for(const w of names) for(const r of names){
    const p=pairs[w][r];
    check(p.ids.length===truth.length&&p.ids.every(id=>id<10000),'invalid predictions');
    for(const group of ['all','absent','present']){
      const s={n:0,tokens:0,donor:0,agreement:0,fixed:0,damaged:0,exact:0};
      for(let i=0;i<N;i++){
        if(group!=='all'&&present(i)!==(group==='present')) continue;
        s.n++;
        let correct=0,prior=0;
        for(let j=0;j<K;j++){
          const h=K*i+j;
          const answer=p.ids[h];
          if(answer===truth[h]) correct++;
          if(old.ids[h]===truth[h]) prior++;
          if(answer===old.ids[h]) s.agreement++;
          if(p.ids[(h+65536)%131072]===truth[h]) s.donor++;
        }
        check(p.hits[i]===correct,'cached hits');
        s.tokens+=correct;
        if(correct===K) s.exact++;
        if(correct===K&&prior<K) s.fixed++;
        if(correct<K&&prior===K) s.damaged++;
      }
      for(const [metric,n] of Object.entries(s))
        check(data.views[w][r][group][metric]===n,[w,r,group,metric,n].join(' '));
    }
  }
  return original[data.featured-1];
}

async function verify(browser,url,width,shots){
  const page=await browser.newPage({viewport:{width,height:920}});
  const errors=[];
  page.setDefaultTimeout(5000);
  page.on('pageerror',error=>errors.push(error.message));
  page.on('console',message=>{if(message.type()==='error') errors.push(message.text())});
  page.on('request',request=>{if(request.url()!==url) errors.push(request.url())});
  await page.context().setOffline(true);
  await page.goto(url);
  const text=selector=>page.locator(selector).textContent();
  const click=selector=>page.locator(selector).click();
  const choose=(selector,key)=>page.selectOption(selector,key);
  const cell=(w,r)=>'#matrix button[data-writer="'+w+'"][data-reader="'+r+'"]';
  async function inspect(label,id){
    assert.deepEqual(errors,[]);
    const wide=await page.evaluate(()=>[document.documentElement,...document.querySelectorAll('table,section,.sample,[type=search]')].
      filter(el=>el.clientWidth>0&&el.scrollWidth>el.clientWidth+1).map(el=>[el.tagName,el.id,el.clientWidth,el.scrollWidth]));
    assert.deepEqual(wide,[],label+' overflow at '+width);
    if(!shots) return;
    if(id) await page.locator(id).evaluate(el=>el.scrollIntoView({block:'start'}));
    await page.screenshot({path:'.run/archive-'+label+'-'+width+'.png'});
  }
  assert.equal(await page.evaluate(recount),' the slide went "whoosh"');
  assert.equal(await text('#path'),'Old → Dual');
  assert.deepEqual(await page.locator('#matrix b').allTextContents(),
    ['8,477','0','0','0','8,746','0','8,733','0','8,745']);
  assert.equal(await text('#where'),'Row 457 · Absent');
  assert.equal(await text('#status'),'Repaired');
  assert.equal(await text('#counter'),'4 of 258');
  const initial=await page.locator('#readings .sample').allTextContents();
  assert.deepEqual(initial.slice(0,3),[' The slide went "whoosh"',' The slide went "wh Tom"',' The slide went "whoosh"']);
  assert.equal(await text('#readings .fixed'),'oosh');
  await inspect('overview');
  await inspect('choose','#choose');
  await inspect('example','#examples');
  await click('#reverse');
  assert.equal(await text('#path'),'Dual → Old');
  assert.equal(await text('#where'),'Row 457 · Absent');
  assert.equal(await text('#status'),'Both missed');
  const reverse=await page.locator('#readings .sample').allTextContents();
  assert.deepEqual(reverse,[initial[0],initial[1],initial[3],initial[2]]);
  await click('#reverse');
  await click('#loss');
  assert.equal(await text('#where'),'Row 731 · Absent');
  assert.equal(await text('#status'),'Damaged');
  assert.equal(await text('#counter'),'1 of 2');
  await click('#prev');
  assert.equal(await text('#where'),'Row 13,665 · Absent');
  await click('#tokens summary');
  await click('#donor summary');
  assert.equal(await page.locator('#diff tbody tr').count(),8);
  assert.equal(await text('#diff tbody tr:last-child td:nth-child(4) code'),'·picked');
  assert.match(await text('#damage'),/row 5,473/);
  await inspect('details','#tokens');
  await click('#next');
  assert.equal(await text('#counter'),'1 of 2');
  await click('#repair');
  assert.equal(await text('#where'),'Row 457 · Absent');
  await page.fill('#search','WHOOSH');
  assert.equal(await text('#where'),'Row 457 · Absent');
  await page.fill('#search','No-such-phrase-in-the-corpus');
  assert.equal(await page.isVisible('#empty'),true);
  assert.equal(await page.isVisible('#phrase'),false);
  assert.equal(await page.isDisabled('#next'),true);
  await page.fill('#search','#16384');
  assert.match(await text('#where'),/^Row 16,384/);
  assert.equal(await page.inputValue('#group'),'all');
  assert.equal(await text('#counter'),'1 of 1');
  await page.fill('#search','#11813');
  assert.match(await text('#readings'),/\\x1b/);
  await page.fill('#search','');
  await choose('#group','present');
  assert.equal(await text(cell('Old','Dual')+' b'),'7,636');
  await click(cell('Dual','Eight'));
  assert.equal(await text(cell('Dual','Eight')+' b'),'1');
  await choose('#result','right');
  assert.equal(await text('#where'),'Row 5,392 · Present');
  assert.equal(await text('#counter'),'1 of 1');
  await inspect('singleton','#examples');
  await choose('#group','all');
  assert.equal(await text(cell('Old','Dual')+' b'),'16,369');
  for(const w of ['Old','Eight','Dual']) for(const r of ['Old','Eight','Dual']){
    await click(cell(w,r));
    assert.equal(await text('#path'),w+' → '+r);
    assert.equal(await page.isDisabled('#reverse'),w===r);
    assert.equal(await page.locator('#matrix [aria-pressed=true]').count(),1);
    assert.equal(await page.locator('#readings .sample').count(),w===r?(r==='Old'?2:3):4);
  }
  await click('#test summary');
  await inspect('notes','#test');
  await page.close();
  console.log('Archive comparison passed offline at '+width+' px');
}

(async()=>{
  const input=pathToFileURL(process.argv[2]).href;
  const shots=process.env.SHOTS==='1';
  if(shots) fs.mkdirSync('.run',{recursive:true});
  const browser=await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking','--disable-component-update']});
  try{
    for(const width of (process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number)){
      await verify(browser,input,width,shots);
    }
    const page=await browser.newPage({javaScriptEnabled:false,viewport:{width:320,height:740}});
    await page.context().setOffline(true);
    await page.goto(input);
    assert.equal(await page.isVisible('#matrix'),true);
    assert.equal(await page.isVisible('#examples'),false);
    assert.match(await page.locator('#matrix').textContent(),/8,733/);
    await page.close();
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
