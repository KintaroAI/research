// Optional offline Playwright QA. Run with node qa-rewrite.js path/to/rewrite.html
// Set WIDTHS=375,1280 and SHOTS=1 for desktop and mobile screenshots in .run/.
'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');

const file=process.argv[2]||'rewrite.html';
const input=pathToFileURL(file).href;
const source=fs.readFileSync(file);
assert(source.length<6000000,'Exceeded 6 MB');
const data=JSON.parse(source.toString().match(/id="payload">([^<]*)<\/script>/)[1]);
const arms=Object.keys(data.readers);
const shots=process.env.SHOTS==='1';
if(shots)fs.mkdirSync('.run',{recursive:true});
const bytes=base64=>Buffer.from(base64,'base64');
const pieces=data.pieces.map(v=>Buffer.from(v,'hex'));

// Reopen records independently from the sparse deltas, one chosen copy at a time.
function ids(reader,kind,row,copy){
  const base=bytes(kind==='stories'?data.stories:data.events);
  const result=Array.from({length:64},(_,j)=>base.readUInt16LE(128*row+2*j));
  const edits=data.readers[reader][kind];
  const lengths=bytes(edits.counts);
  let start=0;
  for(let j=0;j<row;j++)start+=lengths.readUInt16LE(2*j);
  const log=bytes(edits.edits);
  for(let a=0;a<lengths.readUInt16LE(2*row);a++){
    const v=log.readUIntLE(3*(start+a),3);
    if((v>>>20)<copy)result[(v>>>14)%64]=v%16384;
  }
  return result;
}
function event(seq){
  const [send,to,receive,from]=data.words.syntax;
  const a=seq[4],b=seq[10],verb=seq[5],prep=seq[9],w=seq[8];
  if(a===b||![a,b].every(v=>data.words.people.includes(v)))return null;
  const noun=data.words.objects.includes(w)?w:null;
  if(verb===send&&prep===to)return [a,b,noun];
  if(verb===receive&&prep===from)return [b,a,noun];
  return null;
}
function roleClass(read,actual){
  const value=event(read),truth=event(actual);
  assert(truth&&truth[2]!==null);
  if(!value||value[2]===null)return 'invalid';
  if(value[2]===truth[2]){
    if(value[0]===truth[0]&&value[1]===truth[1])return 'good';
    if(value[0]===truth[1]&&value[1]===truth[0])return 'late';
  }
  return 'bad';
}
const key=xs=>xs.join(',');
const widths=(process.env.WIDTHS||'320,375,430,650,768,960,1280,1440').split(',').map(Number);
const errors=[];
const screenshotPath=(width,what)=>'.run/'+what+width+'.png';
(async()=>{
  const browser=await chromium.launch({headless:true,args:[
    '--disable-gpu','--disable-background-networking','--disable-component-update']});
  const open=async(width,js=true,hash='')=>{
    const page=await browser.newPage({viewport:{width,height:960},javaScriptEnabled:js});
    page.setDefaultTimeout(6500);
    page.on('pageerror',e=>errors.push(String(e.stack||e)));
    page.on('request',req=>{if(!req.url().startsWith('file://'))errors.push(req.url())});
    page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())});
    await page.context().setOffline(true);
    await page.goto(input+hash,{waitUntil:'load'});
    if(js)await page.waitForSelector('body[data-ready=yes]');
    return page;
  };
  try{
    for(const width of widths){
      const page=await open(width);
      const value=s=>page.inputValue('#'+s);
      const click=s=>page.locator(s).click();
      const txt=s=>page.locator(s).textContent();
      const n=s=>page.locator(s).count();
      const choose=(s,k)=>page.selectOption('#'+s,{value:String(k)});
      const opts=s=>page.locator('#'+s+' option:enabled').evaluateAll(a=>a.map(x=>x.value));
      const nav=async s=>{
        await click('nav a[href="#'+s+'"]');
        await page.waitForSelector('#'+s+':visible');
        assert.equal(await n('.chapter:visible'),1);
        assert.equal(await page.getAttribute('nav [aria-current=page]','href'),'#'+s);
      };
      const jump=async hash=>{
        await page.evaluate(h=>{location.hash=h},hash);
        await page.waitForFunction(h=>location.hash===h,hash);
        await page.waitForSelector(hash.split('?')[0]+':visible');
      };
      async function size(where){
        assert.deepEqual(errors,[]);
        const shape=await page.evaluate(()=>{
          const sel='.chapter,.reading-panels,.notice,.status,.text,.time,.mapbox,.metrics,.changes,'+
                    '.annotation,.table,.source,.sheet,.card-head,.record,table,.pager,.controls,.plot,.plotrow,summary';
          const overflow=[...document.querySelectorAll(sel)].filter(n=>n.clientWidth&&n.scrollWidth>n.clientWidth+1)
            .map(n=>[n.id||n.className||n.tagName,n.scrollWidth-n.clientWidth]);
          return [document.documentElement.scrollWidth-window.innerWidth,overflow];
        });
        assert(shape[0]<=1,width+' px '+where+' page overflow '+shape[0]);
        assert.deepEqual(shape[1],[],width+' px '+where+' element overflow');
      }
      async function image(selector,tag){
        if(!shots)return;
        await page.locator(selector).evaluate(n=>n.scrollIntoView({block:'start'}));
        await page.screenshot({path:screenshotPath(width,tag)});
      }
      async function checkText(where,record){
        assert.equal(await page.getAttribute(where,'data-ids'),key(record),where+' IDs');
        const original=Buffer.concat(record.map(v=>pieces[v]));
        if(original.every(v=>v>=32&&v<127)){
          assert.equal(await txt(where),original.toString('ascii'),where+' text');
        }
      }
      async function story(){
        const reader=await value('s-reader'),i=+await value('s-row'),t=+await value('s-copy');
        const x=ids(reader,'stories',i,t),orig=ids(reader,'stories',i,0);
        const right=x.filter((v,j)=>orig[j]===v).length;
        assert((await txt('#s-right')).includes(right+' / 64 correct'));
        await checkText('#s-end',x);
        const compare=await value('s-compare');
        const alt=arms.includes(compare)?compare:reader;
        const base=({original:0,previous:t-1,first:1})[compare]??t;
        await checkText('#s-start',ids(alt,'stories',i,base));
        assert.equal(await page.getAttribute('#stories .metrics:visible','data-reader'),reader);
        assert.equal(await txt('#s-count'),String(t));
        assert.match(await txt('#s-status'),/exact|Exact|repeat|Settled|Cycle/);
        assert.doesNotMatch(await txt('#s-status'),/undefined|NaN/);
        const j=+await value('s-word');
        assert((await txt('#s-token')).includes(' · '+orig[j]));
        if(x[j]!==orig[j])assert((await txt('#s-token')).includes(' · '+x[j]));
      }
      async function transfer(){
        const reader=await value('h-reader'),i=+await value('h-row'),t=+await value('h-copy');
        assert.equal(await page.getAttribute('#handoffs .metrics:visible','data-reader'),reader);
        let good=0;
        for(const side of [0,1]){
          const row=i*2+side,offset=data.slots[row]*16;
          const a=ids(reader,'pairs',row,0),b=ids(reader,'pairs',row,t);
          const orig=a.slice(offset,offset+16),copy=b.slice(offset,offset+16);
          await checkText('#h-original'+side,orig);
          await checkText('#h-actual'+side,copy);
          await checkText('#h-full'+side,a);
          await checkText('#h-full-copy'+side,b);
          const cls=roleClass(copy,orig);
          assert.equal(await page.getAttribute('#h-track'+side+' button[aria-pressed=true] i','class'),cls);
          if(cls==='good')good++;
        }
        assert((await txt('#h-status')).includes(good+' of 2 events intact on copy '+t));
      }
      assert.equal(await n('a[href="index.html"]'),2);
      assert.equal(await n('#stories:visible'),1);
      assert.equal(await n('.chapter:visible'),1);
      assert.deepEqual(await opts('s-reader'),arms);
      await story();
      await size('opening');
      await image('#story','story');
      await image('#s-status','map');
      await click('#s-time [data-copy="1"]');
      await story();
      await choose('s-compare','previous');
      await story();
      await click('#word-prev');
      const last=+await value('s-word');
      await click('#word-next');
      assert.equal(+await value('s-word'),(last+1)%64);
      const box=await page.locator('#s-map').boundingBox();
      await page.locator('#s-map').click({position:{x:box.width*.823,y:box.height*.344}});
      assert.equal(await value('s-word'),'52');
      assert.equal(await value('s-copy'),'6');
      await story();
      await choose('s-compare','Hybrid');
      await choose('s-reader','Uniform');
      await choose('s-filter','all');
      await click('#s-next');
      await story();
      await click('#s-prev');
      await story();
      await choose('s-word',63);
      await click('#s-time [data-copy="8"]');
      const link=await page.getAttribute('#s-link','href');
      await click('#cross summary');
      await page.waitForSelector('#cross-Mean:visible');
      assert.equal(await n('#cross-rows tr'),arms.length);
      await size('comparison');
      await click('#cross-Mean button');
      assert.equal(await value('s-compare'),'Mean');
      await story();
      await image('#cross','cross');
      await click('#cross summary');
      await choose('s-compare','original');
      if(width===widths[0]||width===widths[widths.length-1]){
        for(const arm of arms){
          await choose('s-reader',arm);
          await story();
          for(const filter of await opts('s-filter')){
            await choose('s-filter',filter);
            const m=bytes(data.readers[arm].storyMask).readUInt16LE(2*Number(await value('s-row')));
            assert(m&(1<<Object.keys(data.storyLabels).indexOf(filter)));
            await story();
          }
        }
        await choose('s-filter','all');
        await choose('s-row',data.rows.length-1);
        await click('#s-next');
        assert.equal(await value('s-row'),'0');
        await click('#s-prev');
        assert.equal(await value('s-row'),String(data.rows.length-1));
        await click('#s-time [data-copy="16"]');
        await click('#s-play');
        await page.waitForFunction(()=>+document.querySelector('#s-copy').value>=2);
        await click('#s-play');
        assert.equal(await page.getAttribute('#s-play','aria-pressed'),'false');
        await story();
      }
      await click('#s-time [data-copy="16"]');
      const filters=await opts('s-filter');
      if(filters.includes('locked')){
        await choose('s-filter','locked');
        assert.match(await txt('#s-status'),/Settled with errors/);
        await click('#changes summary');
        await click('#change-list button:first-child');
        await size('changed subwords');
      }
      await nav('handoffs');
      await transfer();
      await size('handoffs');
      await image('#handoff','handoff');
      await click('#h-track0 button:nth-child(2)');
      assert.equal(await value('h-copy'),'2');
      await choose('h-reader','Hybrid');
      await choose('h-filter','all');
      await click('#h-next');
      await transfer();
      const eventLink=await page.getAttribute('#h-link','href');
      await click('#h-cards details:first-of-type summary >> nth=0');
      await size('full passage');
      if(width===widths[0]||width===widths[widths.length-1]){
        for(const arm of arms){
          await choose('h-reader',arm);
          for(const k of await opts('h-filter')){
            await choose('h-filter',k);
            const m=bytes(data.readers[arm].pairMask).readUInt16LE(2*Number(await value('h-row')));
            assert(m&(1<<Object.keys(data.pairLabels).indexOf(k)));
            await transfer();
          }
        }
      }
      await nav('readers');
      assert.equal(await n('#formats tbody tr'),arms.length);
      assert.equal(await n('#diversity tbody tr'),arms.length);
      await choose('trend-reader','Hybrid');
      assert.equal(await n('[data-series=Hybrid] .trend:visible'),5);
      assert.equal(await n('[data-series]:visible'),1);
      const bars=await page.locator('[data-series=Hybrid] .trend:first-child .meter i')
        .evaluateAll(items=>items.map(x=>x.style.width));
      assert.equal(bars.length,2);
      assert.equal(bars[0],bars[1]);
      await image('#repeats','trends');
      await page.locator('#readers details').evaluateAll(a=>a.forEach(x=>x.open=true));
      await size('all readers and tables');
      await image('#readers','readers');
      await click('#formats a[href="#story?reader=Hybrid"]');
      await page.waitForFunction(()=>document.querySelector('#s-reader').value==='Hybrid');
      await story();
      await nav('evidence');
      assert.equal(await n('#gates tbody tr'),5);
      assert.equal(await n('.record a'),4);
      await size('evidence');
      await image('#evidence','evidence');
      await jump(link);
      await page.waitForFunction(h=>document.querySelector('#s-link').getAttribute('href')===h,link);
      assert.equal(await value('s-reader'),'Uniform');
      assert.equal(await value('s-copy'),'8');
      assert.equal(await value('s-word'),'63');
      await story();
      await jump(eventLink);
      await page.waitForFunction(h=>document.querySelector('#h-link').getAttribute('href')===h,eventLink);
      assert.equal(await value('h-reader'),'Hybrid');
      await transfer();
      await click('footer a[href="#top"]');
      await page.waitForFunction(()=>location.hash==='#top');
      assert.equal(await n('#handoffs:visible'),1);
      await size('restored');
      await page.close();
      console.log(width+' px · offline stories, histories, roles, tables, links and layout passed');
    }
    const plain=await open(375,false);
    assert.equal(await plain.locator('.chapter:visible').count(),4);
    assert.equal(await plain.locator('.live:visible').count(),0);
    assert.equal(await plain.locator('#formats tbody tr:visible').count(),arms.length);
    await plain.close();
    const direct=await open(375,true,'#story?reader=__proto__&row=-2&copy=88&filter=unknown&position=-1');
    assert.equal(await direct.inputValue('#s-copy'),'16');
    assert.equal(await direct.inputValue('#s-reader'),'Mean');
    await direct.close();
    assert.deepEqual(errors,[]);
    console.log(source.length+' bytes · static fallback and malformed-link checks passed');
  }finally{
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
