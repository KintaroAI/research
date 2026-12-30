// Offline browser checks. Run node qa-wide.js path/to/wide.html
// Optional WIDTHS=320,1280 SHOTS=1 captures screenshots in .run/.
'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {pathToFileURL}=require('node:url');
const file=process.argv[2]||'wide.html';
const url=pathToFileURL(file).href;
const bytes=fs.readFileSync(file);
assert(bytes.length<1500000,'Exceeded 1.5 MB');
const data=JSON.parse(bytes.toString().match(/<script id="data" type="application\/json">([^<]*)<\/script>/)[1]);
const {rows,methods,confusion,labels}=data;
const readers=Object.keys(methods);
assert.equal(rows.length,768);
assert.equal(readers.length,7);
assert.equal(Object.keys(confusion).length,17);
const widths=(process.env.WIDTHS||'320,375,430,650,768,960,1280,1440').split(',').map(Number);
const shots=process.env.SHOTS==='1';
if(shots)fs.mkdirSync('.run',{recursive:true});
const errors=[];
const text=i=>rows[i].join('');
const other=i=>(Math.floor(i/8)^1)*8;
function result(k,i){
  const chosen=methods[k].choice[i],where=other(i)+chosen,n=methods[k].ties[i];
  const read=methods[k].read[where],source=text(where);
  return {where,source,read,n,right:where===(i^8),same:source===read};
}

(async()=>{
  const browser=await chromium.launch({headless:true,args:[
    '--disable-gpu','--disable-background-networking','--disable-component-update']});
  const open=async(width,hash='',active=true)=>{
    const page=await browser.newPage({viewport:{width,height:940},javaScriptEnabled:active});
    page.setDefaultTimeout(7000);
    page.on('pageerror',e=>errors.push(e.message));
    page.on('console',msg=>{if(msg.type()==='error')errors.push(msg.text())});
    page.on('request',r=>{if(r.url().split('#')[0]!==url)errors.push(r.url())});
    await page.context().setOffline(true);
    await page.goto(url+hash);
    if(active)await page.waitForSelector('body[data-ready=yes]');
    return page;
  };
  try{
    for(const width of widths){
      const page=await open(width);
      const visible=s=>page.locator(s).isVisible();
      const value=s=>page.inputValue('#'+s);
      const txt=s=>page.locator(s).textContent();
      const count=s=>page.locator(s).count();
      const texts=s=>page.locator(s).allTextContents();
      const select=(id,v)=>page.selectOption('#'+id,String(v));
      const click=s=>page.locator(s).click();
      const view=async what=>{
        const bad=await page.evaluate(()=>[document.documentElement,...document.querySelectorAll('.table,.card,.query,nav')]
          .filter(e=>e.clientWidth>0&&e.scrollWidth>e.clientWidth+1)
          .map(e=>[e.id||e.className,e.clientWidth,e.scrollWidth]));
        assert.deepEqual(bad,[],'Overflow '+width+' '+what+' '+JSON.stringify(bad));
        if(shots)await page.screenshot({path:'.run/'+what+width+'.png'});
      };
      const tab=async id=>{
        await click('nav a[href="#'+id+'"]');
        await page.waitForSelector('#'+id+':visible');
        assert.equal(await count('.chapter:visible'),1);
        assert.equal(await page.getAttribute('nav [aria-current=page]','href'),'#'+id);
      };
      const index=async()=>16*Number(await value('gallery'))+8*Number(await value('direction'))+Number(await value('family'));
      const check=async i=>{
        assert.equal(await index(),i);
        const a=await value('reader'),b=await value('compare');
        assert.notEqual(a,b);
        assert.equal(await txt('#query'),text(i));
        assert.equal(await txt('#target'),text(i^8));
        assert.equal(await txt('#query mark'),rows[i][1]);
        assert.equal(await txt('#target mark'),rows[i^8][1]);
        const pos=[5,12,12,5][Math.floor(i/8)%4];
        assert.equal(await txt('#target-label'),
          'Target · '+rows[i][1]+' at position '+pos+' → '+rows[i^8][1]+' at '+(17-pos));
        assert.deepEqual(await texts('.facts strong'),data.facts[a]);
        for(const [id,k] of [['one',a],['two',b]]){
          const s='#'+id+'-',r=result(k,i);
          assert.equal(await txt(s+'name'),k);
          assert.equal(await txt(s+'source'),r.source);
          assert.equal(await txt(s+'read'),r.read);
          assert.equal(await txt(s+'source mark'),rows[r.where][1]);
          assert.equal(await txt(s+'hit'),r.n>1?'Tie · '+r.n+' candidates':r.right?'Right group':'Wrong group');
          assert.equal((await txt(s+'label')).includes('changed'),!r.same);
        }
        assert.deepEqual(await texts('#others .text'),readers.map(k=>result(k,i).read));
        assert.deepEqual(await texts('#options .text'),labels.map((_,c)=>text(other(i)+c)));
        assert.equal(await txt('#options .target .text'),text(i^8));
      };
      assert.equal(await count('a[href="index.html"]'),2);
      assert.equal(await count('a[href="reports.html#f310"]'),2);
      assert.equal(await count('#joint tbody tr'),7);
      await check(await index());
      await view('examples');
      for(const k of readers){
        await select('reader',k);
        assert.equal(await value('reader'),k);
        await check(await index());
      }
      await select('reader','Next');
      await select('compare','Both');
      await select('gallery',47);
      await select('direction',1);
      await select('family',4);
      await check(764);
      await click('#swap');
      await check(756);
      const bookmark=await page.getAttribute('#link','href');
      assert.equal(bookmark,'#example?reader=Next&compare=Both&gallery=48&side=A&group=5');
      await click('#all summary');
      await click('#compare-all summary');
      assert.equal(await count('#options .tile:visible'),8);
      assert.equal(await count('#others .row:visible'),7);
      await page.locator('#example').evaluate(e=>e.scrollIntoView());
      await view('detail');
      for(const id of ['miss','changed','same','diverge']){
        const matches=rows.map((_,i)=>{
          const a=result('Next',i),b=result('Both',i);
          if(id==='diverge')return a.where!==b.where||a.read!==b.read;
          return a.n===1&&(id==='miss'?!a.right:a.right&&a.same===(id==='same'));
        });
        assert.equal(await page.locator('#'+id).isEnabled(),matches.some(Boolean));
        if(matches.some(Boolean)){
          const before=await index();
          await click('#'+id);
          const first=matches.findIndex((v,j)=>v&&j>before);
          await check(first<0?matches.indexOf(true):first);
        }
      }
      await tab('groups');
      await view('groups');
      for(const k of Object.keys(confusion)){
        await select('matrix-reader',k);
        const titles=await page.locator('#heat button').evaluateAll(list=>list.map(b=>b.title));
        assert.deepEqual(titles,confusion[k].flatMap((row,r)=>row.map((v,c)=>
          labels[r]+' → '+labels[c]+' · '+(100*v).toFixed(2)+'%')));
      }
      await select('matrix-reader','Protected');
      await click('#big-miss');
      const selected=async()=>Number(await page.getAttribute('#heat button[aria-pressed=true]','data-index'));
      const worst=await selected();
      const matrix=confusion.Protected.flat();
      assert.notEqual(worst%9,0);
      assert.equal(matrix[worst],Math.max(...matrix.filter((_,i)=>i%9!==0)));
      const col=methods.Protected.choice[0];
      await click('#heat button[data-index="'+col+'"]');
      assert.equal(await selected(),col);
      assert.equal(await txt('#chosen-cell'),await page.getAttribute('#heat button[data-index="'+col+'"]','title'));
      assert(await visible('#show-cell'));
      await click('#show-cell');
      await page.waitForSelector('#example:visible');
      const i=await index();
      assert.equal(i%8,0);
      assert.equal(await value('reader'),'Protected');
      assert.equal(methods.Protected.choice[i],col);
      await check(i);
      await tab('controls');
      await view('controls');
      for(const mode of ['neutral','fixed','rotated','intact']){
        await select('edit',mode);
        assert.equal(await visible('#offset'),mode==='rotated');
        assert.equal(await visible('#context'),mode==='fixed');
        if(mode==='rotated')await select('offset',7);
        if(mode==='fixed')await select('context',4);
        assert.equal(await txt('#edited-query mark'),mode==='neutral'?'thing':rows[i][1]);
        const expect=labels.map((_,col)=>{
          const [start,,end]=rows[other(i)+(mode==='fixed'?4:col)];
          const origin=other(i)+(mode==='rotated'?(col+1)%8:col);
          return start+(mode==='neutral'?'thing':rows[origin][1])+end;
        });
        assert.deepEqual(await texts('#edited .text'),expect);
        assert.equal(await txt('#edited .target .text'),expect[mode==='rotated'?7:0]);
      }
      await page.locator('#controls details summary').first().click();
      await page.locator('#conditions').evaluate(e=>e.scrollIntoView());
      await view('control-scores');
      await tab('evidence');
      assert.equal(await count('.checks b'),3);
      for(const [id,n] of Object.entries({conditions:11,roots:6,recovery:7,families:8,paired:10})){
        assert.equal(await count('#'+id+' tbody tr'),n);
      }
      await view('evidence');
      await page.close();
      assert.deepEqual(errors,[]);
      console.log(width,'px · comparisons, 17 matrices, edits and evidence OK');
    }
    const shared=await open(375,'#example?reader=Synopsis&compare=Protected&gallery=48&side=B&group=8');
    assert.equal(await shared.textContent('#query'),text(767));
    assert.equal(await shared.textContent('#one-read'),result('Synopsis',767).read);
    assert.equal(await shared.textContent('#two-read'),result('Protected',767).read);
    await shared.close();
    const legacy=await open(320,'',false);
    assert.equal(await legacy.locator('.chapter:visible').count(),4);
    assert.equal(await legacy.locator('.live:visible').count(),0);
    assert.equal(await legacy.locator('#joint tbody tr:visible').count(),7);
    await legacy.close();
    assert.deepEqual(errors,[]);
    console.log(bytes.length,'bytes · offline, deep links and no-script tables OK');
  } finally {await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
