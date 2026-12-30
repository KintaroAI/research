// Check real saved cases on a network-disabled browser.
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const {pathToFileURL} = require('node:url');
const fs = require('node:fs');
(async()=>{
 const browser=await chromium.launch({headless:true,args:['--disable-gpu']});
 try{
  for(const width of (process.env.WIDTHS||'320,375,768,1280').split(',').map(Number)){
   const page=await browser.newPage({viewport:{width,height:980}});
   const errors=[];
   page.on('pageerror',e=>errors.push(e.message));
   page.on('request',req=>{if(!req.url().startsWith('file:'))errors.push(req.url())});
   await page.context().setOffline(true);
   await page.goto(pathToFileURL(process.argv[2]).href);
   page.setDefaultTimeout(2000);
   const size=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
   await size();
   assert.equal(await page.locator('.blocks span.selected').count(),16);
   assert.equal(await page.locator('#panels .source').count(),2);
   if(process.env.SHOTS){
    fs.mkdirSync('.run',{recursive:true});
    await page.screenshot({path:'.run/names-'+width+'.png'});
   }
   await page.locator('#next').click();
   assert.equal(await page.locator('#number').inputValue(),'2');
   await page.locator('#prev').click();
   await page.locator('#number').fill('512');
   await page.keyboard.press('Tab');
   assert.match(await page.locator('#position').textContent(),/^512 of 512/);
   await page.locator('#next').click();
   assert.equal(await page.locator('#number').inputValue(),'1');
   const details=await page.evaluate(()=>{
    const $=id=>document.getElementById(id);
    function set(id,s){$(id).value=s;$(id).dispatchEvent(new Event('change'))}
    let n=0;
    for(const route of ['All','Both','Located','Recent']){
     set('route',route);
     ['Exact','Mean','Eight','Dual'].forEach((reader,i)=>{
      set('reader',reader);
      set('filter','hit');
      const row=$('row-'+route).querySelectorAll('td')[1+i];
      if(+$('position').textContent.split(' ')[2]!==+row.firstChild.textContent)throw Error(route+reader);
      if(!($('change').textContent.startsWith('Both'))) throw Error('wrong outcome');
      if(document.querySelectorAll('.blocks .selected').length!==(route==='All'?16:4)) throw Error('address count');
      set('filter','skip');
      if($('interactive').hidden!==['Located','All'].includes(route))throw Error('skipped clue');
      set('filter','lost');
      if(reader==='Exact'&&!$('interactive').hidden)throw Error('lost exact');
      set('filter','all');n++;
     });
    }
    return n;
   });
   assert.equal(details,16);
   await page.locator('#route').selectOption('Both');
   await page.locator('#filter').selectOption('skip');
   await size();
   assert.match(await page.locator('#panels').textContent(),/Skipped/);
   assert.deepEqual(errors,[]);
   console.log(width,'px · checked all 16 name settings');
   await page.close();
  }
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1});
