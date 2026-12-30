'use strict';
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
const assert=require('node:assert/strict');
async function verify(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const tab=await browser.newPage({offline:true});
  const errors=[];tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  tab.on('pageerror',e=>errors.push(e.message));
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  assert.equal(await tab.locator('article h2').count(),6);
  await tab.click('nav [href="#learning"]');assert.ok(tab.url().endsWith('#learning'));
  for(const width of [320,450,800,1280]){
   await tab.setViewportSize({width,height:780});
   assert.ok(await tab.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'Overflow '+width);
  }
  const sources=await tab.evaluate(()=>{
   if([...document.links].some(t=>t.getAttribute('href').startsWith('#')&&!document.querySelector(t.hash)))throw Error('Missing section');
   if([...document.links].some(t=>!t.href.startsWith('file:')))throw Error('Nonlocal link');
   return D;
  });
  assert(sources.length>=24);
  await tab.locator('a[href="reports.html#F414"]').first().click();
  assert.match(await tab.innerText('#badge'),/F414/);
  assert.ok(await tab.evaluate(keys=>keys.every(k=>D.some(o=>o.id===k)),sources));
  assert.deepEqual(errors,[]);
  console.log('Verified',sources.length,'report citations, navigation, mobile and offline access');
 }finally{await browser.close()}
}
verify().catch(e=>{console.error(e);process.exit(1)});
