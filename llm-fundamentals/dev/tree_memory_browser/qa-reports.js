'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function go(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try{
  const tab=await browser.newPage({offline:true}),errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href+'#F372');
  assert.match(await tab.innerText('#badge'),/F372.*blocked/);
  const n=await tab.locator('#list button').count();assert(n>=48);
  await tab.click('#plan');assert.match(await tab.innerText('#paper'),/F372/);
  await tab.selectOption('#state','blocked');assert.equal(await tab.locator('#list button').count(),1);
  await tab.click('#reset');
  await tab.fill('#find','zzz-absent-item');assert.equal(await tab.locator('#list button').count(),0);
  await tab.fill('#find','F364');assert((await tab.locator('#list button').count())>0);
  await tab.click('#reset');assert.equal(await tab.locator('#list button').count(),n);
  const ids=await tab.evaluate(()=>{
    for(let x of D){
      for(view of ['report','plan']){
        reading(x);
        if(!$('#paper').innerText.includes(x.id)||$('#paper').innerText.length<120)throw Error(x.id+' '+view);
        if(!$('#where').innerText.includes(x.sha256))throw Error('Bad provenance');
        for(let a of $('#paper').querySelectorAll('a[href]')){
          if(a.getAttribute('href').startsWith('#')){
             if(!D.some(p=>p.id===a.hash.slice(1)))throw Error('Missing link '+a.hash);
          }else if(!a.href.startsWith('https:')) throw Error('Unexpected link '+a.href);
        }
      }
    }
    view='report';draw('F369');
    return D.map(x=>x.id);
  });
  assert(new Set(ids).size===n);
  for(const width of [320,375,480,700,920,1440]){
   await tab.setViewportSize({width,height:720});
   assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  await tab.click('#paper a[href="#F359"]');
  assert.match(await tab.innerText('#badge'),/F359/);
  assert.deepEqual(errors,[]);console.log('Passed',n,'reports and registration files');
 }finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
