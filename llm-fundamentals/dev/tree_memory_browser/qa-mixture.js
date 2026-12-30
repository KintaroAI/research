'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function run(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try{
    const page=await browser.newPage({offline:true}),errors=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await page.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    assert.equal(await page.innerText('#yes'),'0.01876 bits saved');
    assert.equal(await page.innerText('#no'),'0.00244 bits saved');
    assert.equal(await page.locator('#grid tbody tr').count(),5);
    const count=await page.evaluate(()=>{
      let checked=0;
      for(const e of D.examples)for(const b of ['present','missing']){
        const q=e[b],z=trace(q,q.Tree,'Soft');
        if(Math.abs(z.gain[31]-q.end)>1e-9||q.trace.some((v,i)=>Math.abs(v-z.weights[i])>1e-9))
          throw new Error('Playback disagrees with F391');
        for(const name of Object.keys(D.names))for(const rule of ['Soft','Half','Hard']){
          const y=trace(q,q[name],rule);
          if(y.gain.some(x=>!Number.isFinite(x)))throw new Error('Bad trace');
          if(rule==='Soft'&&y.gain.some(x=>x< -2.00001))throw new Error('Unexpected excess');
          checked++;
        }
      }
      return checked;
    });
    assert.equal(count,450);
    for(const width of [320,390,650,810,1400]){
      await page.setViewportSize({width,height:860});
      for(const [source,rule,bank] of [['Rare','Soft','present'],['Swap','Half','missing'],['Rotate','Soft','present'],['Fill','Hard','missing']]){
        await page.selectOption('#source',source);
        await page.selectOption('#rule',rule);
        await page.selectOption('#bank',bank);
        await page.selectOption('#example','10');
        await page.locator('#move').press('End');
        assert.equal(await page.innerText('#number'),'32');
        assert.equal(await page.innerText('#future'),'');
        assert.equal(await page.locator('td.selected').count(),1);
        assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth),'overflow at '+width);
      }
    }
    assert.deepEqual(errors,[]);
    console.log('Checked 450 paths, 30 archived weights and costs, all interventions and five widths');
  } finally {await browser.close()}
}
run().catch(e=>{console.error(e);process.exitCode=1});
