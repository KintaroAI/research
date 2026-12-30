'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function go(){
 const browser=await chromium.launch({args:['--no-sandbox']});
 try {
  const tab=await browser.newPage({offline:true}),errors=[];
  tab.on('pageerror',e=>errors.push(e.message));
  tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
  await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
  assert.equal(await tab.locator('#turns .level').count(),3);
  assert.equal(await tab.locator('#turns .goal').count(),3);
  await tab.click('#prev');assert.equal(await tab.inputValue('#story'),'512');
  await tab.click('#next');assert.equal(await tab.inputValue('#story'),'1');
  const quote=await tab.innerText('#cue');
  const modes=await tab.evaluate(()=>Object.keys(D.arms));
  const selected=await tab.evaluate(()=>{
    let items=0;
    for(const word of Object.keys(D.arms)){
     $('#model').value=word;
     for(const b of [1,2]){
      $('#beam').value=String(b);
      for(let i=0;i<T;i++){
       const a=get(i);
       if(a.steps.length!==2*b+1||a.hit>=8||a.same>8||a.oracle.length!==8)throw Error('Malformed query');
       if(a.steps[0]!==Math.floor(a.hit/4)&&a.b===1)throw Error('Wrong top branch');
       if(a.steps.slice(b,2*b).indexOf(Math.floor(a.hit/2))===-1)throw Error('Disconnected path');
       if(a.hit===a.slot&&text(a.oracle)!==text(a.answer))throw Error('Wrong direct answer');
       items++;
      }
     }
    }
    $('#model').value='Three';$('#beam').value='1';refresh();return items;
  });
  assert.equal(selected,8192*modes.length);
  for(const model of modes){
   await tab.selectOption('#model',model);
   await tab.selectOption('#beam','1');
   assert.equal(await tab.locator('#turns .alive').count(),3);
   await tab.click('#hit');assert.match(await tab.innerText('#status'),/Right place · 8 of 8/);
   await tab.click('#miss');assert.match(await tab.innerText('#status'),/Wanted/);
   await tab.click('#loss');assert.match(await tab.innerText('#status'),/Right place · [0-7] of 8/);
   await tab.click('#rescued');
   if(!/absent/.test(await tab.innerText('#status'))){
    assert.equal(await tab.inputValue('#beam'),'2');
    assert.match(await tab.innerText('#status'),/Right place/);
    assert.equal(await tab.locator('#turns .alive').count(),5);
    await tab.selectOption('#beam','1');
    assert.match(await tab.innerText('#status'),/Wanted/);
   }
  }
  await tab.fill('#story','-3');await tab.press('#story','Enter');
  await tab.selectOption('#slot','0');
  assert.equal(await tab.innerText('#cue'),quote);
  assert.equal(await tab.locator('#summary tr').count(),modes.length===3?16:12);
  if(await tab.isVisible('#fix')){
    assert.equal(await tab.locator('#fixRows tr').count(),8);
    for(const mode of ['','Direct']){
     await tab.selectOption('#fixMode',mode);
     const seen=await tab.evaluate(()=>{
      $('#model').value='Three';$('#beam').value='1';
      let checked=0;
      for(let i=0;i<T;i++){
        const record=get(i,1), result=outcomes(record);
        if(result.some(x=>x.response.length!==8))throw Error('Missing repaired answer');
        if(record.hit===record.slot){
         for(const k of ['Side','Self']){
          if(!fixed[k].slice(i*8,i*8+8).every((v,j)=>v===fixed[k+'Direct'][i*8+j]))throw Error('Moved quote');
         }
        }
        checked++;
      }
      return checked;
     });
     assert.equal(seen,4096);
     for(const key of ['fixAny','fixLoss','fixGain']){
      await tab.click('#'+key);
      const status=await tab.innerText('#fixMessage');
      if(!/no matching/.test(status)){
        const values=await tab.evaluate(()=>outcomes(get(cursor,1)).map(x=>x.same));
        assert(values[0]<8);
        if(key==='fixGain'){assert.equal(values[2],8);assert(values[1]<8)}
        if(key==='fixLoss'){assert.equal(values[1],8);assert(values[2]<8)}
        assert(values[1]===8||values[2]===8);
      }
     }
    }
    console.log('Verified F387 readers at supplied and selected addresses');
  }
  if(await tab.isVisible('#targets')){
    const checked=await tab.evaluate(()=>{
      let seen=0;
      for(let i=0;i<T;i++){
       const r=get(i,1);
       for(let k of losses){
         const j=absolute(i,k);
         if(!Number.isFinite(j.cos)||Math.abs(j.cos)>1||j.ids.length!==8||j.count>8)throw Error('Incorrect cosine display');
         if(k==='Unchanged'&&text(j.ids)!==text(r.oracle))throw Error('Known address changed');
         seen++;
       }
      }
      return seen;
    });
    assert.equal(checked,20480);
    for(const key of ['lossAngle','lossText','lossBlend']){
      await tab.click('#'+key);
      if(!/no matching/.test(await tab.innerText('#whereLoss'))){
        const [t,b,l]=await tab.evaluate(()=>['Text','Blend','Latent'].map(k=>absolute(cursor,k)));
        if(key==='lossAngle')assert(l.cos>t.cos+.01&&l.count<t.count);
        if(key==='lossText')assert(t.count===8&&b.count<8);
        if(key==='lossBlend')assert(t.count<8&&b.count===8);
      }
    }
    console.log('Verified',checked,'per-query cosine and readout examples');
  }
  if(await tab.isVisible('#fix')){
    for(const mode of ['','Direct']){
      await tab.selectOption('#fixMode',mode);
      await tab.selectOption('#model','Three');
      await tab.selectOption('#beam','1');
      const pinned=await tab.innerText('#fixMain');
      for(const model of modes){
        await tab.selectOption('#model',model);
        await tab.selectOption('#beam','2');
        assert.equal(await tab.innerText('#fixMain'),pinned);
      }
    }
  }
  if(modes.includes('Hybrid')){
    assert.equal(await tab.locator('#lengthRows tr').count(),6);
    for(const width of ['1','2']){
       await tab.selectOption('#beam',width);
       for(const button of ['shortWins','longWins','bothMiss']){
          await tab.click('#'+button);
          assert(!/No matching/.test(await tab.innerText('#pairLabel')));
          const [one,two]=await tab.evaluate(()=>both(cursor).map(x=>[fullHit(x),x.hit===x.slot,x.same,text(x.answer)]));
          assert.equal(await tab.textContent('#pairQuote'),await tab.textContent('#cue'));
          assert.equal(await tab.textContent('#pairOneroot'),one[3]);
          assert.equal(await tab.textContent('#pairTworoots'),two[3]);
          if(button==='shortWins')assert(!one[0]&&two[0]);
          if(button==='longWins')assert(one[0]&&!two[0]);
          if(button==='bothMiss')assert(!one[0]&&!two[0]&&one[1]&&two[1]);
          const k=await tab.inputValue('#model');
          assert((await tab.innerText('#steps')).includes('expands '+((k==='Three'?3:2)+Number(width))+' parents'));
       }
    }
    console.log('Verified corrections pinned to Three and shorter roots at both budgets');
  }
  for(const width of [320,375,480,700,920,1440]){
    await tab.setViewportSize({width,height:720});
    assert(await tab.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
  }
  assert.deepEqual(errors,[]);console.log('Replay passed for',selected,'quote and reader combinations');
 } finally{await browser.close()}
}
go().catch(e=>{console.error(e);process.exitCode=1});
