const {chromium}=require('playwright'),assert=require('node:assert/strict')
const fs=require('fs'),path=require('path'),{pathToFileURL}=require('url')
;(async()=>{
 const browser=await chromium.launch({args:['--disable-gpu']})
 try{
  const p=await browser.newPage({offline:true})
  const issues=[]
  p.on('request',r=>{if(!r.url().startsWith('file:'))issues.push(r.url())})
  p.on('pageerror',e=>issues.push(e.message))
  const folder=path.resolve(process.argv[2])
  const entries=JSON.parse(fs.readFileSync(path.join(folder,'arrival-run/arrival.json'),'utf8')).versions
  await p.goto(pathToFileURL(path.join(folder,'updates.html')).href)
  const text=id=>p.locator('#'+id).textContent()
  const step=i=>p.locator('#buttons button').nth(i).click()
  assert.equal(await p.locator('#person').inputValue(),'Ben')
  assert.equal(await text('latest'),'Chicago')
  assert.equal(await text('output'),'Berlin')
  assert.equal(entries.length,16)
  for(const row of entries){
    await p.selectOption('#person',row.name)
    assert((await text('options')).includes('chose '+row.name+' in both orders'))
    assert.equal(await text('write'),'+'+Math.round(1000*row.commit)+' ms')
    assert.equal(await text('reply'),'+'+Math.round(1000*row.response)+' ms')
    for(let i=0;i<4;i++){
      await step(i)
      const latest=i?row.new:row.prior,used=i===3?row.new:row.prior
      assert.equal(await text('latest'),latest.value)
      assert.equal(await text('observed'),row.name+' · visit #'+latest.stamp)
      assert.equal(await text('output'),i<2?'Reading…':used.value)
      assert.equal(await text('used'),'Cutoff #'+(i===3?row.after:row.before)+(i<2?'':' · visit #'+used.stamp))
      assert.equal(await p.locator('#buttons button[aria-pressed=true]').count(),1)
    }
  }
  await p.selectOption('#person','Ben')
  await step(2)
  for(const w of [1366,1024,820,740,560,390,320]){
    await p.setViewportSize({width:w,height:950})
    assert(!await p.evaluate(()=>document.body.scrollWidth>innerWidth),'overflow at '+w)
    if(process.argv[3]&&[1024,390].includes(w)){
      await p.screenshot({path:path.join(process.argv[3],'event-'+w+'.png'),fullPage:true})
    }
  }
  assert.deepEqual(issues,[])
  console.log('Passed 16 names, 64 timing and version checks, 7 widths, no network requests.')
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
