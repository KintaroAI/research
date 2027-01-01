const {chromium}=require('playwright'),assert=require('node:assert/strict')
const fs=require('fs'),path=require('path'),{pathToFileURL,fileURLToPath}=require('url')
const site=path.resolve(process.argv[2])
;(async()=>{
 const browser=await chromium.launch({args:['--disable-gpu','--disable-background-networking']})
 try{
  const p=await browser.newPage({offline:true})
  let issues=[]
  p.on('request',r=>{if(!r.url().startsWith('file:'))issues.push(r.url())})
  p.on('pageerror',e=>issues.push(e.message))
  const start=pathToFileURL(path.join(site,'index.html')).href
  await p.goto(start)
  assert.equal(await p.locator('#activeCity').textContent(),'Lily · Boston')
  assert.equal(await p.locator('#moments button').count(),7)
  for(const at of [6,7,1,2,3,4,5]){
    await p.locator('#moments button').nth(at-1).click()
    assert.equal(await p.locator('#moments button.later').count(),7-at)
    const text=await p.locator('#packet').textContent()
    if(at===1){
      assert.equal(text,'')
      assert.equal(await p.locator('#handoff').isVisible(),false)
      assert.match(await p.locator('#used').textContent(),/city for Lily/)
    }else{
      const payload=JSON.parse(text.split('\n')[1]).observations
      assert.equal(payload.as_of,at)
      assert.equal(payload.passage.stamp,1)
      assert.equal(payload.facts.length,1)
      assert.equal(payload.facts[0].stamp,at<6?2:at)
      assert.equal(payload.facts[0].value,at<6?'Boston':at===6?'Chicago':'Oslo')
      assert(!text.includes('Paris'))
      assert.equal(await p.locator('#moments button.used').count(),2)
    }
  }
  await p.locator('#handoff summary').click()
  const rows=await p.evaluate(()=>JSON.parse(document.getElementById('data').textContent).replay)
  assert.equal(rows.cases.length,8)
  for(const [i,item] of rows.cases.entries()){
    await p.locator('#cases button').nth(i).click()
    assert.ok((await p.locator('#expected').textContent()).includes('#'+item.truth))
    assert.equal(await p.locator('#exampleLink').getAttribute('href'),'pickup.html#'+item.i+'/hint/early/'+item.base+'/0/hint')
    for(const [j,key] of [...new Set([item.truth,...item.choices.map(c=>c.id)])].entries()){
      await p.locator('#whichNote button').nth(j).click()
      for(const [k,card] of (await p.locator('#examples article').all()).entries()){
        assert.equal(await card.locator('p').last().textContent(),rows.notes[key][k])
        assert.ok((await card.locator('strong').textContent()).includes('#'+item.choices[k].id))
      }
    }
  }
  await p.locator('#cases button').first().click()
  for(const w of [1366,1090,820,768,550,390,320]){
    await p.setViewportSize({width:w,height:900})
    const response=p.locator('#moments button[aria-pressed=true] small')
    assert.equal(await response.isVisible(),w<=810)
    assert.equal(await response.textContent(),'Recall · Lily · Boston')
    await p.click('#global')
    assert.equal(await p.locator('#number').innerText(),'115 of 384 · 29.9%')
    await p.click('#hint')
    assert.equal(await p.locator('#number').innerText(),'339 of 384 · 88.3%')
    assert.match(await p.locator('#results').innerText(),/9,289/)
    await p.check('#dual')
    assert.match(await p.locator('#results').innerText(),/15,105/)
    await p.click('button[value="10000"]')
    assert.equal(await p.locator('#units').innerText(),'10,000')
    await p.uncheck('#dual');await p.click('button[value="384"]')
    const spill=await p.evaluate(()=>document.body.scrollWidth>innerWidth)
    assert(!spill,'overflow at '+w)
  }
  const todo=new Set([start]), seen=new Set(), anchors=[]
  for(const u of todo){
    await p.goto(u)
    assert((await p.title()).length>0,u)
    assert(await p.locator('h1').count(),u)
    const links=await p.locator('a[href]').evaluateAll(a=>a.map(x=>x.href))
    for(const l of links){
      if(l.startsWith('https:'))continue
      const [base,hash]=l.split('#')
      if(!l.startsWith('file:')||!fs.existsSync(fileURLToPath(base))||!base.startsWith(pathToFileURL(site).href))issues.push([u,l])
      else if(base.endsWith('.html')){
       todo.add(base)
       if(hash&&!hash.includes('/')&&['guide.html','index.html'].some(name=>base.endsWith(name)))anchors.push([base,hash])
      }
    }
    seen.add(u)
  }
  for(const [url,hash] of anchors){
    await p.goto(url)
    if(!await p.evaluate(id=>document.getElementById(id)!=null,hash))issues.push([url,hash])
  }
  console.log('verified',seen.size,'linked pages,',anchors.length,'fragments')
  assert.deepEqual(issues,[])
 }finally{await browser.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
