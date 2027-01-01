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
  for(const w of [1366,1090,820,768,550,390,320]){
    await p.setViewportSize({width:w,height:900})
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
