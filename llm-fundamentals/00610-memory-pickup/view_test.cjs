/* Offline browser check. Usage: node view_test.cjs pickup.html path/to/split */
const {chromium}=require('playwright')
const assert=require('node:assert/strict')
const fs=require('node:fs')
const path=require('node:path')
const {pathToFileURL}=require('node:url')
const url=pathToFileURL(process.argv[2]).href, root=process.argv[3]
function read(key){return fs.readFileSync(path.join(root,key+'.jsonl'),'utf8').trim().split('\n').map(JSON.parse)}
async function check(browser) {
  const p=await browser.newPage({offline:true})
  const errors=[]
  p.on('pageerror',e=>errors.push(e.message))
  p.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())})
  await p.goto(url)
  const data=await p.evaluate(()=>JSON.parse(document.querySelector('#data').textContent))
  assert.deepEqual(data.stats,JSON.parse(fs.readFileSync(path.join(root,'scores.json'),'utf8')))
  assert.deepEqual(data.calendar,read('visits'))
  const byId=new Map(data.stories.map(s=>[s.i,s]))
  const time=x=>x===null?null:x+(x<=data.n/4?16:32)
  for(const q of read('queries')){
    const s=byId.get(q.i)
    assert.deepEqual(s.pair,q.pair)
    assert.equal(s.source,time(q.stamp))
    assert.equal(s.base,q.base)
  }
  const docs=read('docs'),index=read('index'),notes=read('notes')
  for(const [key,ctx] of Object.entries(data.saved)){
    const j=Number(key)-(Number(key)<=data.n/4+16?16:32)-1
    const fields=docs[j].alt?['body','alt']:['body']
    assert.deepEqual(ctx,fields.map(k=>[docs[j][k],notes[index[j][k]].text]))
  }
  let selections=0, lookups=0, joins=0
  for(const r of read('routes')){
    const part=byId.get(r.i).stages[r.stage]
    assert.equal(part.cue,r.cue)
    assert.equal(part.at,time(r.at))
    for(const k of ['hint','global','wide'])if(r[k]){
      const decision=part[k]
      assert.equal(decision.p,time(r[k].picks.open4))
      assert.equal(decision.tokens,r[k].costs.open4)
      assert.deepEqual(decision.top.map(x=>x[0]),r[k].notes.slice(0,4).map(time))
      selections++
    }
  }
  for(const r of read('reads'))if(['global','hint','wide'].includes(r.arm)){
    const a=byId.get(r.i).stages[r.stage][r.arm]
    assert.deepEqual(a.rows,r.rows)
    assert.equal(a.strict,r.strict)
    lookups++
  }
  for(const r of read('joins'))if(r.view!=='fixture'){
    const a=byId.get(r.i).direct[r.arm][r.view][r.version]
    assert.equal(a.name,r.visible)
    assert.equal(a.strict,r.strict)
    assert.deepEqual(a.answers,r.rows.map(x=>x.answer))
    joins++
  }
  console.log(byId.size,'stories,',selections,'selections,',lookups,'lookups,',joins,'direct views checked')
  for(const width of [1366,1024,820,790,560,390,320]){
    await p.setViewportSize({width,height:890})
    const old=await p.locator('#story').inputValue()
    await p.click('#prev')
    assert.notEqual(await p.locator('#story').inputValue(),old)
    await p.click('#next')
    await p.selectOption('#story',String(data.stories[0].i))
    const s=data.stories[0]
    for(const i of [0,1,3,2]){
      await p.locator('#steps button').nth(i).click()
      const stage=['eight','longer','final','early'][i]
      assert.equal(await p.locator('#cue').textContent(),s.stages[stage].cue)
      assert.equal(await p.locator('#direct').isVisible(),stage==='final')
    }
    for(const [n,arm] of ['wide','global','hint'].entries()){
      await p.locator('#scope button').nth([2,1,0][n]).click()
      const d=s.stages.final[arm]
      assert.equal(await p.locator('#chosen').textContent(),d.p?'Chosen passage #'+d.p:'Empty result')
      for(const v of [0,1]){
        await p.locator('#names button').nth(v).click()
        for(const flip of [1,0]){
          await p.locator('#cities button').nth(flip).click()
          const row=d.rows.find(r=>r.version===v&&Number(r.flip)===flip)
          const text=row.visit?row.visit.name+' → '+row.visit.city:'No supported name'
          assert.equal(await p.locator('#outcome .answer').textContent(),text)
          for(const [idx,key] of ['hint','oracle'].entries()){
            await p.locator('#provided button').nth(idx).click()
            const rows=await p.locator('#directRows tr').evaluateAll(rs=>rs.map(r=>[...r.cells].map(c=>c.textContent)))
            for(const [j,view] of ['source','note','augmented','cast'].entries()){
              const a=s.direct[key][view][v].answers
              assert.deepEqual(rows[j].slice(1,3),a.slice(2*flip,2*flip+2).map(x=>x||'—'))
            }
          }
        }
      }
    }
    for(const key of await p.locator('#jump option').evaluateAll(os=>os.map(o=>o.value).slice(1))){
      await p.selectOption('#jump',key)
      assert.equal(await p.locator('#jump').inputValue(),'')
    }
    await p.evaluate(()=>document.querySelectorAll('details').forEach(d=>d.open=true))
    const spill=await p.evaluate(()=>[...document.querySelectorAll('body,section,table,article,main,div,details,pre,p')]
      .filter(e=>e.clientWidth>0&&e.scrollWidth>e.clientWidth+2).map(e=>[e.id,e.tagName,e.clientWidth,e.scrollWidth]))
    assert.deepEqual(spill,[])
    console.log(width+'px controls and layout passed')
  }
  const hash='#'+data.stories[1].i+'/global/final/1/1/oracle'
  await p.goto('about:blank')
  await p.goto(url+hash)
  assert.equal(await p.locator('#story').inputValue(),String(data.stories[1].i))
  assert.equal(await p.locator('#names button[aria-pressed="true"]').textContent().then(x=>x.split(' ')[0]),data.stories[1].pair[1])
  assert.equal(await p.locator('#cities button[aria-pressed="true"]').textContent(),'Swap cities')
  assert.deepEqual(errors,[])
}
;(async()=>{
  const b=await chromium.launch({args:['--disable-gpu','--disable-background-networking']})
  try{await check(b)}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
