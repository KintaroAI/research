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
  let changed=[]
  if(fs.existsSync(path.join(root,"live/checked.json"))){
    const requests=read("live/live")
    assert.equal(requests.length,4*byId.size)
    for(const {i,stage,output:r} of requests){
      const s=byId.get(i),part=s.stages[stage],c=part.cli
      assert.equal(c.p,r.passages[0].stamp)
      assert.equal(data.saved[c.p][0][0],r.passages[0].body)
      assert.equal(c.answer,r.answer)
      assert.deepEqual(c.fact,r.follow?.fact||null)
      assert.equal(c.pos,r.ranking.findIndex(x=>x.stamp===s.source)+1)
      c.live.forEach(([id,n],j)=>{
        assert.equal(id,r.ranking[j].stamp)
        assert.ok(Math.abs(n-r.ranking[j].nll)<0.00000051)
      })
      assert.deepEqual(c.batch.slice(0,4).map(x=>x[0]),part.hint.top.map(x=>x[0]))
      if(stage==="final"&&c.p!==part.hint.p)changed.push(s)
    }
    console.log(requests.length,"saved live decisions checked,",changed.length,"changed final choices")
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
          const baseline=arm==='wide'||v!==s.base||!!flip
          assert.equal(await p.locator('#restoreSaved').evaluate(e=>e.hidden),!baseline)
          assert.equal((await p.locator('#replayHeading').textContent()).includes('baseline'),baseline)
          for(const [idx,key] of ['hint','oracle'].entries()){
            await p.locator('#provided button').nth(idx).click()
            const pick=key==='oracle'?s.source:s.stages.final.hint.p
            const [passage,memo]=data.saved[pick][Number(pick===s.source&&v!==s.base)]
            assert.equal(await p.locator('#directMemo').textContent(),memo)
            assert.equal(await p.locator('#directPassage').textContent(),passage)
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
  // In the same tab, switch to a case where the displayed winner dropped the true source.
  const miss=data.stories.find(s=>s.stages.final.hint.p!==s.source&&s.direct.oracle.note.some(v=>!v.name))
  if(data.n===65536)assert.ok(miss)
  if(miss){
    const v=miss.direct.oracle.note.findIndex(x=>!x.name)
    await p.evaluate(h=>location.hash=h,'#'+miss.i+'/hint/final/'+v+'/0/oracle')
    await p.waitForFunction(i=>document.querySelector('#story').value===String(i),miss.i)
    assert.equal(await p.locator('#chosen').textContent(),'Chosen passage #'+miss.stages.final.hint.p)
    assert.equal(await p.locator('#directMemo').textContent(),data.saved[miss.source][Number(v!==miss.base)][1])
    assert.equal(await p.locator('#memo').textContent(),data.saved[miss.stages.final.hint.p][0][1])
  }
  const change=data.stories.find(s=>s.stages.final.wide.p!==s.stages.final.global.p)||data.stories[0]
  await p.evaluate(h=>location.hash=h,'#'+change.i+'/wide/final/'+(1-change.base)+'/1/oracle')
  await p.waitForFunction(()=>document.querySelector('#scope button[aria-pressed=true]').textContent==='Up to 64')
  await p.locator('#replayHeading').click()
  const request=await p.locator('#request').textContent()
  assert.ok(JSON.parse(request).includes('pairs'))
  assert.ok((await p.locator('#instructions').textContent()).includes('#'+change.stages.final.global.p))
  await p.locator('#restoreSaved').click()
  assert.equal(await p.locator('#chosen').textContent(),'Chosen passage #'+change.stages.final.global.p)
  assert.equal(await p.locator('#request').textContent(),request)
  assert.equal(await p.locator('#restoreSaved').isVisible(),false)
  assert.equal(await p.locator('#cities button[aria-pressed="true"]').textContent(),'Latest visits')
  assert.equal(await p.locator('#names button[aria-pressed="true"]').textContent(),change.pair[change.base]+' · saved')
  await p.evaluate(h=>location.hash=h,'#'+change.i)
  await p.waitForFunction(()=>document.querySelector('#scope button[aria-pressed=true]').textContent==='Known book')
  assert.equal(await p.locator('#provided button[aria-pressed="true"]').textContent(),'Book winner')
  for(const s of changed){
    await p.evaluate(id=>location.hash="#"+id,s.i)
    const c=s.stages.final.cli
    await p.waitForFunction(t=>document.querySelector('#liveWords').textContent===t,data.saved[c.p][0][0])
    assert.ok(await p.locator('#liveTable').isVisible())
    assert.equal(await p.locator('#liveTable tr').count(),5)
    assert.ok((await p.locator('#liveGap').textContent()).includes('and '+c.pos+' in the command'))
    for(const width of [320,820,1366]){
      await p.setViewportSize({width,height:890})
      assert.ok(await p.evaluate(()=>document.body.scrollWidth<=innerWidth+1))
    }
    await p.locator('#names button').nth(1-s.base).click()
    assert.equal(await p.locator('#deployed').isVisible(),false)
  }
  assert.deepEqual(errors,[])
}
;(async()=>{
  const b=await chromium.launch({args:['--disable-gpu','--disable-background-networking']})
  try{await check(b)}finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
