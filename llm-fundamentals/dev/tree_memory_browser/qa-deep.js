// Check a generated F324 guide offline with Node.js, Playwright and Chromium.
// NODE_PATH="$HOME/node_modules" node qa-deep.js deep.html
'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const path=require('node:path');
const {pathToFileURL}=require('node:url');

function recount(){
  const leading=new Set(source.freq.map((_,i)=>i).sort((a,b)=>source.freq[b]-source.freq[a]||a-b).slice(0,100));
  const common=truth.map(id=>Number(leading.has(id)));
  const distinct=new Set();
  const first=truth.map(id=>{
    if(distinct.has(id)) return 0;
    distinct.add(id);
    return 1;
  });
  const sum=x=>x.reduce((a,b)=>a+b,0);
  const facts=[truth.length,source.vocab.length,sum(common),sum(first)];
  const counts=[];
  for(const [label,levels] of Object.entries(reads)){
    for(let d=0;d<6;d++){
      const ids=levels[d];
      const got=[0,0,0,0,0,0];
      let complete=0;
      let best=0;
      for(let i=0;i<truth.length;i++){
        if(ids[i]>=10000) throw Error('Invalid token');
        const hit=+(ids[i]===truth[i]);
        got[0]+=hit;
        complete+=hit;
        if((i+1)%256===0){got[5]+=Number(complete===256);complete=0;}
        best+=hit;
        if((i+1)%(8<<d)===0){
          got[1]+=Number(best===(8<<d));
          best=0;
        }
        got[common[i]?2:3]+=hit;
        got[4]+=hit*first[i];
      }
      if(got.some((n,k)=>n!==source.models[label].counts[d][k])) throw Error('Recount mismatch '+label+' '+d);
      counts.push(got);
    }
  }
  return [facts,counts.length,source.models.F279.counts[4][1],source.models.F279.counts[5].slice(0,2)];
}

async function layout(page){
  const errors=await page.evaluate(()=>{
    const list=['.wrap','.plot','.cols','.rows button','.readout','.arrows','.tree-card','.level','#words','.text','article','table','footer'];
    return [document.documentElement,...document.querySelectorAll(list.join(','))]
      .filter(el=>el.clientWidth>0 && el.scrollWidth>el.clientWidth+1)
      .map(el=>[el.nodeName,el.id,el.className,el.clientWidth,el.scrollWidth]);
  });
  assert.deepEqual(errors,[],'Overflow at '+page.viewportSize().width+' '+JSON.stringify(errors));
}

async function inspect(page){
  const by=id=>page.locator('#'+id);
  const data=()=>page.evaluate(()=>[state.a,state.b,state.d,state.row,state.metric]);
  const text=id=>by(id).textContent();
  const number=async n=>{
    await by('number').fill(String(n));
    await by('number').press('Enter');
  };
  assert.deepEqual(await data(),['Plain','Random',5,0,0]);
  if(await by('budget').count()){
    assert.equal(await by('budget').locator('table').count(),7);
    assert.equal(await by('budget').locator('tbody tr').count(),27);
    assert.match(await text('budget'),/91\.68%/);
    await by('long').locator('summary').click();
    assert.equal(await by('long').locator('table').first().isVisible(),true);
    await layout(page);
    await by('long').locator('summary').click();
    await by('trajectory').locator('summary').click();
    assert.equal(await by('trajectory').locator('table').isVisible(),true);
    await layout(page);
    await by('trajectory').locator('summary').click();
  }
  if(await by('packed').count()){
    await by('rounds').locator('summary').click();
    await layout(page);
    assert.equal(await by('rounds').locator('tbody tr').count(),3);
    await by('rounds').locator('summary').click();
    await by('packed-prev').click();
    assert.equal(await text('packed-index'),'512 of 512');
    await by('packed-next').click();
    assert.equal(await text('packed-index'),'1 of 512');
    await by('packed-next').click();
    assert.equal(await text('packed-index'),'2 of 512');
    const keys=await by('packed-choice').locator('option').evaluateAll(list=>list.map(x=>x.value));
    assert.equal(keys.length,16);
    for(const [i,key] of keys.entries()){
      await by('packed-choice').selectOption(key);
      await by('packed-chunk').selectOption({index:i%4});
      const score=await page.evaluate(([k,part])=>{
        const first=256+part*64, ids=unpack(source.storage.rows[k].edits);
        const x=truth.slice(first,first+64), y=ids.slice(first,first+64);
        const join=row=>Array.from(row,t=>pieces[t]).join('');
        return [join(x),join(y),x.filter((t,j)=>t!==y[j]).length];
      },[key,i%4]);
      assert.equal(await text('packed-in'),score[0]);
      assert.equal(await text('packed-out'),score[1]);
      assert.equal(await by('packed-out').locator('.miss').count(),score[2]);
      await layout(page);
    }
  }
  if(await by('multi').count()){
    await by('multi').click();
    assert.deepEqual(await data(),['Plain','Multi',5,0,0]);
    assert.equal(await text('b-head'),'Multi');
    await layout(page);
    await by('metric').selectOption('5');
    await by('depth-3').click();
    const whole=await page.evaluate(()=>source.models.Multi.counts[3][5]);
    assert.equal(await text('counts'),'Plain 57 · Multi '+whole+' · out of 512');
    await by('reset').click();
  }
  assert.equal(await by('depths').locator('button').count(),6);
  assert.equal(await by('map').locator('svg').count(),6);
  assert.equal(await by('text1').locator('span').count(),64);
  assert.match(await text('counts'),/out of 131,072$/);
  assert.match(await text('cost'),/1,024 bytes$/);
  await layout(page);
  await by('depth-4').click();
  assert.equal(await by('level-4').getAttribute('aria-pressed'),'true');
  assert.match(await text('cost'),/2,048 bytes$/);
  await by('metric').selectOption('1');
  assert.match(await text('counts'),/out of 1,024$/);
  await by('right').selectOption('F279');
  assert.match(await text('counts'),/F279 2 · out of 1,024$/);
  await by('left').selectOption('F279');
  assert.deepEqual(await data(),['F279','Plain',4,0,1]);
  await by('right').selectOption('Start');
  const denominators=['85,317','45,755','3,930'];
  for(let k=0;k<3;k++){
    await by('metric').selectOption(String(k+2));
    assert((await text('counts')).endsWith('out of '+denominators[k]));
  }
  await by('level-5').press('Enter');
  assert.deepEqual(await data(),['F279','Start',5,0,4]);
  await layout(page);
  await by('prev').click();
  assert.equal(await text('story'),'Passage 512');
  await by('next').click();
  assert.equal(await text('story'),'Passage 1');
  await number(313);
  assert.equal(await text('story'),'Passage 313');
  await number(555);
  assert.equal(await by('number').inputValue(),'313');
  await by('search').fill('no assigned passage 987654321');
  assert.equal(await text('counter'),'No matches');
  assert.equal(await by('workspace').isVisible(),false);
  assert.equal(await by('prev').isDisabled(),true);
  await by('search').fill('SCARF');
  assert.equal(await by('workspace').isVisible(),true);
  assert((await text('text0')).toLowerCase().includes('scarf'));
  await number(1);
  assert.equal(await by('search').inputValue(),'');
  const pos=await text('position');
  await by('later').click();
  assert.notEqual(await text('position'),pos);
  await by('earlier').click();
  assert.equal(await text('position'),pos);
  await by('seek').press('End');
  assert.equal(await text('position'),'256');
  await by('wide').check();
  assert.equal(await by('text0').locator('span').count(),256);
  await by('text0').locator('span').nth(97).click();
  assert.equal(await text('position'),'98');
  await page.evaluate(()=>{
    for(const [i,model] of [truth,reads.F279[5],reads.Start[5]].entries()){
      const id=model[97];
      if($('text'+i).querySelector('.active').textContent!==pieces[id]) throw Error('Misaligned text');
      if(!$('id'+i).textContent.startsWith('#'+id)) throw Error('Misaligned ID');
      const lost=truth.slice(0,256).filter((t,p)=>model[p]!==t).length;
      if($('text'+i).querySelectorAll('.miss').length!==lost) throw Error('Miscounted misses');
    }
  });
  await layout(page);
  await by('reset').click();
  await by('metric').selectOption('5');
  await by('depth-3').click();
  assert.equal(await text('counts'),'Plain 57 · Random 351 · out of 512');
  await by('win1').click();
  assert.equal(await text('b-count'),'256 / 256 correct');
  assert.notEqual(await text('a-count'),'256 / 256 correct');
  await by('reset').click();
  for(let i=0;i<2;i++){
    if(await by('win'+i).isEnabled()){
      await by('win'+i).click();
      assert.match(await text('id'+(1+i)),/correct$/);
      assert.match(await text('id'+(2-i)),/miss$/);
    }
  }
  await by('left').selectOption('F279');
  await by('right').selectOption('Start');
  await by('metric').selectOption('1');
  await by('depth-4').click();
  assert.equal(await by('win0').isEnabled(),true);
  await by('win0').click();
  assert.equal(await by('wide').isChecked(),true);
  await page.evaluate(()=>{
    const pos=offset()+state.pos;
    const first=Math.floor(pos/128)*128;
    for(let k=first;k<first+128;k++){
      if(reads.F279[4][k]!==truth[k]) throw Error('Lost exact span');
      if(k<pos && reads.Start[4][k]!==truth[k]) throw Error('Did not jump to first error');
    }
    if(reads.Start[4][pos]===truth[pos]) throw Error('Expected a mismatch');
    if(document.activeElement.id!=='words') throw Error('Expected active comparison');
  });
  for(const idx of [0,2,3,4]){
    await by('metric').selectOption(String(idx));
    await by('win0').click();
    await page.evaluate(idx=>{
      const pos=offset()+state.pos,id=truth[pos];
      if(reads.F279[4][pos]!==id||reads.Start[4][pos]===id) throw Error('Expected different outcomes');
      if(idx===4 && truth.indexOf(id)!==pos) throw Error('Expected first instance of ID');
      if(idx===2||idx===3){
        const rank=source.freq.filter((n,i)=>n>source.freq[id]||(n===source.freq[id]&&i<id)).length;
        if((rank<100)!==(idx===2)) throw Error('Wrong frequency class');
      }
    },idx);
  }
  await by('reset').click();
  assert.deepEqual(await data(),['Plain','Random',5,0,0]);
  assert.equal(await by('wide').isChecked(),false);
  assert.equal(await by('search').inputValue(),'');
}

(async()=>{
  const file=pathToFileURL(path.resolve(process.argv[2]||'deep.html')).href;
  const widths=(process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number);
  const browser=await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking']});
  try{
    const errors=[];
    for(const enabled of [true,false]){
      for(const width of enabled?widths:[widths[0],widths[widths.length-1]]){
        const page=await browser.newPage({viewport:{width,height:960},javaScriptEnabled:enabled});
        page.setDefaultTimeout(7000);
        page.on('pageerror',e=>errors.push(e.message));
        page.on('request',r=>{if(r.url()!==file)errors.push(r.url())});
        await page.context().setOffline(true);
        await page.goto(file);
        assert.equal(await page.locator('header a[href="index.html"]').count(),1);
        if(enabled){
          if(width===widths[0]){
            const count=await page.locator('#multi').count()?30:24;
            assert.deepEqual(await page.evaluate(recount),[[131072,10000,85317,3930],count,2,[93379,0]]);
          }
          await inspect(page);
        }else{
          assert.equal(await page.locator('noscript table tbody tr').count(),6);
          assert.equal(await page.locator('#inspect').isVisible(),false);
          await layout(page);
        }
        assert.deepEqual(errors,[]);
        await page.close();
        console.log(width,enabled?'interactive':'static','OK');
      }
    }
  }finally{await browser.close()}
})().catch(err=>{console.error(err);process.exitCode=1});
