'use strict';
const {chromium}=require('playwright');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const path=require('node:path');
async function verify(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try{
    const tab=await browser.newPage({offline:true,viewport:{width:1180,height:900}}),problems=[];
    const page=pathToFileURL(path.resolve(process.argv[2])).href;
    tab.on('request',r=>{if(!r.url().startsWith('file:'))problems.push(r.url())});
    tab.on('pageerror',e=>problems.push(e.message));
    await tab.goto(page);
    assert.equal(await tab.getAttribute('#transfer','aria-pressed'),'true');
    assert.equal(await tab.locator('#plot tbody tr').count(),4);
    assert.equal(await tab.locator('#compare .block').count(),2);
    const expected=await tab.evaluate(()=>({
      sibling:D.transfer.summary.Main.effects['SiblingJoint-CopyJoint'].mean.mean,
      split:D.transfer.summary.Main.effects['SplitJoint-CopyJoint'].mean.mean,
      small:D.scale.checks.Both.contrasts.Child.ShortContiguous.mean,
      large:D.scale.checks.Both.contrasts.Child.LongContiguous.mean
    }));
    const label=x=>(x<0?'−':x>0?'+':'')+(Math.abs(x)*100).toFixed(2)+' points';
    const cards=()=>tab.locator('#compare .big').allTextContents();
    assert.deepEqual(await cards(),[expected.sibling,expected.split].map(label));
    await tab.selectOption('#bank','Old');
    await tab.selectOption('#place','Gap');
    await tab.selectOption('#pick','Sibling');
    await tab.locator('#number').fill('15');await tab.locator('#number').press('Enter');
    await tab.locator('#number').blur();
    const text=()=>tab.locator('#story .piece p').allTextContents();
    const source=await text();
    assert.equal(await tab.locator('#story .gap').count(),3);
    await tab.click('#scale');
    assert.match(tab.url(),/#scale$/);
    assert.equal(await tab.inputValue('#space'),'Gap');
    await tab.selectOption('#size','Short');
    assert.deepEqual(await text(),source);
    await tab.selectOption('#size','Long');
    assert.notDeepEqual(await text(),source);
    await tab.selectOption('#space','Contiguous');
    assert.deepEqual(await cards(),[expected.small,expected.large].map(label));
    await tab.selectOption('#route','Reopen');
    assert.equal(await tab.locator('#compare .block').count(),0);
    await tab.selectOption('#route','Direct');
    await tab.selectOption('#metric','links');
    assert.match(await tab.innerText('#chartCaption'),/correct links/);
    await tab.selectOption('#metric','wins');
    await tab.click('#prev');assert.equal(await tab.inputValue('#number'),'14');
    await tab.click('#next');assert.equal(await tab.inputValue('#number'),'15');
    await tab.click('#archive summary');
    assert.match(await tab.innerText('#recText'),/1,881 of 2,048 complete messages.* 0 from Starting Split/);
    await tab.selectOption('#recUnit','tokens');
    assert.match(await tab.innerText('#recText'),/130,870 of 131,072 subwords.*32,767 from Starting Split/);
    await tab.selectOption('#recWriter','old');
    assert.match(await tab.innerText('#recText'),/13,271 from F314 Eight/);
    await tab.click('#numbers summary');await tab.click('#settingsDetail summary');
    const result=await tab.evaluate(()=>{
      let views=0, paths=0, examples=0, comparisons=0;
      const fraction=x=>(100*x).toFixed(2)+'%';
      function verifyTable(rows,metric,scale){
        if($('#plot tbody').rows.length!==rows.length)throw Error('Count of comparison rows');
        for(const [j,[name,left,right]] of rows.entries()){
          const cells=$('#plot tbody').rows[j].cells;
          const a=left[metric]/left.n/(metric==='wins'?1:3);
          const b=right[metric]/right.n/(metric==='wins'?1:3);
          const c=scale?right.pieceCount/right.n/4:(a+b)/2;
          if(!cells[0].textContent.startsWith(name)||cells[1].textContent!==fraction(a)||
              cells[2].textContent!==fraction(b)||cells[3].textContent!==fraction(c))throw Error('Wrong score '+name);
          comparisons++;
        }
        if(/NaN|undefined|\[object Object\]/.test(document.body.textContent.split('Open TinyStories')[0]))throw Error('Missing result');
        views++;
      }
      function verifyExamples(){
        const ctx=active(), data=ctx.data;
        const changes=new Set();
        for(let j=0;j<D.sample;j++){
          const order=data.truth[j].join('');
          const ok=ctx.results.map(s=>D.paths[s.choice[j]].join('')===order);
          if(new Set(data.truth[j]).size!==4||data.text[j].length!==4)throw Error('Missing text');
          if(Number(ok[1])-Number(ok[0])!==identify(ctx,j).diff)throw Error('Incorrect exact gain');
          changes.add(identify(ctx,j).diff);
          paths+=2;
        }
        for(const [id,sign] of [['fix',1],['cost',-1]]){
          const button=$('#'+id);
          if(button.disabled===changes.has(sign))throw Error('Incorrect search control');
          if(!button.disabled){
            button.click();if(identify(ctx,at).diff!==sign)throw Error('Wrong gain/loss');
          }
        }
        for(let i=0;i<4;i++){
          $('#arrange').value=String(i);example();
          const order=[data.truth[at],...ctx.results.map(s=>D.paths[s.choice[at]]),[0,1,2,3]][i];
          const nodes=$('#story').querySelectorAll('.piece');
          if(nodes.length!==4)throw Error('Missing story fragments');
          order.forEach((k,j)=>{
            const node=nodes[j];
            if(node.querySelector('p').textContent!==data.text[at][k]||
               node.querySelector('span').textContent!=='ABCD'[k])throw Error('Fragment/order mismatch');
          });
        }
        examples++;
      }
      for(const sample of ['Main','Old'])for(const reader of ['Joint','One'])for(const metric of ['wins','links']){
        $('#bank').value=sample;$('#reader').value=reader;$('#metric').value=metric;
        $('#transfer').click();
        const prefix=sample==='Main'?'':'Old', models=['Copy','Sibling','Split'];
        if(reader==='Joint')models.push('Random');
        verifyTable(models.map(name=>{
          const m=name==='Random'?'SplitRandom':name+reader;
          return [name,...['Contiguous','Gap'].map(s=>D.transfer.panels[prefix+s].scores[m])];
        }),metric,false);
        for(const w of ['Split','Sibling'])for(const place of ['Contiguous','Gap']){
          $('#pick').value=w;$('#place').value=place;example();verifyExamples();
        }
      }
      for(const place of ['Contiguous','Gap'])for(const route of Object.keys(routes))for(const metric of ['wins','links']){
        $('#metric').value=metric;$('#route').value=route;$('#space').value=place;
        $('#scale').click();
        verifyTable(['Start','Child','Both','Parent'].map(n=>[
           n,D.scale.panels['Short'+place].scores[n].Direct,D.scale.panels['Long'+place].scores[n][route]
        ]),metric,true);
        for(const model of ['Start','Both','Parent'])for(const size of ['Short','Long']){
          $('#size').value=size;$('#pickScale').value=model;example();verifyExamples();
        }
      }
      return {views,paths,examples,comparisons};
    });
    assert.equal(result.views,28);
    assert.equal(result.comparisons,108);
    assert.equal(result.examples,152);
    assert.equal(result.paths,19456);
    for(const width of [320,375,560,768,1100,1440]){
      await tab.setViewportSize({width,height:830});
      for(const view of ['transfer','scale']){
        await tab.click('#'+view);
        await tab.selectOption('#metric','wins');
        if(view==='transfer'){
          await tab.selectOption('#bank','Main');await tab.selectOption('#reader','Joint');
        }else await tab.selectOption('#route','Direct');
        const rec=await tab.evaluate(()=>({
          flow:document.documentElement.scrollWidth-innerWidth,
          cells:[...$('#plot').querySelectorAll('td,th')].filter(x=>x.scrollWidth-x.clientWidth>2).map(x=>x.textContent)
        }));
        assert.ok(rec.flow<=0,JSON.stringify({width,view,rec}));
        assert.deepEqual(rec.cells,[],JSON.stringify({width,view,rec}));
        await tab.click('#jump');await tab.click('#next');
        await tab.selectOption('#arrange','0');
        assert.equal(await tab.locator('#story .piece').count(),4);
      }
    }
    await tab.goto(page+'#scale');
    await tab.reload();
    assert.equal(await tab.getAttribute('#scale','aria-pressed'),'true');
    assert.deepEqual(await cards(),[expected.small,expected.large].map(label));
    await tab.goto(page+'#transfer');
    assert.equal(await tab.getAttribute('#transfer','aria-pressed'),'true');
    assert.deepEqual(problems,[]);
    console.log('Offline Chromium passed',JSON.stringify(result),'six viewport widths');
  }finally{await browser.close()}
}
verify().catch(e=>{console.error(e);process.exitCode=1});
