'use strict';
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const path=require('node:path');
async function run(){
  const browser=await chromium.launch({args:['--no-sandbox']});
  try{
    const tab=await browser.newPage({offline:true}), errors=[];
    tab.on('pageerror',e=>errors.push(e.message));
    tab.on('request',r=>{if(!r.url().startsWith('file:'))errors.push(r.url())});
    await tab.goto(pathToFileURL(path.resolve(process.argv[2])).href);
    const sentences=()=>tab.locator('#answers blockquote').allTextContents();
    const check=async(s,x)=>assert.match(await tab.innerText(s),x);
    const rows=await tab.evaluate(()=>{
      const seen=new Set(), yes={Two:0,One:0,Charge:0};
      for(let t=0;t<5;t++)for(let n=0;n<8;n++)for(let o=0;o<4;o++)for(let b=0;b<(t===4?8:32);b++){
        const {key,i}=lookup(t,b,n,o);
        seen.add([key,i].join('.'));
        const p=D.panels[key], [q,a,c,y]=p.trials[i];
        for(const [method,ans] of Object.entries(p.picks)){
          const r=story(key,i,method);
          if(r.q!==p.text[q]||r.y!==y||r.answers[0]!==p.text[a]||r.answers[1]!==p.text[c]||
             r.pick!==ans[i]||r.wins!==Number(ans[i]===y)+Number(ans[i^1]===p.trials[i^1][3]))throw Error('Wrong saved choice');
        }
        if(p.picks.Script[i]!==y)throw Error('Role script missed');
        if(p.picks.Directed[i]===y)yes[key]++;
        choose(t,b,n,o,'Directed',false,false);
        if($('#query').textContent!==p.text[q]||$('.good blockquote').textContent!==p.text[[a,c][y]])throw Error('Wrong sentence');
        if($('#answers .chosen.won').textContent!==''&&p.picks.Directed[i]!==y)throw Error('False positive');
      }
      return [seen.size,yes];
    });
    assert.deepEqual(rows,[4352,{Two:1747,One:239,Charge:568}]);
    await tab.reload();
    await check('#query',/^Jack gave a ball to Bob today\.$/);
    const before=await sentences();
    assert.deepEqual(before,['Jack received the ball from Bob today.','Bob received the ball from Jack today.']);
    await check('.good',/Bob received/);await check('#reaction',/Missed/);
    await tab.click('#swap');
    assert.deepEqual(await sentences(),before);
    await check('#query',/^Bob gave a ball to Jack today\.$/);
    await check('.good',/Jack received/);await check('#reaction',/Correct/);
    await tab.click('#swap');await tab.click('#flip');
    await check('.good',/Jack gave the ball/);
    await tab.click('#frame');
    await check('#query',/Bob received a ball from Jack/);
    await check('.good',/Jack gave the ball/);
    await tab.click('#frame');await tab.click('#flip');
    await tab.selectOption('#model','LM');await check('#reaction',/Correct/);
    await tab.click('#mode button:nth-child(4)');
    assert.equal(await tab.inputValue('#model'),'Directed');
    await tab.reload();
    assert.match(tab.url(),/#panel=Charge&case=9&method=Directed$/);
    await check('#query',/Jack charged Bob/);await check('.good',/Bob paid Jack/);
    await tab.selectOption('#model','Preposition');await check('#reaction',/Missed/);
    await tab.selectOption('#model','Script');await check('#reaction',/Correct/);
    await tab.click('#mode button:last-child');assert.ok(await tab.isHidden('#flip'));
    await tab.click('#facts summary');await tab.selectOption('#names','3');await tab.selectOption('#item','3');
    await tab.check('#qp');await tab.check('#rp');
    await check('#query',/^Today Alex carried a bike to school\.$/);
    await check('.good',/Today Alex carried the bike/);
    await tab.click('#again');await tab.selectOption('#measure','strict');
    await check('#sample',/37 \/ 768/);await tab.click('#example');await check('#pair',/2 of 2/);
    assert.deepEqual(await tab.locator('#growth .gain').allTextContents(),['+46.58 points','−0.52 points','−13.28 points']);
    for(const width of [320,375,520,768,1100]){
      await tab.setViewportSize({width,height:800});
      await tab.click('#mode button:nth-child(4)');
      await tab.selectOption('#names','5');
      assert.ok(await tab.evaluate(()=>document.body.scrollWidth<=innerWidth));
      await tab.click('#mode button:first-child');
      await tab.selectOption('#model','Mention');
      assert.ok(await tab.isDisabled('#example'));
      await tab.selectOption('#model','Directed');
    }
    assert.deepEqual(errors,[]);
    console.log('Verified 4,352 saved role trials, methods, reversal controls, gains, strict pairs and five widths offline');
  } finally {
    await browser.close();
  }
}
run().catch(e=>{console.error(e);process.exitCode=1});
