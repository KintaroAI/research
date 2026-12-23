const {chromium}=require("playwright");
const {pathToFileURL}=require("url");
const path=require("path");
const assert=require("assert").strict;
const file=process.argv[2];
assert.ok(file, "Supply the path to comparison.html");
(async()=>{
  const browser=await chromium.launch();
  try{
    for (const width of [1376,1024,768,390,320]){
      const page=await browser.newPage({viewport:{width,height:980}});
      const errors=[];
      page.on("pageerror",e=>errors.push(e.message));
      page.on("request",r=>{if(!r.url().startsWith('file:'))errors.push('External request');});
      page.setDefaultTimeout(4000);
      await page.goto(pathToFileURL(path.resolve(file)).href);
      assert.deepEqual(errors,[]);
      assert.equal(await page.locator("#squares .on").count(),2);
      assert.equal(await page.locator("#squares .trial").count(),1);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
      if(width===1376 || width===390){
        const get=sel=>page.locator(sel).innerText();
        const click=sel=>page.locator(sel).click();
        const choose=(sel,value)=>page.selectOption(sel,value);
        assert.equal(await get('#contestTitle'),'Tick 48');
        assert.match(await get('#extent'),/1,999,938.*62,498/);
        const verdict=()=>page.evaluate(()=>{
          const i=Number(document.getElementById("position").value), d=JSON.parse(document.getElementById("data").textContent);
          const a=d.ids[i], b=d.after[i], t=48+16*i;
          if((document.getElementById("tick").value)!==String(t))throw Error('verdict tick');
          for(const [k,box] of [...document.querySelectorAll("#squares span")].entries()){
            if(box.classList.contains("on")!==a.slice(0,2).includes(k))throw Error("wrong active ID");
            if(box.classList.contains("trial")!==(a[2]===k))throw Error("wrong challenger");
          }
          if(!document.getElementById('outcome').innerText.endsWith('T'+(b[0]+1)+' + T'+(b[1]+1)))throw Error("wrong next pair");
          if([...document.querySelectorAll("#entrants tr")].some((tr,j)=>tr.cells[2].textContent!==(d.errors[i][j]*1000).toFixed(4)))throw Error("wrong MSE");
          return t;
        });
        await verdict();
        await click("#next");
        assert.equal(await verdict(),64);
        await click("#prev");
        if(await page.locator('#nextChange').isEnabled()){
          await click("#nextChange");
          assert.equal(await get('#status'),'Switch');
          await verdict();
        }
        await click("#early");
        await click("#nextVisit");
        assert.equal(await verdict(),2016);
        assert.match(await get('#visit'),/Discs → Breakout.*mixed/);
        await choose("#zoom","visit");
        await choose("#period","shown");
        assert.match(await get('#extent'),/4,000.*125/);
        await choose("#world","3");
        assert.match(await get('#usageNote'),/^62 updates and 1 contest/);
        await choose("#world","1");
        assert.match(await get('#usageNote'),/^3,938 updates and 124 contests/);
        await choose("#world","0");
        assert.match(await get('#usageNote'),/^0 updates and 0 contests/);
        await choose('#world','4');
        await choose("#location","2");
        assert.equal(await verdict(),4016);
        await click("#next");
        assert.equal(await verdict(),4032);
        await click("#middle");
        assert.equal(await verdict(),500000);
        await click("#late");
        assert.equal(await verdict(),820016);
        assert.match(await get('#extent'),/360,000.*11,250/);
        await click("#last");
        assert.equal(await verdict(),1000000);
        assert.equal(await get('#from'),'No further training');
        await choose('#period','all');
        await choose('#world','3');
        assert.match(await get('#usageNote'),/^30,938 updates and 499 contests/);
        await choose('#world','4');
        await choose("#zoom","16");
        await page.locator("#position").press("ArrowLeft");
        assert.equal(await verdict(),999984);
        await page.locator("#position").press("Home");
        assert.equal(await verdict(),999760);
        await page.locator("#bands").click({position:{x:1,y:63}});
        assert.equal(await verdict(),999760);
        await page.fill("#tick","99977");
        await page.locator("#tick").press("Enter");
        assert.equal(await verdict(),99984);
        await click("#play");
        await page.waitForTimeout(410);
        if(await page.locator('#play').getAttribute('aria-pressed')==="true") await click("#play");
        assert.ok((await verdict())>99984);
        await choose("#save","0");
        assert.equal(await page.locator('#readings tr').count(),13);
        assert.ok(await page.locator("#findSave").isDisabled());
        await click("#nextSave");
        await click("#findSave");
        assert.equal(await verdict(),6000);
        await choose("#model","9");
        await choose("#skill","3");
        await choose("#save","14");
        await click("#findSave");
        assert.equal(await verdict(),1000000);
        assert.equal(await page.locator('#readings .selected').count(),2);
        assert.ok((await page.locator('#readings .best').count())>=5);
        const sums=await page.evaluate(()=>{
          let sums=[0,0,0,0], rows=JSON.parse(document.getElementById("data").textContent).checks;
          const num=s=>Number(s.replaceAll(',',''));
          for(let [k,row] of [...document.querySelectorAll("#usage tr")].entries()){
            const cells=[...row.cells].map(v=>v.innerText);
            if(num(cells[1])!==rows.at(-1).steps[k])throw Error('update totals disagree');
            for(let i=0;i<4;i++)sums[i]+=num(cells[[1,3,4,6][i]]);
          }
          for(let [i,check] of rows.entries()){
            let selector=document.getElementById("save");
            selector.value=String(i);
            selector.dispatchEvent(new Event("change"));
            for(let [k,row] of [...document.querySelectorAll("#readings tr")].slice(0,10).entries()){
              if(num(row.cells[1].innerText)!==check.steps[k])throw Error('checkpoint counts');
              if(row.cells[0].classList.contains('selected')!==check.active.includes(k))throw Error('checkpoint active');
              for(let j=0;j<5;j++)if(row.cells[3+j].innerText!==check.forced[k][j].toFixed(2)+'%')throw Error('checkpoint scores');
            }
          }
          return sums;
        });
        assert.deepEqual(sums,[1999938,124996,62498,62498]);
        if(width===1376){
          await page.evaluate(()=>{
            const d=JSON.parse(document.getElementById("data").textContent);
            const updates=Array.from({length:5},()=>Array(10).fill(0));
            const slots=updates.map(x=>x.slice()), trials=updates.map(x=>x.slice());
            const admits=updates.map(x=>x.slice()), wins=updates.map(x=>x.slice());
            const checks=new Map(d.checks.map(r=>[r.tick,r]));
            let j=0;
            for(let tick=32;tick<=1000000;tick++){
              const w=Math.floor((tick-1)/2000);
              const kind=w===Math.floor((tick-32)/2000)?w%3:3;
              const [a,b,c]=d.ids[j];
              updates[kind][a]++; updates[kind][b]++; updates[4][a]++; updates[4][b]++;
              if(checks.has(tick)){
                if(updates[4].some((n,k)=>n!==checks.get(tick).steps[k]))throw Error('unexpected model clocks at '+tick);
                if(d.after[j].join()!==checks.get(tick).active.join())throw Error('unexpected checkpoint active pair at '+tick);
              }
              if(tick<48||tick%16)continue;
              const [first,second]=d.after[j];
              for(const k of [kind,4]){
                slots[k][a]++; slots[k][b]++; trials[k][c]++; wins[k][first]++;
                if(c===first||c===second)admits[k][c]++;
              }
              j++;
            }
            for(let w=0;w<5;w++){
              const selector=document.getElementById('world');
              selector.value=String(w);selector.dispatchEvent(new Event("change"));
              for(const [k,r] of [...document.querySelectorAll("#usage tr")].entries()){
                const got=[1,3,4,5,6].map(idx=>Number(r.cells[idx].innerText.replaceAll(',','')));
                const expect=[updates,slots,trials,admits,wins].map(arr=>arr[w][k]);
                if(got.join()!==expect.join())throw Error('count mismatch for world '+w+' model '+k);
              }
            }
          });
        }
        assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width);
      }
      assert.deepEqual(errors,[]);
      console.log(width,'passed');
      await page.close();
    }
  }finally{await browser.close();}
})().catch(e=>{console.error(e); process.exitCode=1;});
