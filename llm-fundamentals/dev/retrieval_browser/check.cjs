const {chromium}=require('playwright');
const path=require('node:path');
const {pathToFileURL}=require('node:url');
const assert=require('node:assert/strict');
const root=process.argv[2]||path.join(require('node:os').homedir(),'data','research','2026-12-31-retrieval');
const shots=process.argv[3];
(async()=>{
const browser=await chromium.launch({args:['--no-sandbox']});
try{
for(const width of [1360,390]){
  const page=await browser.newPage({viewport:{width,height:975},offline:true});
  const errors=[];
  page.setDefaultTimeout(3500);
  page.on('pageerror',e=>{errors.push(String(e)); console.error(e.message);});
  page.on('request',r=>{if (!r.url().startsWith('file:')) errors.push(r.url());});
  const shot=async label=>{
    assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth),width,label);
    if(shots) await page.screenshot({path:path.join(shots,label+width+'.png')});
  };
  const at=async id=>page.locator(id).evaluate(e=>e.scrollIntoView());
  const check=async (id,re)=>assert.match(await page.innerText(id),re);
  const choose=async (id,index)=>page.locator(id+' button').nth(index).click();
  await page.goto(pathToFileURL(path.join(root,'index.html')).href);
  assert.deepEqual(errors,[]);
  const size=Number(await page.innerText('#count'));
  assert(size>=60);
  assert.equal(await page.locator('.entry').count(),size);
  await check('#measures',/99.2%/);
  await check('#measures',/43.6%/);
  await shot('top');
  await choose('#policy',0);
  await check('#measures',/100.0%/);
  await choose('#policy',3);
  await page.click('#alarms summary');
  await check('#alarmTable',/5,940/);
  await choose('#trial',0);
  await check('#gates',/2,339/);
  await choose('#trial',1);
  await check('#gates',/3,450/);
  await choose('#trial',2);
  await check('#gates',/1,159/);
  if(size>=70){
    await choose('#trial',3);
    await check('#gates',/2,148/);
  }
  if(size===71){
    await choose('#trial',4);
    await check('#gates',/F589/);
    await check("#paired",/0.043154/);
    await check("#paired",/2.83735/);
    await page.click("#paired summary");
    await check("#paired",/Mia and Leo/);
    await at("#paired");
    await shot("paired");
  }
  await at('#triggers');
  await shot('gate');
  await check('#budgets',/86.1%/);
  await choose('#rate',1);
  await check('#budgets',/70.6%/);
  await choose('#rate',2);
  await check('#budgets',/54.4%/);
  await choose('#rate',0);
  await check('#times',/10.0%/);
  await choose('#kind',1);
  await check('#times',/4.4%/);
  await at('#spending');
  await shot('budget');
  await at('#trace');
  await shot('trace');
  assert.equal(await page.locator('#example option').count(),6);
  for(let i=0;i<6;i++){
    await page.selectOption('#example',String(i));
    for(const view of [0,1]){
      await choose('#mode',view);
      const count=await page.locator('#steps button').count();
      assert(count>=5 && count<=8);
      await choose('#steps',0);
      await page.click('#next');
      await check('#position',/Step 2/);
      await page.click('#prev');
      await check('#position',/Step 1/);
      assert.equal(await page.locator('#window mark').count(),0);
      await choose('#steps',count-1);
      assert(await page.isDisabled('#next'));
    }
  }
  await page.selectOption('#example','0');
  assert.equal(await page.locator('#window mark').count(),1);
  await at('#steps');
  await shot('passage');
  await check('#bank',/2,260/);
  await check('#bank',/131.6/);
  await choose('#bankMode',0);
  await check('#bank',/115.8/);
  await check('#words',/83.6%/);
  await choose('#corpus',0);
  await check('#words',/709,134/);
  await at('#scale');
  await shot('search');
  await page.selectOption('#area','Timing');
  await page.fill('#search','F575');
  assert.equal(await page.locator('.entry').count(),1);
  await page.click('.entry');
  await page.waitForSelector('#report[open]');
  await check('#paper',/15,525/);
  await shot('report');
  await choose('#paperMode',1);
  await check('#paper',/Release rules/);
  await page.keyboard.press('Escape');
  await page.waitForSelector('#report',{state:'hidden'});
  await page.click('a[href="#F571"]');
  await page.waitForSelector('#report[open]');
  await check('#paper',/unordered/i);
  await page.click('#close');
  assert.deepEqual(errors,[]);
  console.log(width,'offline OK',size,'reports');
  await page.close();
}
}finally{await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
