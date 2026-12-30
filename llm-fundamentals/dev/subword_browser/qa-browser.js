// Offline Chromium QA. All screenshots stay in a local workspace.
const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const fs=require('node:fs');
(async()=>{
 const screenshots=process.env.SHOTS==='1';
 if(screenshots)fs.mkdirSync('.run',{recursive:true});
 const browser=await chromium.launch({headless:true,args:['--no-sandbox','--disable-gpu','--disable-background-networking','--disable-component-update']});
 try {
   for (const width of (process.env.WIDTHS||'320,375,430,650,768,940,1280,1440').split(',').map(Number)) {
     const page=await browser.newPage({viewport:{width,height:900},deviceScaleFactor:1});
     const errors=[];
     page.on('pageerror',e=>errors.push(e.message));
     page.on('request',r=>{if(!r.url().startsWith('file://'))errors.push(r.url())});
     await page.context().setOffline(true);
     await page.goto(pathToFileURL(process.argv[2]).href);
     page.setDefaultTimeout(2300);
     const check=async name=>{
       const result=await page.evaluate(()=>[document.documentElement.scrollWidth,window.innerWidth]);
       assert(result[0]-result[1]<=1,'Page overflow '+name+' '+result.join(' > '));
       assert.deepEqual(errors,[]);
     }
     const shot=async name=>{
       await check(name);
       if(!screenshots)return;
       if(name!=='start')await page.evaluate(id=>{
           const dom=document.getElementById(id);
           if(dom)dom.scrollIntoView({block:'start'});
       },name);
       await page.screenshot({path:'.run/'+name+'-'+width+'.png'});
     };
     const has=async id=>(await page.locator('#'+id).count())>0;
     const press=async (id,i)=>page.selectOption('#'+id,{index:i});
     const chapters=(await page.locator('.chapter').count())>0;
     const go=async id=>{
       if(!chapters)return;
       await page.locator('nav a[href="#'+id+'"]').click();
       await page.waitForSelector('#'+id,{state:'visible'});
       assert.equal(await page.locator('[aria-current="page"]').getAttribute('href'),'#'+id);
       await check('go to '+id);
     };
     const scrolls=new Set();
     const checkTables=async()=>{
       await page.evaluate(()=>document.querySelectorAll('details').forEach(d=>d.open=true));
       await check('all disclosures');
       const overflow=await page.evaluate(()=>[...document.querySelectorAll('.tablewrap')].filter(x=>x.clientWidth && x.scrollWidth>x.clientWidth+1).map(x=>x.getAttribute('aria-label')));
       overflow.forEach(w=>scrolls.add(w));
     };
     const verifyControls=async id=>{
       const n=await page.locator('#'+id+' option').count();
       if(n)for(let i=0;i<n;i++) {
         await press(id,i);
         await check(id+' option '+i);
       }
     };
     await shot('start');
     if(await has('row')) {
       await shot('read');
       await press('display',1);
       await press('condition',2);
       await shot('story');
       await verifyControls('filter');
       await verifyControls('heat-model');
       if(await page.locator('#heat-model option').count()>1)await press('heat-model',1);
       await shot('slots');
       await shot('sizes');
     }
     await checkTables();
     if(chapters) {
       await go('transfer');
       await shot('transfer');
       if(await has('transfer-set')){
         await shot('transfer-example');
         await verifyControls('transfer-row');
         await verifyControls('transfer-set');
         assert.deepEqual(await page.locator('.retrieval h4').count(),3);
         assert.equal(await page.locator('.retrieval .phrase').count(),6);
       }
       await checkTables();
     }
     if(await has('role-model')){
       await shot('roles');
       await verifyControls('role-model');
       await verifyControls('role-row');
     }
     if(chapters) {
       await go('animals');
       await shot('animals');
       if(await has('gallery-set')){
         await shot('gallery-example');
         await verifyControls('gallery-model');
         if (await page.locator('#gallery-target').isVisible()) {
           await verifyControls('gallery-target');
           const n=await page.locator('#gallery-row option').count();
           assert.equal(n,64);
           await press('gallery-row',n-1);
           await page.locator('[data-for="gallery-row"][data-step="1"]').click();
           assert.equal(await page.locator('#gallery-row').inputValue(),'0');
           await shot('gallery-example');
         }
         await verifyControls('gallery-set');
         assert.equal(await page.locator('#gallery-example .answer').count(),4);
         assert.equal(await page.locator('#gallery-example .truth').count(),1);
         assert.ok(await page.locator('#gallery-example .hit, #gallery-example .miss').count()>=1);
         await press('gallery-row',3);
         await check('last fixed gallery example');
         const selection=await page.locator('#animals .bookmark').getAttribute('href');
         const contents=await page.locator('#gallery-example').textContent();
         await press('gallery-set',0);
         await page.evaluate(hash=>{location.hash=hash},selection);
         await page.waitForFunction(text=>document.querySelector('#gallery-example').textContent===text,contents);
         await check('restored gallery bookmark');
       }
       await checkTables();
       await go('tree');
     }
     if(await has('block-depth')){
       await shot('tree');
       await shot('block');
       await verifyControls('block-model');
       await verifyControls('block-depth');
     }
     await checkTables();
     if(chapters) {
       await go('compact');
       await shot('compact');
       if(await has('compact-method')){
         await shot('compact-example');
         if (await page.locator('#compact-policy').isVisible()) {
           await verifyControls('compact-policy');
           await verifyControls('compact-bits');
         }
         await verifyControls('compact-row');
         await verifyControls('compact-method');
         if(await page.locator('#compact-level').isVisible()) {
           await verifyControls('compact-level');
           await press('compact-level',0);
           await page.locator('.symbol-panel').evaluate(box=>{
             box.open=true;
             box.querySelectorAll('details').forEach(d=>d.open=true);
             box.id='packets-inspector';
           });
           await shot('packets-inspector');
           assert.equal(await page.locator('.packets-row').count(),29);
         }
         assert.equal(await page.locator('.comparison .ticks i').count(),128);
         const selection=await page.locator('#compact .bookmark').getAttribute('href');
         const contents=await page.locator('#compact-example').textContent();
         await press('compact-row',0);
         await page.evaluate(hash=>{location.hash=hash},selection);
         await page.waitForFunction(text=>document.querySelector('#compact-example').textContent===text,contents);
         await page.locator('#compact-example details').first().evaluate(d=>d.open=true);
         await check('token-by-token errors');
       }
       await checkTables();
       await go('evidence');
       await shot('evidence');
       await checkTables();
       await go('transfer');
       await page.evaluate(()=>{location.hash='f267'});
       await page.waitForSelector('#f267',{state:'visible'});
       await page.waitForSelector('nav a[aria-current][href="#evidence"]');
       const [rowY,navBottom]=await page.locator('#f267').evaluate(node=>[
         node.getBoundingClientRect().top,document.querySelector('nav').getBoundingClientRect().bottom]);
       assert.ok(rowY>=navBottom-1,'#f267 hidden at '+width+'px, y='+rowY+', nav ends '+navBottom);
       await page.goBack();
       await page.waitForSelector('#transfer',{state:'visible'});
       const fallback=await browser.newPage({viewport:{width,height:900},javaScriptEnabled:false});
       await fallback.context().setOffline(true);
       await fallback.goto(pathToFileURL(process.argv[2]).href);
       assert.equal(await fallback.locator('.chapter:visible').count(),6);
       assert.equal(await fallback.locator('.live:visible').count(),0);
       assert.equal(await fallback.locator('#f267:visible').count(),1);
       await fallback.close();
     }
     console.log(width,'ok, scrollable tables',Array.from(scrolls),'errors',errors.length);
     await page.close();
   }
 } finally { await browser.close() }
})().catch(e=>{console.error(e);process.exitCode=1});
