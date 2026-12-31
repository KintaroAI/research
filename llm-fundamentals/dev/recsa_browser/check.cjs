const {chromium}=require('playwright'),assert=require('node:assert/strict');
const path=require('node:path'), {pathToFileURL}=require('node:url');
const root=process.argv[2]||path.join(require('node:os').homedir(),'data','research','2026-12-30-recsa');
const images = process.argv[3];
(async()=>{
const browser=await chromium.launch({args:['--no-sandbox']});
try{
for (const width of [1340,390]) {
const p=await browser.newPage({viewport:{width,height:936},offline:true});
let errors=[];
p.on('pageerror',e=>errors.push(e.message)).on('request',r=>{if (!r.url().startsWith('file:')) errors.push(r.url())});
await p.goto(pathToFileURL(path.join(root,'index.html')).href);
assert.deepEqual(errors,[]);
const check=async()=>assert.equal(await p.evaluate(()=>document.documentElement.scrollWidth),width);
await check();
if(images) await p.screenshot({path:path.join(images,'top'+width+'.png')});
if(await p.locator('#overview').count()){
 await p.click('#overview summary');
 assert.match(await p.textContent('#overview'),/274 of 295/);
 assert(await p.locator('#overview a[href="#F516"]').count());
 await check();
 await p.click('#overview summary');
}
await p.locator('#recall').evaluate(e=>e.scrollIntoView());
if(images) await p.screenshot({path:path.join(images,'sample'+width+'.png')});
assert.equal(await p.locator('#story option').count(),128);
await p.selectOption('#name','1');
assert.equal(await p.textContent('#words mark'),'Lucy');
await p.click('#prev');assert.equal(await p.inputValue('#story'),'127');
await p.click('#next');await p.click('#Lead');assert.equal(await p.getAttribute('#Lead','aria-pressed'),'true');
await p.selectOption('#size','65536');assert.equal(await p.locator('#methods button').count(),2);
await p.selectOption('#size','1024');assert(await p.locator('#Lead').isDisabled());
await p.selectOption('#size','4096');await p.click('#Gap');
await p.getByRole('button',{name:/Locator/}).click();assert.equal(await p.textContent('#origin'),'F441');
await p.click('#origin');await p.waitForFunction(()=>document.querySelector('#detail h1').textContent.includes('F441'));
await p.click('#plan');assert.equal(await p.getAttribute('#plan','aria-pressed'),'true');
await p.click('#report');
if(await p.getByRole('button',{name:/Send address/}).count()){
 await p.getByRole('button',{name:/Send address/}).click();
 assert.equal(await p.textContent('#origin'),'F489');
 assert(!(await p.textContent('#probe')).includes('NaN'));
 await p.selectOption('#name','0');
 assert(!(await p.textContent('#probe')).includes('NaN'));
}
await p.selectOption('#length','262144');assert.match(await p.textContent('#speed'),/4.48/);
await p.locator('#timing').evaluate(e=>e.scrollIntoView());
if(images) await p.screenshot({path:path.join(images,'time'+width+'.png')});
if(await p.locator('#scope option').count()>=3){
 for(const scope of ['Graph','Eager']){
  await p.selectOption('#scope',scope);
  assert.equal(await p.locator('#length option').count(),6);
  await p.selectOption('#length','131072');
  assert.match(await p.textContent('#measure'),/KV cache/);
  assert.match(await p.textContent('#bench'),/F458/);
  await check();
  if(images) await p.screenshot({path:path.join(images,scope+width+'.png')});
 }
 if(await p.locator('#scope option[value=Sample]').count()){
  await p.selectOption('#scope','Sample');
  await p.selectOption('#length','262144');
  assert.match(await p.textContent('#speed'),/4.68/);
  assert.match(await p.textContent('#measure'),/27.57 s/);
  assert.match(await p.textContent('#bench'),/F473/);
  await check();
 }
 await p.selectOption('#scope','Prompt');
}
if(await p.locator('#continuations').isVisible()) {
 await p.selectOption('#capacity','16384');
 await p.selectOption('#trajectory','2');
 assert.equal(await p.textContent('#firstchange'),'All 256 IDs agreed');
 assert(await p.locator('#outputs').isHidden());
 await p.selectOption('#capacity','65536');
 assert.match(await p.textContent('#firstchange'),/subword 6 of 256/);
 await p.locator('#continuations').evaluate(e=>e.scrollIntoView());
 if(images) await p.screenshot({path:path.join(images,'story'+width+'.png')});
 await p.selectOption('#capacity','262144');
 assert.equal(await p.locator('#trajectory option').count(),1);
 assert.match(await p.textContent('#firstchange'),/subword 24 of 2,048/);
 await check();
}
if(await p.locator('#history').isVisible()){
 assert.match(await p.textContent('#historyscore'),/2\.11288/);
 await p.selectOption('#historylength','262144');
 assert.match(await p.textContent('#historysample'),/3,584 targets/);
 await p.locator('#histories button').first().click();
 assert.match(await p.textContent('#historyscore'),/7\.26292/);
 await check();
}
if(await p.locator('#imitation').isVisible()){
 assert.match(await p.textContent('#pairs'),/7 of 10/);
 await p.selectOption('#part','tail');
 assert.match(await p.textContent('#pairs'),/3 of 10/);
 assert.match(await p.textContent('#howclose'),/5 of 5 for prediction/);
 await p.locator('#byloss button').first().click();
 assert.match(await p.textContent('#howclose'),/Mean ranked/);
 await p.locator('#imitation').evaluate(e=>e.scrollIntoView());
 if(images) await p.screenshot({path:path.join(images,'fidelity'+width+'.png')});
 await check();
}
if(await p.locator('#width').isVisible()){
 assert.match(await p.textContent('#widthdata'),/256 \/ 275/);
 await p.selectOption('#distance','long');
 assert.match(await p.textContent('#widthdata'),/169 \/ 188/);
 await p.locator('#widthbars button').nth(3).click();
 assert.match(await p.textContent('#widthdata'),/3 \/ 188/);
 await p.selectOption('#distance','short');
 assert.match(await p.textContent('#widthdata'),/87 \/ 87/);
 await check();
}
if(await p.locator('#position').isVisible()){
 assert.match(await p.textContent('#posdata'),/79 \/ 256/);
 await p.locator('#position').evaluate(e=>e.scrollIntoView());
 if(images) await p.screenshot({path:path.join(images,'position'+width+'.png')});
 await p.click('#seePos');
 assert.equal(await p.textContent('#origin'),'F510');
 assert.match(await p.textContent('#probe'),/15,360/);
 await check();
}
if(await p.locator('#donor').isVisible()){
 assert.match(await p.textContent('#othergain'),/-0\.000249/);
 await p.selectOption('#band','1');
 assert.match(await p.textContent('#othergain'),/0\.001692/);
 await p.selectOption('#donorpanel','Old');
 assert.match(await p.textContent('#localgain'),/0\.015541/);
 await check();
}
if(await p.locator('#locate').isVisible()){
 if(await p.locator('#whichpanel option[value="384"]').count()){
  assert.match(await p.textContent('#locdetail'),/112 \/ 384/);
  assert.match(await p.textContent('#locdetail'),/88 \/ 112/);
  await p.locator('#locate').evaluate(e=>e.scrollIntoView());
  if(images) await p.screenshot({path:path.join(images,'lookup'+width+'.png')});
  await p.selectOption('#locmethod','Scan');
  assert.match(await p.textContent('#locdetail'),/103 \/ 132/);
 }
 await p.selectOption('#whichpanel','128');
 await p.selectOption('#locmethod','Group');
 assert.match(await p.textContent('#locdetail'),/19 \/ 32/);
 await p.locator('#located button').last().click();
 assert.match(await p.textContent('#selectnote'),/entire vocabulary/);
 for (const kind of ['used','unused','miss']){
  await p.selectOption('#examplekind',kind);
  await p.click('#showexample');
  assert.equal(await p.textContent('#origin'),'F515');
  assert.equal((await p.textContent('#verdict'))==='Both edits correct',kind==='used');
  assert(!(await p.textContent('#probe')).includes('NaN'));
 }
 await check();
}
if(await p.locator('#trace').isVisible()){
 assert.equal(await p.locator('#pickstory option').count(),31);
 assert.equal(await p.textContent('#nameA'),'Tom');
 assert.match(await p.textContent('#snippet'),/Tom/);
 assert.equal(await p.locator('#firstword strong').nth(1).textContent(),'Ben');
 assert.equal(await p.locator('#firstword strong').nth(2).textContent(),'Tom');
 await p.click('#nameB');
 assert.equal(await p.locator('#firstword strong').nth(2).textContent(),'Sam');
 assert.match(await p.textContent('#snippet'),/Sam/);
 await p.locator('#trace').evaluate(e=>e.scrollIntoView());
 if(images) await p.screenshot({path:path.join(images,'example'+width+'.png')});
 for(const [kind,total] of [['pair',57],['unused',24],['miss',272]]){
  await p.selectOption('#pickkind',kind);
  assert.equal(await p.locator('#pickstory option').count(),total);
  await check();
 }
}
if(await p.locator('#lookup').isVisible()){
 assert.equal(await p.locator('#ranks button').count(),5);
 assert((await p.textContent('#indexscore')).includes('221 / 221'));
 await p.locator('#lookup').evaluate(e=>e.scrollIntoView());
 if(images) await p.screenshot({path:path.join(images,'index'+width+'.png')});
 await p.selectOption('#volume','1024');
 assert((await p.textContent('#indexscore')).includes('417 / 1'));
 for(const k of [0,1,2,3,4]){
  await p.locator('#ranks button').nth(k).click();
  await check();
 }
}
if(await p.locator('#trust').isVisible()){
 assert.equal(await p.textContent('#losses'),'25 harmed');
 assert.equal(await p.textContent('#gains'),'89.39% kept');
 await p.selectOption('#permission','Soft');
 assert.equal(await p.textContent('#losses'),'2,654 harmed');
 await check();
}
await p.fill('#keyword','zzzzzz');assert(await p.locator('#paper').isHidden());
await p.fill('#keyword','F417');assert(await p.locator('#paper').isVisible());
await p.fill('#keyword','');
let reports=await p.locator('.entry').count();
let bad=await p.evaluate(()=>{
 const wrong=[];
 for(const link of document.querySelectorAll('.entry')){
  history.replaceState(null,'',link.hash);route();
  if(document.documentElement.scrollWidth>innerWidth || !el('detail').querySelector('h1'))wrong.push(link.hash);
 }
 return wrong;
});
assert.deepEqual(bad,[]);
await check();
assert.deepEqual(errors,[]);
console.log(width,reports,'reports checked');
await p.close();
}
}finally{await browser.close()}
})().catch(e=>{console.error(e);process.exit(1)});
