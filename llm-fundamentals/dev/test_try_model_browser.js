/* Browser QA for the trusted local export. Optional dependency: Playwright with Chromium. */
"use strict";
const {chromium} = require("playwright");
const fs = require("node:fs");
const assert = require("node:assert/strict");
const {pathToFileURL} = require("node:url");
const {resolve} = require("node:path");
const tm = require("./try_model.js");

const widthCases = [1240, 880, 760, 390, 320];
const file = resolve(process.argv[2]);
const pageSource = fs.readFileSync(file, "utf8");
const weights = JSON.parse(pageSource.split('id="weights">')[1].split("</script>")[0]);
const model = tm.open(weights);
const probs = x => x > 0 && x < .0001 ? (x * 100).toExponential(1)+"%" : (x * 100).toFixed(2)+"%";
const labels = i => i ? tm.alphabet[i] : "space";
let displayed = 0, rows = 0, timelines = 0;

async function noOverflow(page, label) {
  const issues = await page.evaluate(() => {
    const nodes = document.querySelectorAll("section,button,.box,table,.card,aside,div:not(.scroll)");
    const bad = [...nodes].filter(e=>e.clientWidth>0 && e.scrollWidth>e.clientWidth+2)
      .map(e=>[e.tagName,e.id,e.className,e.clientWidth,e.scrollWidth]);
    if (document.documentElement.scrollWidth > innerWidth+1) bad.push("viewport");
    return bad;
  });
  assert.deepEqual(issues, [], label+" overflow " + JSON.stringify(issues));
}

async function ready(page) {
  await page.waitForFunction(() => {
    const $ = id=>document.getElementById(id);
    return !$("answer").hidden && $("scrub").max === String($("prompt").value.length)
      && $("cut").hidden && $("more").textContent !== "Stop";
  });
}

async function checkAll(page, reference) {
  const visible = await page.evaluate(() => ({
    rows:[...document.querySelectorAll("#allRows tr")].map(tr=>[...tr.cells].map(td=>td.textContent)),
    chances:[...document.querySelectorAll("#votes tr")].map(tr=>[...tr.cells].slice(1).map(td=>td.textContent)),
    top:[...document.querySelectorAll("#ranking .char")].map(e=>e.textContent),
    suffixes:[...document.querySelectorAll("#paths tr")].map(tr=>[...tr.cells].map(td=>td.textContent)),
    chosen:+document.getElementById("choice").value
  }));
  const rank=Array.from(reference.mix.keys()).sort((a,b)=>reference.mix[b]-reference.mix[a] || a-b);
  assert.deepEqual(visible.top, rank.slice(0,5).map(labels));
  const columns = ["tree","live","saved","pair","mix"];
  assert.deepEqual(visible.rows,rank.map(i=>[labels(i),...columns.map(k=>probs(reference[k][i]))]));
  const w=[.75,.25*(1-reference.prior),.25*reference.prior], c=visible.chosen;
  assert.deepEqual(visible.chances,columns.slice(0,3).map((k,i)=>[probs(w[i]),probs(reference[k][c]),probs(w[i]*reference[k][c])]));
  assert.deepEqual(visible.suffixes, reference.steps.map(s=>[
    s.suffix.replaceAll(" ","·") || "root",
    s.hit?s.hit.total.toLocaleString("en-US"):"missing",
    s.hit?String(s.hit.distinct):"—",probs(s.p[c])]));
  displayed += 27*5;
  rows += reference.steps.length;
}

async function run(page, width) {
  await page.setViewportSize({width,height:950});
  const prompt=page.locator("#prompt");
  const select = async key => {
    await page.click('[data-example="'+key+'"]');
    await ready(page);
    const value=await prompt.inputValue();
    const ref=model.set(value);
    await checkAll(page,ref);
    return value;
  };
  const mixed=await select("mixed");
  assert.equal(await page.textContent("#leadCount"),"3 changes");
  await noOverflow(page,"mixed "+width);
  const switches = model.frames.map((f,i,a)=>i && (f.prior-.5)*(a[i-1].prior-.5)<0 ? i+1 : 0).filter(Boolean);
  for(const n of switches) {
    await page.click("#switch");
    assert.equal(await page.inputValue("#scrub"),String(n));
    assert.ok(await page.isDisabled("#greedy"));
    await checkAll(page, model.frames[n-1]);
    timelines++;
  }
  await page.click("#strongest");
  const changes = model.frames.map((f,i,a)=>i?Math.abs(f.prior-a[i-1].prior):0);
  assert.equal(+await page.inputValue("#scrub"), 1+changes.indexOf(Math.max(...changes)));
  await page.click("#latest");
  await page.click("#allLink");
  assert.ok(await page.locator("#alphabet").evaluate(node=>node.open));
  await page.locator("#allRows button").last().click();
  await checkAll(page,model.frames.at(-1));
  await page.locator("#choice").selectOption("0");
  await checkAll(page,model.frames.at(-1));
  await page.click("#append");
  await ready(page);
  assert.equal(await prompt.inputValue(),mixed+" ");
  await page.click("#undo");await ready(page);
  assert.equal(await prompt.inputValue(),mixed);
  await page.locator("#paths button").first().click();
  assert.equal(await page.locator("#counts button").count(),27);
  await page.locator("#counts button").last().click();
  await checkAll(page,model.frames.at(-1));
  await page.evaluate(()=>document.querySelectorAll("details").forEach(d=>d.open=true));
  await noOverflow(page,"all sections "+width);
  await page.evaluate(()=>document.querySelectorAll("details").forEach(d=>d.open=false));
  await page.locator("#timeline").click({position:{x:1,y:14}});
  assert.equal(+await page.inputValue("#scrub"),1);
  await checkAll(page, model.frames[0]);
  await page.click("#forward");await page.click("#back");
  await page.click("#usePrefix");
  await ready(page);
  assert.equal(await prompt.inputValue(),mixed[0]);
  await page.click("#undo");await ready(page);
  await page.click("#greedy");await ready(page);
  const ref=model.frames.at(-1).mix;
  assert.equal(await prompt.inputValue(),mixed+tm.alphabet[ref.indexOf(Math.max(...ref))]);
  const play=await select("play");
  await page.click("#sample");await ready(page);
  assert.equal(await prompt.inputValue(),play+tm.alphabet[tm.sample(model.frames.at(-1).mix,.37821)]);
  const story=await select("story");
  await page.click("#more");await ready(page);
  for(let j=0;j<12;j++)model.push(tm.alphabet[tm.sample(model.frames.at(-1).mix,.37821)]);
  assert.equal(await prompt.inputValue(),model.text);
  await checkAll(page,model.frames.at(-1));
  await page.click("#undo");await ready(page);
  assert.equal(await prompt.inputValue(),story);
  await page.click("#clear");
  assert.ok(await page.isDisabled("#sample"));
  await prompt.fill("once upon a ");await ready(page);
  await checkAll(page,model.set("once upon a "));
  await page.click("#copy");
  await page.waitForFunction(()=>document.getElementById("note").textContent.startsWith("Copied"));
  assert.equal(await page.evaluate(()=>navigator.clipboard.readText()),"once upon a ");
  await page.evaluate(()=>Object.defineProperty(navigator, "clipboard", {value:undefined,configurable:true}));
  await page.click("#copy");
  assert.match(await page.textContent("#note"),/^(Copied|Prompt selected)/);
  await page.evaluate(()=>delete navigator.clipboard);
  await prompt.fill("once a ");await ready(page);
  await checkAll(page,model.set("once a "));
  await prompt.fill("z".repeat(127));await ready(page);
  await page.click("#more");await ready(page);
  assert.equal((await prompt.inputValue()).length,128);
  for(const id of ["append","greedy","sample","more"]) assert.ok(await page.isDisabled("#"+id));
  await checkAll(page,model.set(await prompt.inputValue()));
  await noOverflow(page,"length limit "+width);
  for (const invalid of ["A","a\nb","café","z".repeat(129)]) {
    await prompt.fill(invalid);
    assert.ok(await page.locator("#answer").isHidden());
    assert.ok(await page.isDisabled("#greedy"));
    assert.ok(await page.locator("#note").evaluate(e=>e.classList.contains("warning")));
  }
  await prompt.fill("example ");await ready(page);
  await page.click("#more");
  await page.click("#more");
  const stopped=await prompt.inputValue();
  await page.waitForTimeout(130);
  assert.equal(await prompt.inputValue(),stopped);
  assert.match(await page.textContent("#note"),/^Sampling stopped/);
  await page.click("#undo");await ready(page);
  assert.equal(await prompt.inputValue(),"example ");
  await prompt.fill("x".repeat(128));
  await prompt.fill(" ");
  await ready(page);await checkAll(page,model.set(" "));
  console.log(width+"px passed");
}

async function main(){
  const browser=await chromium.launch({args:["--disable-gpu","--no-sandbox","--renderer-process-limit=1"]});
  try {
    const context=await browser.newContext({offline:true,permissions:["clipboard-read","clipboard-write"]});
    const page=await context.newPage(), errors=[];
    page.setDefaultTimeout(6000);
    page.on("pageerror", err=>errors.push(err.message));
    page.on("request", r=>{if(r.url()!==pathToFileURL(file).href)errors.push(r.url());});
    // Reproducible draws in this isolated check only. The page uses Math.random.
    await page.addInitScript(()=>{Math.random=()=>.37821;});
    await page.goto(pathToFileURL(file).href);
    await ready(page);
    for(const width of widthCases) await run(page,width);
    assert.deepEqual(errors,[]);
    console.log("Offline Chromium",browser.version(),"checked",displayed,"displayed probabilities,",
                rows,"ending rows and",timelines,"lead changes");
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
