// Run against the built offline directory. No links should require a web server.
const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {pathToFileURL} = require('node:url');
(async () => {
    const root = path.resolve(process.argv[2]);
    const browser = await chromium.launch({headless:true,args:['--disable-gpu','--disable-background-networking']});
    try {
        for (const width of (process.env.WIDTHS||'320,375,768,1280').split(',').map(Number)) {
            const page = await browser.newPage({viewport:{width,height:900}});
            const errors=[];
            page.on('pageerror',x=>errors.push(x.message));
            page.on('request',r=>{if (!r.url().startsWith('file:')) errors.push(r.url())});
            await page.context().setOffline(true);
            page.setDefaultTimeout(3500);
            const go = file=>page.goto(pathToFileURL(path.join(root,file)).href);
            const size = async ()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
            await go('index.html');
            await size();
            if(process.env.SHOTS) {
                fs.mkdirSync('.run',{recursive:true});
                await page.screenshot({path:'.run/index-'+width+'.png'});
            }
            await page.getByRole('button',{name:'1',exact:true}).click();
            assert.equal(await page.locator('#direct').textContent(),'87.34%');
            await page.getByRole('button',{name:'4',exact:true}).click();
            assert.equal(await page.locator('#expanded').textContent(),'68.62%');
            if (await page.locator('#split').count()) {
                const row=page.locator('#phrasebars > div').nth(2);
                assert.match(await row.textContent(),/51.26%/);
                await page.locator('#split').selectOption('total');
                assert.match(await row.textContent(),/67.59%/);
                await page.locator('#split').selectOption('sampled');
                assert.match(await row.textContent(),/94.35%/);
                await page.locator('#split').selectOption('present_only');
                assert.match(await row.textContent(),/78.52%/);
                await size();
            }
            if (await page.locator('#span-size').count()) {
                const row=page.locator('#best .readrow strong').nth(3);
                assert.equal(await row.textContent(),'89.99%');
                await page.locator('#span-size').selectOption('1');
                assert.equal(await row.textContent(),'100.00%');
                await page.locator('#span-size').selectOption('2');
                assert.equal(await row.textContent(),'99.90%');
                await size();
            }
            if (await page.locator('a[href="findings.html"]').count()) {
                await page.locator('a[href="findings.html"]').click();
                await page.locator('article h1').waitFor();
                assert.equal(await page.locator('article h2').count(),7);
                assert.equal(await page.locator('article table').count(),5);
                await size();
                await page.locator('summary').click();
                await page.locator('details a[href="#part4"]').click();
                await size();
                assert.equal(await page.locator('#part4').textContent(),'Do near messages have related meanings?');
                await page.locator('a[href="reports.html#f323"]').first().click();
                await page.locator('#f323 h1').waitFor();
                await size();
                await go('index.html');
            }
            const all=await page.locator('.list li').count();
            await page.locator('#query').fill('F300');
            assert.equal(await page.locator('.list li:visible').count(),1);
            await page.locator('.list li:visible a').click();
            await page.locator('#f300 h1').waitFor();
            assert.equal(await page.locator('article').count(),all);
            assert.equal(await page.locator('article:visible').count(),1);
            await size();
            const errorsInArticles=await page.evaluate(()=>{
                const issues=[];
                for(const item of document.querySelectorAll('article')){
                    item.hidden=false;
                    if(item.querySelectorAll('h1').length!==1) issues.push(item.id);
                    if(document.documentElement.scrollWidth>innerWidth) issues.push(item.id+' overflows');
                    for(const link of item.querySelectorAll('a[href^="#"]')){
                        if(!document.querySelector(link.hash)) issues.push(item.id+' missing '+link.hash);
                    }
                    item.hidden=true;
                }
                return issues;
            });
            assert.deepEqual(errorsInArticles,[]);
            await page.evaluate(()=>{location.hash='f263'});
            await page.locator('#f263 h1').waitFor();
            assert.deepEqual(errors,[]);
            await page.close();
            console.log(width,all,'reports passed');
        }
    } finally {await browser.close()}
})().catch(error=>{console.error(error);process.exitCode=1});
