/* Local file only. Usage: node page_test.cjs path/to/index.html */
const {chromium} = require("playwright")
const {pathToFileURL} = require("node:url")
const assert = require("node:assert/strict")

async function test(browser) {
  const page = await browser.newPage({offline: true})
  const errors = []
  page.on("request", r => { if (!r.url().startsWith("file:")) errors.push(r.url()) })
  page.on("pageerror", e => errors.push(e.message))
  await page.goto(pathToFileURL(process.argv[2]).href)
  for (const width of [390, 1180]) {
    await page.setViewportSize({width, height: 840})
    for (const i of [0,1]) {
      await page.locator('#cue button').nth(i).click()
      for (const j of [0,1,2]) {
        await page.locator('#method button').nth(j).click()
        const actual = await page.locator('#answer').textContent()
        const source = j===2 ? 'No record' : (i===0 && j===0 ? 'Record #12' : 'Record #1')
        assert.equal(actual, source + ' → ' + (source==='Record #1' ? 'Joana' : 'reader abstained'))
        assert.equal(await page.locator('.selected').count(), Number(j!==2))
      }
    }
    for (const i of [0,1,2]) {
      await page.locator('#search button').nth(i).click()
      const counts = await page.locator('.count').allTextContents()
      assert.equal(counts.length,5)
      assert.equal(counts[3], ['All 307/2417  ·  Any 2028/2417','All 47/2417  ·  Any 1125/2417',
                               'All 46/2417  ·  Any 1081/2417'][i])
      assert(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth))
    }
  }
  assert.deepEqual(errors, [])
  console.log('Offline controls, scores and both viewport widths passed.')
}

;(async () => {
  const browser = await chromium.launch({headless: true})
  try { await test(browser) } finally { await browser.close() }
})().catch(e=>{console.error(e);process.exitCode=1})
