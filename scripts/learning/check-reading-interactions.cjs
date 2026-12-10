const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const base = process.env.SUANLAB_TEST_BASE || 'http://127.0.0.1:4175';
const book = base + '/book/online/physics-math-for-ai/';
const mail = 'conditional-probability-independence';
const spin = 'connected-generators-and-legendre-effective-actions';

async function checkPrediction(page, ko, id) {
  const activity = page.locator('#chapter-prediction');
  const input = activity.locator('input');
  const status = activity.locator('[aria-live]');
  for (const [guess, text] of [
    ['1/0', ko ? '분모가 0이 아닌' : 'nonzero denominator'],
    ['-19', ko ? '기록된 값' : 'recorded value'],
    [id === mail ? '2 / 6' : id === spin ? '0.00' : '17/8', ko ? '일치합니다' : 'matches'],
  ]) {
    await input.fill(guess);
    await input.press('Enter');
    await status.getByText(text, { exact: false }).waitFor();
  }
  const result = activity.locator('details').last();
  await result.locator('summary').click();
  const link = result.locator('a');
  const href = await link.getAttribute('href');
  await link.click();
  await page.waitForFunction(hash => location.hash === hash && Boolean(document.getElementById(decodeURIComponent(hash.slice(1)))), href);
  if (id === 'gradients') assert.equal(await page.locator(':target').evaluate(el => el.tagName), 'TR');
  await activity.locator('fieldset button').last().click();
  assert.equal(await input.inputValue(), '');
  assert.equal(await status.innerText(), '');
  assert.equal(await result.getAttribute('open'), null);
}

async function checkPilot(page, id) {
  const lab = page.locator('#lesson-opening .ai-investigation').first();
  await lab.locator('button').nth(1).click();
  if (id === mail) {
    assert.equal(await lab.locator('li[data-included=true]').count(), 3);
    await lab.locator('input').check();
    assert.equal(await lab.locator('li[data-included=true]').count(), 4);
    await lab.locator('button').nth(2).click();
    assert.equal(await lab.locator('li[data-included=true]').count(), 2);
  } else if (id === 'gradients') {
    await lab.locator('button').nth(3).click();
    assert((await lab.locator('annotation').textContent()).includes('=9'));
    assert.equal(await lab.locator('.ai-loss-point').evaluate(el => getComputedStyle(el).transitionDuration), '0s');
  } else {
    await lab.locator('input').fill('0.5');
    assert((await lab.locator('annotation').nth(1).textContent()).includes('0.549'));
    await lab.locator('summary').click();
  }
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.SUANLAB_BROWSER_PATH || '/usr/bin/google-chrome', args: ['--no-sandbox'] });
  try {
    for (const language of ['ko', 'en']) {
      const ko = language === 'ko';
      const page = await browser.newPage({ viewport: {width:ko ? 390 : 1440, height:900}, reducedMotion:'reduce' });
      await page.addInitScript(l => localStorage.setItem('suanlab-language', l), language);
      await page.route('**/*', route => new URL(route.request().url()).origin === new URL(base).origin ? route.continue() : route.abort());
      for (const id of [mail, 'gradients', spin]) {
        assert.equal((await page.goto(book + id + '/')).status(), 200);
        await page.waitForFunction(l => document.querySelector('.ai-book')?.lang === l && document.documentElement.dataset.siteMotion === 'paused', language);
        await checkPilot(page, id);
        await checkPrediction(page, ko, id);
        const solution = page.locator('.ai-reading-solution').filter({has:page.locator('.ai-table-figure')}).last();
        await solution.locator(':scope > summary').click();
        await solution.locator('.ai-table-figure > summary').click();
        assert(await solution.locator('.ai-chart-track').first().isVisible());
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), 0);
      }
      await page.close();
    }
    const staticPage = await browser.newPage({javaScriptEnabled:false});
    await staticPage.goto(book + 'gradients/');
    const details = staticPage.locator('#chapter-prediction details').last();
    await details.locator('summary').click();
    assert(await details.locator('a').isVisible());
    console.log('Six bilingual chapter sessions and one JavaScript-free solution passed.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
