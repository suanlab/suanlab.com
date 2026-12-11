const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const AxeBuilder = require('@axe-core/playwright').default;

const base = process.env.SUANLAB_TEST_BASE || 'http://127.0.0.1:4175';
const book = base + '/book/online/physics-math-for-ai/';
const mail = 'conditional-probability-independence';
const vector = 'vectors-and-forces';
const spin = 'connected-generators-and-legendre-effective-actions';

async function checkPrediction(page, ko, id) {
  const activity = page.locator('#chapter-prediction');
  const input = activity.locator('input');
  const status = activity.locator('[aria-live]');
  for (const [guess, text] of [
    ['1/0', ko ? '분모가 0이 아닌' : 'nonzero denominator'],
    ['-19', ko ? '기록된 값' : 'recorded value'],
    [id === mail ? '2 / 6' : id === spin ? '0.00' : id === vector ? '6/2' : '17/8', ko ? '일치합니다' : 'matches'],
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

async function checkPilot(page, id, ko) {
  const opening = page.locator('#lesson-opening');
  const links = page.locator('.ai-chapter-links a');
  assert.equal(await links.count(), 3);
  for (const link of await links.all()) {
    const hash = await link.getAttribute('href');
    await link.click();
    await page.waitForFunction(hash => location.hash === hash && !!document.getElementById(decodeURIComponent(hash.slice(1))), hash);
  }
  // A reader can change languages while staying in the chosen research section.
  for (const language of [ko ? 'en' : 'ko', ko ? 'ko' : 'en']) {
    const toggle = page.getByRole('button', { name:language.toUpperCase(), exact:true }).first();
    await toggle.click();
    await page.waitForFunction(l => {
      const research = document.querySelector('.ai-chapter-links a:last-child');
      return document.querySelector('.ai-book')?.lang === l && research?.hash === location.hash;
    }, language);
  }
  await links.first().click();
  const lab = opening.locator('.ai-investigation').first();
  const buttons = lab.locator('button');
  const status = lab.locator('[aria-live]');
  if (id === mail) {
    await buttons.nth(1).click();
    assert.equal(await lab.locator('li[data-included=true]').count(), 3);
    await lab.locator('input').check();
    assert.equal(await lab.locator('li[data-included=true]').count(), 4);
    assert.equal(await status.locator('annotation').textContent(), '=\\frac{1}{4}');
    await buttons.nth(2).click();
    assert.equal(await status.locator('annotation').textContent(), '=\\frac{1}{2}');
  } else if (id === vector) {
    for (const [index, distance, displacement] of [[0,7,5],[1,5,5],[2,6,0]]) {
      await buttons.nth(index).click();
      assert((await status.innerText()).includes(ko ? '걸은 거리 '+distance+'미터' : 'Walked '+distance+' metres'));
      assert.equal(await status.locator('annotation').textContent(), displacement+'\\,\\mathrm{m}');
    }
  } else if (id === 'gradients') {
    for (const [i, value] of [9,4,0,16].entries()) {
      await buttons.nth(i).click();
      assert((await status.locator('annotation').textContent()).endsWith('='+value));
    }
    assert.equal(await lab.locator('.ai-loss-point').evaluate(el => getComputedStyle(el).transitionDuration), '0s');
  } else {
    await buttons.nth(2).click();
    const odds = status.locator('annotation').first();
    assert((await odds.textContent()).includes('0.750'));
    await buttons.nth(1).click();
    await lab.locator('input').fill('-0.5');
    assert((await status.locator('annotation').nth(1).textContent()).includes('-0.549'));
    const before = await odds.textContent();
    await buttons.first().click();
    assert.equal(await odds.textContent(), before);
    await buttons.nth(3).click();
    assert((await status.locator('annotation').nth(1).textContent()).includes('m\\approx0.000'));
  }

  const story = opening.locator('.ai-opening-story');
  await story.locator('summary').click();
  const expected = {[mail]:'2/3', [vector]:'6^2+8^2=100', gradients:'(18-20)^2=4', [spin]:'(1-3)/4=-1/2'};
  assert((await story.locator('details annotation').allTextContents()).includes(expected[id]));
}

async function checkComparison(page, id, view, expected, ko) {
  await page.goto(book + id + '/#lesson-opening');
  await page.waitForFunction(l => document.querySelector('.ai-book')?.lang === l, ko ? 'ko' : 'en');
  const activity = page.locator('.ai-first-comparison');
  assert.equal(await activity.locator('figure').getAttribute('data-view'), view);
  const label = page.locator('.ai-chapter-deck');
  assert((await label.innerText()).endsWith('?'));
  await activity.locator('summary').first().focus();
  await page.keyboard.press('Enter');
  assert(await activity.locator('details p').first().isVisible());
  const predict = activity.locator('fieldset').last();
  await predict.locator('button').nth(expected + 1).click();
  assert((await activity.locator('[aria-live]').innerText()).includes(ko ? '예상과 같습니다' : 'prediction matches'));
  const revealed = activity.locator('.ai-compare-row').last();
  assert.equal(await revealed.locator('annotation').count(), 1);
  const audit = await new AxeBuilder({page}).include('.ai-first-comparison').include('.ai-first-application')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
  assert.deepEqual(audit.violations.map(v => [v.id, v.nodes.map(n => n.target)]), [], id);
  await predict.locator('button').nth((expected + 2) % 3).click();
  assert((await activity.locator('[aria-live]').innerText()).includes(ko ? '비교해 보세요' : 'Compare'));
  const solution = activity.locator('details').last();
  await solution.locator('summary').click();
  const source = solution.locator('a');
  const target = await source.getAttribute('href');
  await source.click();
  await page.waitForFunction(h => location.hash === h && !!document.getElementById(decodeURIComponent(h.slice(1))), target);
  if (await activity.locator('fieldset').count() === 2) {
    await activity.locator('fieldset').first().locator('button').last().click();
    assert.equal(await activity.locator('[aria-live]').innerText(), '');
    assert.equal(await solution.getAttribute('open'), null);
  }
  const links = page.locator('.ai-chapter-links a');
  for (const i of [1, 2]) {
    await links.nth(i).click();
    for (const l of [ko ? 'en' : 'ko', ko ? 'ko' : 'en']) {
      await page.getByRole('button', { name: l.toUpperCase(), exact: true }).first().click();
      await page.waitForFunction(([lang, index]) => document.querySelector('.ai-book')?.lang === lang &&
        document.querySelectorAll('.ai-chapter-links a')[index].hash === location.hash, [l, i]);
    }
  }
  if (!ko) assert.doesNotMatch(await activity.innerText(), /[가-힣]/);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), 0);
}

async function run() {
  const browser = await chromium.launch({ executablePath: process.env.SUANLAB_BROWSER_PATH || '/usr/bin/google-chrome', args: ['--no-sandbox'] });
  try {
    for (const language of ['ko', 'en']) {
      const ko = language === 'ko';
      const context = await browser.newContext({ viewport: {width:ko ? 390 : 1440, height:900}, reducedMotion:'reduce' });
      const page = await context.newPage();
      await page.addInitScript(l => localStorage.setItem('suanlab-language', l), language);
      await page.route('**/*', route => new URL(route.request().url()).origin === new URL(base).origin ? route.continue() : route.abort());
      for (const id of [mail, vector, 'gradients', spin]) {
        assert.equal((await page.goto(book + id + '/')).status(), 200);
        await page.waitForFunction(l => document.querySelector('.ai-book')?.lang === l && document.documentElement.dataset.siteMotion === 'paused', language);
        await checkPilot(page, id, ko);
        await checkPrediction(page, ko, id);
        const solution = page.locator('.ai-reading-solution').filter({has:page.locator('.ai-table-figure')}).last();
        await solution.locator(':scope > summary').click();
        await solution.locator('.ai-table-figure > summary').click();
        assert(await solution.locator('.ai-chart-track').first().isVisible());
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - document.documentElement.clientWidth), 0);
      }
      for (const [id, view, change] of [
        ['propositions-implications', 'count', -1], ['probability-spaces-events', 'share', 1],
        ['complex-polar-maps', 'position', 1], ['gaussian-time-frequency-localization', 'position', 0],
      ]) await checkComparison(page, id, view, change, ko);
      await page.goto(book);
      await page.waitForFunction(l => document.querySelector('.ai-book')?.lang === l, language);
      const trails = page.locator('.ai-reading-trails');
      assert.equal(await trails.locator('article').count(), 3);
      assert.equal(await trails.locator('li a').count(), 11);
      const trailAudit = await new AxeBuilder({page}).include('.ai-reading-trails').withTags(['wcag2a', 'wcag2aa', 'wcag21aa']).analyze();
      assert.deepEqual(trailAudit.violations.map(v => v.id), []);
      await trails.locator('article').last().locator('a').nth(1).click();
      await page.waitForURL('**/' + vector + '/#lesson-opening');
      await context.close();
    }
    const staticPage = await browser.newPage({javaScriptEnabled:false});
    await staticPage.goto(book + 'gradients/');
    const details = staticPage.locator('#chapter-prediction details').last();
    await details.locator('summary').click();
    assert(await details.locator('a').isVisible());
    await staticPage.goto(book + 'propositions-implications/');
    const fallback = staticPage.locator('.ai-first-comparison details').last();
    await fallback.locator('summary').click();
    assert((await fallback.locator('annotation').textContent()).endsWith('=-1'));
    console.log('16 chapter sessions, two interest-trail sessions and two JavaScript-free solutions passed.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
