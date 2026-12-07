// Run against the exported site, or set SUANLAB_TEST_BASE to another preview.
import assert from 'node:assert/strict';
import { chromium } from 'playwright';

const base = process.env.SUANLAB_TEST_BASE || 'http://127.0.0.1:4175';
const chapter = id => base + '/book/online/physics-math-for-ai/' + id + '/';

async function run() {
  const browser = await chromium.launch({
    executablePath: process.env.SUANLAB_BROWSER_PATH || '/usr/bin/google-chrome',
    args: ['--no-sandbox', '--enable-unsafe-swiftshader'],
  });
  try {
    const page = await browser.newPage({ reducedMotion: 'no-preference' });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => new URL(route.request().url()).origin === new URL(base).origin ? route.continue() : route.abort());
    await page.addInitScript(() => {
      if (!localStorage.getItem('suanlab-language')) localStorage.setItem('suanlab-language', 'en');
    });
    await page.goto(chapter('propositions-implications'));
    const slider = page.locator('.ai-worked-plot');
    const play = page.locator('.ai-worked-figure .ai-sample-play');
    await page.waitForFunction(() => document.documentElement.dataset.siteMotion === 'running' && document.documentElement.lang === 'en');
    await play.click();
    assert.equal(await slider.getAttribute('aria-valuenow'), '1');
    await page.waitForFunction(() => document.querySelector('.ai-worked-plot').getAttribute('aria-valuenow') === '2');
    await play.click();
    assert.equal(await play.innerText(), 'Play in order');
    await page.getByRole('button', { name: 'Input 0', exact: true }).click();
    assert.equal(await slider.getAttribute('aria-valuenow'), '1');
    await slider.press('End');
    const last = await slider.getAttribute('aria-valuemax');
    assert.equal(await slider.getAttribute('aria-valuenow'), last);
    await play.click();
    assert.equal(await slider.getAttribute('aria-valuenow'), '1');
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }));
    await page.waitForFunction(() => document.querySelector('.ai-sample-play').textContent === 'Play in order');
    await page.locator('.ai-reader-menu > summary').click();
    await page.locator('.ai-graph-motion-option button').click();
    assert.equal(await play.isVisible(), false);
    await page.reload();
    await page.waitForFunction(() => document.documentElement.lang === 'en' && document.documentElement.dataset.siteMotion === 'paused');
    assert.equal(await play.isVisible(), false);
    await page.locator('.ai-reader-menu > summary').click();
    await page.locator('.ai-graph-motion-option button').click();

    const concept = page.locator('#visual-intuition svg[role="img"]').first();
    await concept.evaluate(el => el.scrollIntoView({ behavior: 'instant', block: 'center' }));
    await page.waitForFunction(() => document.querySelector('#visual-intuition svg[role="img"]').getAnimations({ subtree: true }).length > 0);
    assert.equal(await concept.locator('text').evaluateAll(labels => labels.some(label => label.getAnimations().length)), false);

    await page.setViewportSize({ width: 390, height: 844 });
    await page.goto(chapter('harmonic-action-stationary-saddle'));
    await page.waitForFunction(() => document.documentElement.lang === 'en' && document.documentElement.dataset.siteMotion === 'running');
    const illustration = page.locator('.ai-prose img').first();
    await illustration.evaluate(el => {
      for (let node = el.parentElement; node; node = node.parentElement) {
        if (node instanceof HTMLDetailsElement) node.open = true;
      }
      el.scrollIntoView({ behavior: 'instant', block: 'center' });
    });
    await page.waitForFunction(() => getComputedStyle(document.querySelector('.ai-prose img')).content.includes('blob:'));
    await page.waitForFunction(() => getComputedStyle(document.querySelector('.ai-prose img')).content === 'normal');

    await page.locator('.ai-first-chart').click();
    const column = page.locator('.ai-table-figure').first().locator('details').first();
    await column.locator('button').click();
    const dialog = page.locator('.ai-pair-dialog[open]');
    const rows = dialog.locator('select');
    await dialog.locator('.ai-sample-play').click();
    assert.equal(await rows.nth(1).inputValue(), '0');
    await page.waitForFunction(() => document.querySelectorAll('.ai-pair-dialog select')[1].value === '1');
    assert.equal(await rows.first().inputValue(), '0');
    await rows.nth(1).selectOption('0');
    assert.equal(await dialog.locator('.ai-sample-play').innerText(), 'Play in order');
    await dialog.getByRole('button', { name: 'Close' }).click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);

    await page.emulateMedia({ reducedMotion: 'reduce' });
    await page.evaluate(() => localStorage.setItem('suanlab-language', 'ko'));
    await page.goto(chapter('propositions-implications'));
    await page.waitForFunction(() => document.documentElement.lang === 'ko');
    assert.equal(await play.textContent(), '순서대로 재생');
    assert.equal(await play.isVisible(), false);
    await slider.press('Home');
    assert.equal(await slider.getAttribute('aria-valuenow'), '1');
    await page.getByRole('button', { name: 'EN', exact: true }).first().click();
    await page.waitForFunction(() => document.documentElement.lang === 'en');
    assert.equal(await page.locator('.ai-unit-manuscript').count(), 1);
    assert.equal(await play.textContent(), 'Play in order');
    assert.deepEqual(errors, []);
    console.log('Verified sample playback, manual selection, offscreen pause, motion preferences, mobile table comparison and manuscript drawing.');
  } finally {
    await browser.close();
  }
}
run().catch(error => { console.error(error); process.exitCode = 1; });
