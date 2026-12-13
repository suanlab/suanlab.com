const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const AxeBuilder = require('@axe-core/playwright').default;
const base = process.env.SUANLAB_TEST_BASE || 'http://127.0.0.1:4175';
const route = '/book/interactive/scenes/campus-robot/';

async function main() {
  const browser = await chromium.launch({ executablePath: process.env.SUANLAB_BROWSER_PATH || '/usr/bin/google-chrome',
    args: ['--no-sandbox', '--enable-unsafe-swiftshader', '--use-angle=swiftshader'] });
  try {
    for (const lang of ['ko','en']) {
      const ko = lang === 'ko';
      const context = await browser.newContext({ viewport: {width: ko ? 360 : 1280, height:850}, reducedMotion:'reduce' });
      await context.addInitScript(l => localStorage.setItem('suanlab-language',l),lang);
      await context.route('**/*',r => new URL(r.request().url()).origin === new URL(base).origin ? r.continue() : r.abort());
      const page = await context.newPage(), errors = [];
      page.on('pageerror',err=>errors.push(err.message));
      await page.goto(base + (ko ? '/book/interactive/' : '/book/online/physics-math-for-ai/'));
      await page.locator('#scenes a').click(); await page.waitForURL('**'+route);
      const shell = page.locator('.campus-lesson'), viewport = shell.locator('.campus-viewport');
      await page.waitForFunction(l=>document.querySelector('.campus-lesson')?.lang === l,lang);
      const step = shell.getByRole('button',{name:ko?'한 걸음':'Step forward',exact:true});
      const pressSteps = async n => { for (let i=0;i<n;i++) await step.click(); };
      assert(await step.isDisabled());
      assert.equal(await shell.getByRole('button',{name:ko?'주행 재생':'Play route',exact:true}).count(),0);
      if (ko) await viewport.locator('.campus-map').waitFor({state:'visible'});
      else await shell.locator('[data-renderer=three] canvas').waitFor();
      await shell.locator('.campus-choices button').nth(1).focus();
      await page.keyboard.press('Enter');
      await pressSteps(7);
      const result = shell.locator('.campus-result');
      assert((await result.innerText()).includes('7 m'));
      await result.locator('summary').first().click();
      assert((await result.locator('annotation').textContent()).includes('3^2+4^2'));
      await result.getByRole('button').last().click();
      if (ko) await shell.locator('.campus-map-pin').last().click();
      else await shell.locator('.campus-choices button').last().click();
      await pressSteps(3);
      assert.equal(await shell.locator('.campus-beacon-status').getAttribute('data-visible'),'true');
      if (!ko) await shell.getByRole('button',{name:'Robot camera',exact:true}).click();
      await pressSteps(4);
      assert.equal(await shell.locator('.campus-beacon-status').getAttribute('data-visible'),'false');
      assert((await shell.locator('.campus-readout').innerText()).endsWith('5 m'));
      await result.getByRole('button').first().click();
      assert((await shell.locator('.campus-readout').innerText()).endsWith('4 m'));
      await shell.locator('.campus-check input').uncheck();
      assert(await step.isDisabled()); await shell.locator('.campus-choices button').nth(1).click();
      await pressSteps(7);
      assert((await shell.locator('.campus-readout').innerText()).endsWith('4 m'));
      await result.getByRole('button').last().click();
      assert.equal(await shell.locator('tbody tr').count(),3);
      await shell.locator('input[type=range]').fill('0.8'); await pressSteps(6);
      await result.locator('summary').first().click();
      assert((await result.locator('annotation').last().textContent()).endsWith('=0'));
      const other = ko ? 'EN' : 'KO';
      await page.getByRole('button',{name:other,exact:true}).first().click();
      await page.waitForFunction(l=>document.querySelector('.campus-lesson')?.lang === l,other.toLowerCase());
      assert.equal(await shell.locator('input[type=range]').inputValue(),'0.8');
      assert(await result.isVisible());
      await page.getByRole('button',{name:lang.toUpperCase(),exact:true}).first().click();
      await page.waitForFunction(l=>document.querySelector('.campus-lesson')?.lang === l,lang);
      if (!ko) assert.doesNotMatch(await shell.innerText(),/[가-힣]/);
      assert.equal(await shell.locator('.katex-error').count(),0);
      assert.equal(await page.evaluate(()=>document.documentElement.scrollWidth-document.documentElement.clientWidth),0);
      const axe = await new AxeBuilder({page}).include('.campus-lesson').withTags(['wcag2a','wcag2aa','wcag21aa']).analyze();
      assert.deepEqual(axe.violations.map(v=>[v.id,v.nodes.map(n=>n.target)]),[],lang);
      if (!ko) {
        await page.evaluate(()=>document.querySelector('.campus-three canvas').getContext('webgl2').getExtension('WEBGL_lose_context').loseContext());
        await shell.locator('[data-renderer=map]').waitFor();
        assert(await result.isVisible());
      }
      assert.equal(await shell.locator('.campus-reading > div a').count(),3);
      assert.deepEqual(errors,[]);
      await context.close();
    }
    const context = await browser.newContext({viewport:{width:1100,height:850},reducedMotion:'no-preference'});
    await context.addInitScript(()=>{
      localStorage.setItem('suanlab-language','en');
      const getContext=HTMLCanvasElement.prototype.getContext;
      HTMLCanvasElement.prototype.getContext=function(kind,...args) { return kind.startsWith('webgl') ? null : getContext.call(this,kind,...args); };
    });
    const page=await context.newPage(); await page.goto(base+route);
    await page.getByText('Continuing on the map',{exact:false}).waitFor();
    await page.locator('.campus-choices button').last().click();
    await page.getByRole('button',{name:'Play route',exact:true}).click();
    await page.locator('.campus-result').waitFor();
    assert((await page.locator('.campus-result').innerText()).includes('7 m'));
    await context.close();
    console.log('Campus scene passed both languages, 3D and map routes, camera occlusion, wheel slip, calibration, keyboard-accessible controls, playback and WebGL fallback.');
  } finally { await browser.close(); }
}
main().catch(error=>{console.error(error);process.exitCode=1;});
