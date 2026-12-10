import assert from 'node:assert/strict';
import test from 'node:test';
import { execFileSync } from 'node:child_process';
import type { Root } from 'hast';
import { renderToString } from 'katex';
import { domainVisualExamples } from '../src/data/domain-visual-examples';
import { curriculumDomains } from '../src/data/learning-curriculum';
import { scalarValue, addTableFigures } from '../src/lib/learning-table-figures';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkRehype from 'remark-rehype';
import rehypeStringify from 'rehype-stringify';

test('every domain has a bilingual warm-up with a finite, ordered numerical preparation and renderable mathematics', () => {
  assert.deepEqual(Object.keys(domainVisualExamples).sort(), curriculumDomains.map(d=>d.id).sort());
  for (const e of Object.values(domainVisualExamples)) {
    assert(e.points.length >= 3);
    assert(e.points.every((p,i)=>Number.isFinite(p.y) && (i===0 || p.x>e.points[i-1].x)));
    for (const field of [e.question,e.input,e.output,e.takeaway]) {
      assert.match(field.ko, /[가-힣]/);
      assert.match(field.en, /[a-z]/i);
      assert.doesNotMatch(field.en, /[가-힣]/);
    }
    assert.doesNotThrow(()=>renderToString(e.tex,{strict:'error',throwOnError:true}));
  }
  assert.deepEqual(domainVisualExamples['numerical-simulation'].points.map(p=>p.y),[0,.5,.75,.875]);
  assert.deepEqual(domainVisualExamples['bayesian-inference'].points.map(p=>p.y),[1,1.5,2.25,3.375]);
  assert.deepEqual(domainVisualExamples['quantum-physics'].points.map(p=>p.y),[1,.25,0,.25]);
});

test('chart only comparable signed scalar columns, retaining original row order, signs and source precision', async()=>{
  for (const raw of ['1/0','∞','<0.01','1 ± 0.2','1e-500','1 kg','-','12345678901234567','1–2']) assert.equal(scalarValue(raw),undefined,raw);
  assert.equal(scalarValue('−3/4'),-.75);
  const parser = unified().use(remarkParse).use(remarkGfm).use(remarkRehype)
    .use(() => (tree: Root) => addTableFigures(tree,false)).use(rehypeStringify);
  const content = String(await parser.process('| Case | Gain | Range |\n|---|---|---|\n| A | −1/2 | <1 |\n| B | 1.00 | 2 |'));
  assert.equal((content.match(/class="ai-chart-bar"/g)??[]).length,2);
  assert.match(content,/transform-origin:right/);
  assert.match(content,/transform-origin:left/);
  assert.match(content,/\\frac\{-1\}\{2\}/);
  assert.match(content,/>1\.00<\/code>/);
  assert.doesNotMatch(content,/<summary>Range/);
  const repeated = String(await parser.process('| Case | Gain |\n|---|---|\n| A | 1 |\n| A | 2 |'));
  assert.doesNotMatch(repeated,/ai-table-figure/);
});

test('the reader supplies a bilingual interactive comparison in every registered manuscript', async () => {
  const { readFileSync } = await import('node:fs');
  const data = (await import('../src/data/learning-worked-cases.json')).default;
  const { workedCaseFor } = await import('../src/data/learning-worked-cases');
  const { differenceTex, sampleValue } = await import('../src/lib/learning-sample-values');
  const lines = readFileSync('docs/online-learning/physics-math-for-ai/visual-content-audit.csv', 'utf8').trim().split('\n');
  const fields = lines.shift()!.split(',');
  const expected = lines.map(line => Object.fromEntries(line.split(',').map((value, i) => [fields[i], value])))
    .filter(row => row.ko_charts === '0' || row.en_charts === '0').map(row => row.unit);
  assert.deepEqual(Object.keys(data).sort(), expected.sort());
  assert.equal(new Set(Object.values(data).map(c => c.en.story)).size, expected.length);
  for (const id of expected) {
    const c = workedCaseFor(id)!;
    assert(c.points.length >= 2);
    assert.equal(new Set(c.points.map(([x]) => sampleValue(x))).size, c.points.length);
    for (const [x, y] of c.points) {
      assert(Number.isFinite(sampleValue(x)) && Number.isFinite(sampleValue(y)), id);
      assert.equal(differenceTex(y, y), '0');
    }
    renderToString(c.tex, { strict: 'error', throwOnError: true });
    for (const field of ['input', 'output', 'story'] as const) {
      assert.match(c.ko[field], /[가-힣]/);
      assert.doesNotMatch(c.en[field], /[가-힣]/);
      for (const locale of ['ko', 'en'] as const) {
        for (const part of c[locale][field].matchAll(/\$([^$]+)\$/g)) renderToString(part[1], { strict: 'error', throwOnError: true });
      }
    }
  }
  assert.equal(differenceTex('2/3','1/2'), '\\frac{1}{6}');
  assert.equal(differenceTex('-0.25','1/2'), '\\frac{-3}{4}');
  assert.equal(differenceTex('1.00','+1'), '0');
  assert.equal(differenceTex('0.1/3','0.01'), '\\frac{7}{300}');
  assert.equal(differenceTex('999999999999999/7','999999999999998/7'), '\\frac{1}{7}');
});

test('independent lesson benchmarks reproduce each plotted sample', () => {
  execFileSync('python3', ['scripts/learning/check-worked-case-values.py']);
});

test('chapter plates link localized figures or typeset equations to their source section', async () => {
  const { getLearningContent } = await import('../src/lib/learning-content');
  for (const [id, kind] of [['vectors-and-forces', 'image'], ['counting-permutations', 'equation']]) {
    const lesson = await getLearningContent(id, 'reader');
    for (const locale of ['ko','en'] as const) {
      const plate = lesson.preview?.[locale];
      assert(plate && plate.kind === kind);
      assert(lesson.outline[locale].some(h => h.id === plate.heading.id && h.title === plate.heading.title));
      if (plate.kind === 'image') {
        assert(plate.alt.length && lesson[locale].includes(plate.src) && lesson[locale].includes('<figcaption'));
      } else {
        renderToString(plate.tex, { strict: 'error', throwOnError: true });
      }
    }
  }
});

test('each lab-led chapter poses a bilingual question with a strictly typeset hand calculation', async () => {
  const readings = (await import('../src/data/chapter-lab-readings.json')).default;
  const { learningUnits } = await import('../src/data/interactive-book');
  const registered = new Set<string>(learningUnits.map(u => u.id));
  for (const [id, reading] of Object.entries(readings)) {
    assert(registered.has(id), id);
    assert.match(reading.question.ko, /[가-힣]/);
    assert.doesNotMatch(reading.question.en + reading.explanation.en, /[가-힣]/);
    renderToString(reading.tex, { strict: 'error', throwOnError: true });
  }
});

test('each course domain starts with a question and explanation in both languages', async () => {
  const { domainUnits } = await import('../src/data/learning-paths');
  const { getLearningContent } = await import('../src/lib/learning-content');
  for (const domain of curriculumDomains) {
    const first = domainUnits(domain.id)[0];
    const lesson = await getLearningContent(first, 'reader');
    for (const locale of ['ko', 'en'] as const) {
      const story = lesson.story?.[locale];
      assert(story, first + ': ' + locale);
      assert(story.question.endsWith('?') && story.answer.length > 20, first);
      assert(!lesson[locale].includes(story.question), first + ': repeated question in the body');
      assert.equal((lesson[locale].match(/<details class="ai-reading-section"/g) || []).length, lesson.outline[locale].length, first);
      assert.equal((lesson[locale].match(/<details class="ai-reading-section" open>/g) || []).length, lesson.outline[locale].length, first);
    }
  }
});

test('worked introductions precede the complete original chapter and its final research exercise', async () => {
  const { getLearningContent } = await import('../src/lib/learning-content');
  const { default: entries } = await import('../src/data/chapter-first-readings.json');
  for (const [id, entry] of Object.entries(entries)) {
    if (!('example' in entry.ko || 'example' in entry.en)) continue;
    const original = await getLearningContent(id);
    const reader = await getLearningContent(id, 'reader');
    for (const locale of ['ko', 'en'] as const) {
      const introduction = entry[locale];
      assert('heading' in introduction && 'example' in introduction, id);
      assert.equal(reader.outline[locale][0].title, introduction.heading, id);
      const exercise = locale === 'ko'
        ? { id: '조건을-바꾸어-다시-풀기', title: '조건을 바꾸어 다시 풀기' }
        : { id: 'try-a-different-condition', title: 'Try a different condition' };
      assert.deepEqual(reader.outline[locale].slice(1), [...original.outline[locale], exercise], id);
      assert(!reader[locale].includes('katex-error'), id);
    }
  }
});
