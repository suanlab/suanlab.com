import assert from 'node:assert/strict';
import test from 'node:test';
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
