/** Run from the project root with npx tsx scripts/learning/audit-visual-examples.ts. */
import assert from 'node:assert/strict';
import { readFile, writeFile } from 'node:fs/promises';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMath from 'remark-math';
import remarkGfm from 'remark-gfm';
import remarkRehype from 'remark-rehype';
import { visit } from 'unist-util-visit';
import type { Root } from 'hast';
import { learningUnits, learningGuides } from '../../src/data/interactive-book';
import { learningLocation } from '../../src/data/learning-paths';
import { curriculumDomains } from '../../src/data/learning-curriculum';
import { domainVisualExamples, domainExample } from '../../src/data/domain-visual-examples';
import { workedCaseFor } from '../../src/data/learning-worked-cases';
import { addTableFigures } from '../../src/lib/learning-table-figures';

const parser = unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkRehype);
async function inspect(id: string, locale: 'ko' | 'en') {
  const src = await readFile(`content/learning/physics-math-for-ai/${id}.${locale}.md`, 'utf8');
  const tree = await parser.run(parser.parse(src)) as Root;
  const chartValues: string[] = [];
  let firstVisualOrEquation: 'image' | 'chart' | 'equation' | 'none' = 'none';
  const metrics = { tables: 0, charts: 0, images: 0, sections: 0, equations: 0 };
  visit(tree, 'element', node => {
    if (node.tagName === 'table') metrics.tables++;
    if (node.tagName === 'img') metrics.images++;
    if (node.tagName === 'h2') metrics.sections++;
    if (Array.isArray(node.properties.className) && node.properties.className.includes('math-display')) metrics.equations++;
  });
  const before = JSON.stringify(tree);
  addTableFigures(tree, locale === 'ko');
  visit(tree, 'element', node => {
    const classes = Array.isArray(node.properties.className) ? node.properties.className : [];
    if (firstVisualOrEquation === 'none') {
      if (node.tagName === 'img') firstVisualOrEquation = 'image';
      else if (classes.includes('ai-table-figure')) firstVisualOrEquation = 'chart';
      else if (classes.includes('math-display')) firstVisualOrEquation = 'equation';
    }
    if (classes.includes('ai-table-figure')) {
      metrics.charts++;
      chartValues.push('table');
      visit(node, 'element', row => {
        if (row.tagName === 'details') chartValues.push('column');
        if (row.tagName !== 'li') return;
        const formula = row.children.at(-1);
        if (formula?.type !== 'element') return;
        const value = formula.children[0];
        if (value?.type === 'text') chartValues.push(value.value);
      });
    }
  });
  const withoutCharts = JSON.stringify(tree, (key, value) => key === 'children' && Array.isArray(value)
    ? value.filter(node => !node.properties?.className?.includes('ai-table-figure'))
    : value);
  assert.equal(withoutCharts, before, id + '.' + locale + ': original content changed');
  return {...metrics, chartValues, firstVisualOrEquation: String(firstVisualOrEquation)};
}
async function audit() {
  assert.deepEqual(Object.keys(domainVisualExamples).sort(), curriculumDomains.map(d => d.id).sort());
  type Metrics = Awaited<ReturnType<typeof inspect>>;
  const rows: {id:string; domain:string; ko:Metrics; en:Metrics; steps:number; experiments:number}[] = [];
  for (const {id} of learningUnits) {
    const at = learningLocation(id)!;
    assert(domainExample(at.domain.id));
    const guide = learningGuides[id];
    for (const locale of ['ko','en'] as const) {
      assert(guide.steps.length && guide.steps.every(s => s.diagram[locale].trim() && s.explanation[locale].trim()));
      assert(guide.experiments.length && guide.experiments.every(e => e.predict[locale].trim() && e.action[locale].trim() && e.explain[locale].trim()));
    }
    const [ko,en] = await Promise.all([inspect(id,'ko'), inspect(id,'en')]);
    rows.push({id, domain:at.domain.id, ko,en, steps:guide.steps.length, experiments:guide.experiments.length});
  }
  const output = 'docs/online-learning/physics-math-for-ai';
  const fields = ['sections','equations','tables','charts','images'] as const;
  const header = ['unit','domain','concept_steps','guided_experiments','same_chart_value_text','ko_first_visual_or_equation','en_first_visual_or_equation', ...['ko','en'].flatMap(lang=>fields.map(f=>lang+'_'+f)), 'reader_comparison', 'ko_reader_first_visual_or_equation', 'en_reader_first_visual_or_equation'];
  const csv = rows.map(r => {
    const worked = workedCaseFor(r.id);
    assert(worked || (r.ko.charts && r.en.charts), 'Missing bilingual comparison: ' + r.id);
    const sameValues = JSON.stringify(r.ko.chartValues) === JSON.stringify(r.en.chartValues);
    return [r.id, r.domain, r.steps, r.experiments, sameValues, r.ko.firstVisualOrEquation, r.en.firstVisualOrEquation,
      ...[r.ko, r.en].flatMap(lang => fields.map(f => lang[f])), worked ? 'worked_case' : 'table_rows',
      ...[r.ko, r.en].map(lang => worked ? 'worked_case' : lang.firstVisualOrEquation)].join(',');
  });
  await writeFile(output+'/visual-content-audit.csv',[header.join(','),...csv,''].join('\n'));
  const summarize = (list: typeof rows) => ({
    units:list.length, chartsBoth:list.filter(r=>r.en.charts && r.ko.charts).length,
    imagesBoth:list.filter(r=>r.en.images && r.ko.images).length,
    workedCases:list.filter(r=>workedCaseFor(r.id)).length,
    manuscriptsWithoutChartOrImage:list.filter(r=>!r.ko.charts && !r.en.charts && !r.ko.images && !r.en.images).length,
    asymmetricCharts:list.filter(r=>r.ko.charts!==r.en.charts).length,
    koTables:list.reduce((n,r)=>n+r.ko.charts,0), enTables:list.reduce((n,r)=>n+r.en.charts,0),
  });
  console.log(summarize(rows));
}
audit().catch(e=>{console.error(e);process.exitCode=1;});
