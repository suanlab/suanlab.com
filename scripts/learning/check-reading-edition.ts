import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { parseFragment, type DefaultTreeAdapterMap } from 'parse5';
import { CheckerRational } from '../../src/lib/learning-real-time-validation-rational';
import { workbookProblem, type WorkbookProblem } from '../../src/lib/learning-workbooks';
import { lessonFormulaTex } from '../../src/lib/learning-notation';
import type { ReadingCase } from '../../src/lib/learning-reading-case';
import { renderToString } from 'katex';
import { learningGuides, learningUnits } from '../../src/data/interactive-book';
import { domainUnits, learningLocation, learningPaths, pathUnits } from '../../src/data/learning-paths';
import { getLearningContent } from '../../src/lib/learning-content';
import { transferFor } from '../../src/lib/learning-reading-transfer';
import { sampleValue } from '../../src/lib/learning-sample-values';
import labelsKo from '../../src/data/learning-guide-labels.ko.json';
import scenes from '../../src/data/first-reading-scenes.json';
import firstReadings from '../../src/data/chapter-first-readings.json';
import applications from '../../src/data/first-reading-applications.json';
import problems from '../../src/data/reading-domain-problems.json';

const root = 'docs/online-learning/physics-math-for-ai/';
const reportPath = root + 'reading-edition-coverage.csv';
const locales = ['ko', 'en'] as const;
const all = learningPaths.flatMap(pathUnits);
const order: typeof all = [], done = new Set<string>();
while (order.length < all.length) {
  const ready = all.filter(id=>!done.has(id) && learningUnits.find(u=>u.id===id)!.prerequisiteIds.every(p=>done.has(p)));
  assert(ready.length, 'The prerequisite graph contains a cycle');
  order.push(...ready);
  ready.forEach(id=>done.add(id));
}
const csv = (s: string | number) => '"' + String(s).replaceAll('"','""') + '"';
function exact(raw: string) {
  const text = raw.trim().replace(/^[$\x60]|[$\x60]$/g, '').replaceAll('−', '-')
    .replace(/^\\(?:t|d)?frac\{(-?\d+)\}\{(\d+)\}$/, '$1/$2');
  const fraction = /^([+-]?)(\d*)\.?(\d*)(?:\/(\d+))?$/.exec(text);
  assert(fraction && (fraction[2] || fraction[3]), raw);
  const [, sign, whole, digits, denominator = '1'] = fraction;
  return CheckerRational.of(BigInt(sign + (whole + digits)), BigInt(denominator) * BigInt('1' + '0'.repeat(digits.length)));
}

function tex(value: CheckerRational) {
  if (value.d === BigInt(1)) return value.text();
  const negative = value.n < BigInt(0);
  return (negative ? '-' : '') + '\\frac{' + (negative ? -value.n : value.n) + '}{' + value.d + '}';
}

function checkArithmetic(problem: WorkbookProblem, source: ReadingCase, id: string) {
  const rows = problem.rows.map(i => source.rows[i]);
  assert(rows.every(Boolean), id);
  assert.equal(new Set(problem.rows).size, rows.length, id);
  const values = rows.map(([, y]) => exact(y));
  if (problem.kind === 'sign') {
    assert.equal(rows.length, 2, id);
    const equation = values.map(y => '\\operatorname{sgn}\\!\\left(' + tex(y) + '\\right)=' + Math.sign(Number(y.n))).join(',\\qquad ');
    assert(problem.markdown.includes(equation + '.'), id);
    return;
  }
  assert.equal(rows.length, 3, id);
  const [a, m, b] = rows.map(([x]) => exact(x));
  const [ya, ym, yb] = values;
  assert(m.sub(a).n > BigInt(0) && b.sub(m).n > BigInt(0), id);
  const weight = m.sub(a).div(b.sub(a));
  const estimate = ya.add(weight.mul(yb.sub(ya)));
  assert(problem.markdown.includes('w=\\frac{x_m-x_a}{x_b-x_a}=' + tex(weight) +
    ',\\qquad \\widehat y_m=(1-w)y_a+wy_b=' + tex(estimate) + '.'), id);
  assert(problem.markdown.includes('r=y_m-\\widehat y_m=' + tex(ym) +
    '-\\left(' + tex(estimate) + '\\right)=' + tex(ym.sub(estimate)) + '.'), id);
}

function elements(root: DefaultTreeAdapterMap['parentNode']): DefaultTreeAdapterMap['element'][] {
  return root.childNodes.flatMap(child => 'tagName' in child ? [child, ...elements(child)] : []);
}
const hasClass = (el: DefaultTreeAdapterMap['element'], name: string) =>
  el.attrs.some(a => a.name === 'class' && a.value.split(' ').includes(name));

async function main() {
  let formulas = 0, labels = 0;
  const pilots = Object.entries(firstReadings).filter(([, entry]) => 'readingPath' in entry.en).map(([id]) => id);
  assert.equal(pilots.length, 4);
  assert.equal(new Set([...Object.keys(scenes), ...pilots]).size, order.length);
  assert.equal(Object.keys(scenes).length + pilots.length, order.length);
  assert.deepEqual(Object.keys(applications).sort(), Object.keys(problems).sort());
  const questions = { ko: new Set<string>(), en: new Set<string>() };
  const counts = {holdout:0, sign:0};
  const rows: (string|number)[][] = [['order','path','domain','unit','prerequisites','ko opening','en opening','practice source','ko measured quantity','en measured quantity','source cases','guided experiments','transfer prompt (EN)','opening activity','ko first question','en first question','ko mathematics target','en mathematics target','ko research target','en research target','research exercise','verification']];
  for (const id of order) {
    const unit = learningUnits.find(u=>u.id===id)!;
    const location = learningLocation(id)!;
    const chapter = await getLearningContent(id,'reader');
    const cases = chapter.readingCase!;
    assert(cases,id);
    assert.deepEqual(cases.ko.rows.map(r=>sampleValue(r[1])),cases.en.rows.map(r=>sampleValue(r[1])),id);
    const prime = domainUnits(location.domain.id)[0];
    const prompt = transferFor(unit);
    for (const step of learningGuides[id].steps) {
      const latex = lessonFormulaTex(step.formula);
      if (latex) { renderToString(latex, {throwOnError:true, strict:'error'}); formulas++; }
      else {
        assert(step.formula in labelsKo,id+' untranslated guide label');
        labels++;
      }
    }
    const enProblem = await workbookProblem(id, 'en');
    counts[enProblem.kind]++;
    for(const l of locales){
      const problem = await workbookProblem(id, l);
      assert.equal(problem.kind,enProblem.kind,id);
      assert.deepEqual(problem.rows,enProblem.rows,id);
      checkArithmetic(problem, cases[l], id+'.'+l);
      assert(chapter.story?.[l]?.question && chapter.story[l]?.answer, id);
      const example=cases[l];
      assert(example.rows.length>=2 && example.input && example.output && example.context && prompt.explanation[l],id);
      assert(example.rows.every(([x,y])=>x && Number.isFinite(sampleValue(y))),id);
      if(example.tex) renderToString(example.tex,{throwOnError:true,strict:'error'});
      else assert(chapter.outline[l].some(h=>h.id===example.source),id+' source heading');
      const markup=chapter[l];
      assert(markup.includes('ai-reading-solution') && !markup.includes('[!solution]') && !markup.includes('katex-error'),id);
      assert.equal(markup.includes('id="domain-starting-problem"'),id===prime,id+' domain anchor');
      const nodes = elements(parseFragment(markup));
      if (id === prime) {
        const tex = problems[location.domain.id as keyof typeof problems].tex;
        assert(nodes.some(el => el.tagName === 'annotation' && el.childNodes.some(c => 'value' in c && c.value === tex)),id+' foundation equation');
      } else {
        assert(markup.includes(prime+'/#domain-starting-problem'),id);
      }
      const solutions = nodes.filter(el => hasClass(el, 'ai-reading-solution'));
      assert(solutions.length >= 2 && solutions.every(el => el.tagName === 'details' &&
        !el.attrs.some(a => a.name === 'open') && el.childNodes.some(c => 'tagName' in c && c.tagName === 'summary')),id);
      assert(solutions.some(el => elements(el).some(child => hasClass(child, 'ai-table-figure'))),id+' workbook graph');
      const ids = new Set(nodes.flatMap(el => el.attrs.filter(a => a.name === 'id').map(a => a.value)));
      const path = chapter.story?.[l]?.readingPath;
      assert(path && path.deck.trim(), id + ' missing first-reading introduction');
      assert(!questions[l].has(path.deck), id + ' repeated first-reading question');
      questions[l].add(path.deck);
      assert.notEqual(path.undergrad, path.research, id + ' overlapping reading paths');
      for (const target of [path.undergrad, path.research]) assert(ids.has(target), id + ' missing reading path ' + target);
      const story = chapter.story![l]!;
      assert.equal(story.application, applications[location.domain.id as keyof typeof applications][l]);
      if (!pilots.includes(id)) {
        assert.equal(story.scene?.question, path.deck, id);
        assert(story.scene.answer.trim().length > 12 && story.scene.question.endsWith('?'), id);
      }
      const firstReading = path.deck + (story.scene?.answer ?? story.answer) + story.application;
      if (l === 'en') assert.doesNotMatch(firstReading, /[가-힣]/, id);
      else assert.match(firstReading, /[가-힣]/, id);
      for (const target of example.rowTargets ?? []) assert(ids.has(target), id + ' missing ' + target);
      const reference = problem.markdown.match(/\]\(#([^\n)]+)\)\s*$/);
      assert(reference && decodeURIComponent(reference[1]) === example.source, id+' workbook reference');
    }
    const koPath = chapter.story!.ko!.readingPath!, enPath = chapter.story!.en!.readingPath!;
    rows.push([
      rows.length, location.path.id, location.domain.id, id, unit.prerequisiteIds.join(' '),
      chapter.outline.ko[0].title, chapter.outline.en[0].title,
      cases.en.tex ? 'formula and plotted points' : 'matched manuscript column',
      cases.ko.output, cases.en.output, cases.en.rows.length, learningGuides[id].experiments.length, prompt.question.en,
      pilots.includes(id) ? 'dedicated experiment' : 'chapter data comparison',
      koPath.deck, enPath.deck, koPath.undergrad, enPath.undergrad, koPath.research, enPath.research,
      enProblem.kind, 'bilingual content, source links and arithmetic verified',
    ]);
  }
  assert.equal(done.size,learningUnits.length);
  const csvText=rows.map(r=>r.map(csv).join(',')).join('\n')+'\n';
  if(process.argv.includes('--write')) writeFileSync(reportPath,csvText);
  else assert.equal(readFileSync(reportPath,'utf8'),csvText,'Regenerate the reading coverage report with --write');
  console.log(order.length+' chapters, '+order.length*2+' manuscripts, '+Object.keys(problems).length+' domain starting problems', counts, {formulas, labels});
}
main().catch(error=>{console.error(error);process.exitCode=1;});
