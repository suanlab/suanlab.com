import type { Element, ElementContent, Root } from 'hast';
import { visit } from 'unist-util-visit';
import type { BookLocale } from '@/data/interactive-book';
import type { WorkedCase } from '@/data/learning-worked-cases';
import { sampleValue } from './learning-sample-values';

export interface ReadingCase {
  input: string;
  output: string;
  rows: [string, string][];
  source: string;
  context: string;
  rowTargets?: string[];
  tex?: string;
}

function label(node: ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type !== 'element') return '';
  const value = node.children.map(label).join('');
  return Array.isArray(node.properties.className) && node.properties.className.includes('math-inline') ? '$' + value + '$' : value;
}
function children(node: Element, name: string) {
  return node.children.filter((child): child is Element => child.type === 'element' && child.tagName === name);
}

// Read the same labelled series used for the chapter graph, before KaTeX expands its labels.
export function chapterTableCases(tree: Root): ReadingCase[] {
  let heading = '', title = '';
  let workbook = false;
  const cases: ReadingCase[] = [];
  let tableNumber = 0;
  visit(tree, 'element', (node,index,parent) => {
    if (node.tagName === 'h2') {
      heading = String(node.properties.id);
      title = label(node);
      if (title === '조건을 바꾸어 다시 풀기' || title === 'Try a different condition') workbook = true;
    }
    if (workbook || !heading || !(Array.isArray(node.properties.className) && node.properties.className.includes('ai-table-figure'))) return;
    const table = index !== undefined && parent?.children[index-1];
    if (!table || table.type !== 'element' || table.tagName !== 'table') return;
    tableNumber++;
    const rowTargets = children(children(table,'tbody')[0],'tr').map((row,i)=>{
      const id = String(row.properties.id ?? 'reading-source-'+tableNumber+'-row-'+(i+1));
      row.properties.id=id;
      return id;
    });
    const axis = children(node, 'p')[1];
    const input = axis.children.slice(1).map(label).join('');
    for (const column of children(node, 'details')) {
      const output = label(children(column, 'summary')[0]);
      const rows: [string,string][] = children(children(column, 'ul')[0], 'li').map(row =>
        [label(children(row, 'span')[0]), String(row.properties.dataValue)]);
      cases.push({ input, output, rows, context: title, source: heading, rowTargets });
    }
  });
  return cases;
}

function score(example: ReadingCase) {
  const distinct = new Set(example.rows.map(([,y]) => sampleValue(y))).size;
  const result = /loss|mean|variance|entropy|error|probability|residual|energy|norm|bound|distance|response|mass|speed|score|rank|count|accuracy|cost|force|gain|amplitude|purity/i.test(example.output);
  return (distinct > 1 ? 10 : 0) + (result ? 4 : 0) - (example.input.length + example.output.length) / 150;
}
export function chooseReadingCase(unit: string, worked: WorkedCase | undefined,
  tables: Record<BookLocale, ReadingCase[]>): Record<BookLocale, ReadingCase> {
  if (worked) {
    const {tex, points} = worked;
    function local(caption: WorkedCase['ko']): ReadingCase {
      return { input: caption.input, output: caption.output, context: caption.story, tex,
        source: 'worked-example', rows: points.map(([x,y])=>[x,y]) };
    }
    return {ko:local(worked.ko), en:local(worked.en)};
  }
  const signature = (c: ReadingCase) => c.rows.map(([,y])=>sampleValue(y)).join('|');
  // Prefer the same table/column position when several unrelated columns contain identical numbers.
  for (const { item: en, index } of tables.en.map((item,index)=>({item,index})).sort((a,b)=>score(b.item)-score(a.item))) {
    const same = (c: ReadingCase) => signature(c) === signature(en);
    const ko = tables.ko[index] && same(tables.ko[index]) ? tables.ko[index] : tables.ko.find(same);
    if (ko) return {ko, en};
  }
  throw new Error('No matching bilingual worked example for ' + unit);
}
