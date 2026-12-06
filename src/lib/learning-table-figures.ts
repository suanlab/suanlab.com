import type { Element, ElementContent, Root, Text } from 'hast';
import { visit } from 'unist-util-visit';

const text = (value: string): Text => ({ type: 'text', value });
const el = (tagName: string, children: ElementContent[], properties: Element['properties'] = {}): Element =>
  ({ type: 'element', tagName, properties, children });
const children = (node: Element, tag: string) =>
  node.children.filter((child): child is Element => child.type === 'element' && child.tagName === tag);

function cellText(node: ElementContent): string {
  if (node.type === 'text') return node.value;
  if (node.type !== 'element') return '';
  return node.children.map(cellText).join('');
}

export function scalarValue(source: string): number | undefined {
  const value = source.trim().replaceAll('−', '-');
  const match = /^([+-]?\d+(?:\.\d+)?)(?:\/(\d+))?$/.exec(value);
  if (!match || match[1].replace(/[^0-9]/g, '').length > 15 || (match[2]?.length ?? 0) > 15) return;
  const n = Number(match[1]) / Number(match[2] ?? 1);
  return Number.isFinite(n) ? n : undefined;
}

// Inline wording and math are already trusted manuscript nodes. Exclude links,
// identifiers, footnotes, and other interactive elements from chart labels.
function safeLabel(node: ElementContent): boolean {
  if (node.type === 'text') return true;
  return node.type === 'element' && ['code', 'em', 'strong', 'span', 'sub', 'sup', 'del'].includes(node.tagName)
    && !node.properties.id && node.children.every(safeLabel);
}

function figureFor(table: Element, ko: boolean) {
  const header = children(table, 'thead')[0];
  const body = children(table, 'tbody')[0];
  if (!header || !body) return;
  const [headerRow] = children(header, 'tr');
  if (!headerRow) return;
  const columns = children(headerRow, 'th');
  const rows = children(body, 'tr').map(row => children(row, 'td'));
  if (!columns.length || !columns[0].children.every(safeLabel)) return;
  if (rows.length < 2 || rows.length > 20 || rows.some(row => row.length !== columns.length)) return;
  const labels = rows.map(row => cellText(row[0]).trim());
  if (labels.some(label => !label) || !rows.every(row => row[0].children.every(safeLabel)) || new Set(labels).size !== rows.length) return;
  const groups: Element[] = [];
  for (let column = 1; column < columns.length; column++) {
    const heading = columns[column];
    if (!cellText(heading).trim() || !heading.children.every(safeLabel)) continue;
    const values = rows.map(row => scalarValue(cellText(row[column])));
    if (!values.every((n): n is number => n !== undefined)) continue;
    const low = Math.min(0, ...values), high = Math.max(0, ...values);
    const span = high - low || 1;
    const origin = 100 * -low / span;
    const bars = rows.map((row, i) => {
      const end = 100 * (values[i] - low) / span;
      const raw = cellText(row[column]).trim().replaceAll('−', '-');
      const [num, den] = raw.split('/');
      const tex = den ? `\\frac{${num}}{${den}}` : num;
      return el('li', [
        el('span', structuredClone(row[0].children)),
        el('span', [
          el('i', [], { className: ['ai-chart-zero'], style: `left:${origin}%` }),
          el('i', [], { className: ['ai-chart-bar'], style: `left:${Math.min(origin, end)}%;width:${Math.abs(end-origin)}%;transform-origin:${end < origin ? 'right' : 'left'}` }),
        ], { className: ['ai-chart-track'], ariaHidden: 'true' }),
        el('code', [text(tex)], { className: ['language-math', 'math-inline'] }),
      ], { dataValue: raw });
    });
    groups.push(el('details', [el('summary', structuredClone(heading.children)), el('ul', bars),
      el('button', [text(ko ? '두 행을 선택해 차이 보기' : 'Compare a pair of rows')], { type: 'button', className: ['ai-compare-button'], ariaHasPopup: 'dialog' }),
    ], { open: !groups.length }));
  }
  if (!groups.length) return;
  return el('details', [
    el('summary', [text(ko ? '이 표를 그래프로 비교하기' : 'Compare this table as a graph')]),
    el('p', [text(ko ? '열을 펼쳐 같은 양을 행별로 비교하세요. 세로선은 0이고 막대 길이는 값의 크기입니다. 눈금은 열마다 다릅니다.' : 'Open a column to compare the same quantity across rows. Each bar extends from zero. Each column has its own scale.')]),
    el('p', [text(ko ? '행의 기준 · ' : 'Rows grouped by · '), ...structuredClone(columns[0].children)]),
    ...groups,
  ], { className: ['ai-table-figure'] });
}

export function addTableFigures(tree: Root, ko: boolean) {
  visit(tree, 'element', (node, index, parent) => {
    if (node.tagName !== 'table' || !parent || index === undefined) return;
    const figure = figureFor(node, ko);
    if (figure) parent.children.splice(index + 1, 0, figure);
  });
}
