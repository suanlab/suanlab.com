import fs from 'node:fs/promises';
import path from 'node:path';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeSlug from 'rehype-slug';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';
import { addTableFigures } from './learning-table-figures';
import { visit } from 'unist-util-visit';
import type { Element, Root } from 'hast';
import firstReadings from '@/data/chapter-first-readings.json';

export interface LearningHeading { id: string; title: string; }
interface OpeningStory { question: string; answer: string }
interface FirstReading extends OpeningStory { heading?: string; example?: string }
const byUnit: Record<string, Record<'ko' | 'en', FirstReading> | undefined> = firstReadings;
export interface LearningContent {
  ko: string;
  en: string;
  outline: { ko: LearningHeading[]; en: LearningHeading[] };
  story?: Partial<Record<'ko' | 'en', OpeningStory>>;
}

function foldReaderSections(tree: Root) {
  const original = tree.children;
  tree.children = [];
  let section: Element | undefined;
  for (const node of original) {
    if (node.type === 'element' && node.tagName === 'h2') {
      const summary: Element = { type: 'element', tagName: 'summary', properties: {}, children: [node] };
      const open = !section;
      section = { type: 'element', tagName: 'details', properties: { className: ['ai-reading-section'], open }, children: [summary] };
      tree.children.push(section);
    } else if (section && node.type !== 'doctype') {
      section.children.push(node);
    } else {
      tree.children.push(node);
    }
  }
}

export async function getLearningContent(unitId: string, layout: 'manuscript' | 'reader' = 'manuscript'): Promise<LearningContent> {
  if (!/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(unitId)) throw new Error('Invalid learning unit ID');
  const render = async (locale: 'ko' | 'en') => {
    const source = await fs.readFile(path.join(process.cwd(), 'content/learning/physics-math-for-ai', `${unitId}.${locale}.md`), 'utf8');
    const outline: LearningHeading[] = [];
    const entry = layout === 'reader' ? byUnit[unitId]?.[locale] : undefined;
    const chapter = entry?.heading && entry.example ? `## ${entry.heading}\n\n${entry.example}\n\n${source}` : source;
    const file = await unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkRehype)
      .use(rehypeSlug).use(() => (tree: Root) => addTableFigures(tree, locale === 'ko')).use(rehypeKatex, { strict: 'error' })
      .use(() => (tree: Root) => {
        let equation = 0; let table = 0;
        visit(tree, 'element', node => {
          if (node.tagName === 'h2' && typeof node.properties.id === 'string') {
            const parts: string[] = []; visit(node, 'text', text => { parts.push(text.value); });
            outline.push({ id: node.properties.id, title: parts.join('') });
          }
          if (node.tagName === 'pre') {
            node.properties.tabIndex = 0;
            node.properties.role = 'region';
            node.properties.ariaLabel = locale === 'ko' ? '코드 예제. 필요하면 좌우 화살표로 스크롤하세요.' : 'Code example. Use arrow keys to scroll if needed.';
          }
          if (node.tagName === 'table') {
            node.properties.tabIndex = 0;
            node.properties.ariaLabel = locale === 'ko' ? `표 ${++table}. 필요하면 좌우 화살표로 스크롤하세요.` : `Table ${++table}. Use arrow keys to scroll if needed.`;
            if (unitId === 'real-time-phase-and-classical-limit' && table === 3) node.properties.className = ['ai-path-integral-comparison'];
          }
          if (Array.isArray(node.properties.className) && node.properties.className.includes('katex-display')) {
            node.properties.tabIndex = 0; node.properties.role = 'region';
            node.properties.ariaLabel = locale === 'ko' ? `수식 ${++equation}. 필요하면 좌우 화살표로 스크롤하세요.` : `Equation ${++equation}. Use arrow keys to scroll if needed.`;
          }
        });
        if (layout === 'reader') foldReaderSections(tree);
      }).use(rehypeStringify).process(chapter);
    if (file.messages.length) throw new Error(`Invalid math in ${unitId}.${locale}: ${file.messages[0].reason}`);
    return { html: String(file), outline, story: entry && { question: entry.question, answer: entry.answer } };
  };
  const [ko, en] = await Promise.all([render('ko'), render('en')]);
  const content: LearningContent = { ko: ko.html, en: en.html, outline: { ko: ko.outline, en: en.outline } };
  if (ko.story || en.story) content.story = { ko: ko.story, en: en.story };
  return content;
}
