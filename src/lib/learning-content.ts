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
import { chapterTableCases, chooseReadingCase, type ReadingCase } from './learning-reading-case';
import { workbookProblem } from './learning-workbooks';
import { openingPrediction, readingTransfer } from './learning-reading-transfer';
import { formatReadingNotation, prepareReadingProse } from './learning-reading-prose';
import { unitById } from '@/data/learning-paths';
import type { LearningUnitId } from '@/data/interactive-book';
import { workedCaseFor } from '@/data/learning-worked-cases';
import firstReadings from '@/data/chapter-first-readings.json';

export interface LearningHeading { id: string; title: string; }
export type ChapterPreview =
  | { kind: 'image'; src: string; alt: string; heading: LearningHeading }
  | { kind: 'equation'; tex: string; heading: LearningHeading };
interface OpeningStory { question: string; answer: string; setup?: string; exampleTitle?: string; options?: string[] }
interface FirstReading extends OpeningStory { heading?: string; example?: string }
const byUnit: Record<string, Record<'ko' | 'en', FirstReading> | undefined> = firstReadings;
export interface LearningContent {
  ko: string;
  en: string;
  outline: { ko: LearningHeading[]; en: LearningHeading[] };
  preview?: Partial<Record<'ko' | 'en', ChapterPreview>>;
  readingCase?: Record<'ko' | 'en', ReadingCase>;
  story?: Partial<Record<'ko' | 'en', OpeningStory>>;
}

function layoutReaderSections(tree: Root) {
  const original = tree.children;
  tree.children = [];
  let section: Element | undefined;
  for (const node of original) {
    if (node.type === 'element' && node.tagName === 'h2') {
      const summary: Element = { type: 'element', tagName: 'summary', properties: {}, children: [node] };
      section = { type: 'element', tagName: 'details', properties: { className: ['ai-reading-section'], open: true }, children: [summary] };
      tree.children.push(section);
    } else if (section && node.type !== 'doctype') {
      const image = node.type === 'element' && node.tagName === 'p' && node.children.length === 1 && node.children[0];
      if (image && image.type === 'element' && image.tagName === 'img' && typeof image.properties.alt === 'string' && image.properties.alt) {
        section.children.push({ type: 'element', tagName: 'figure', properties: { className: ['ai-manuscript-figure'] }, children: [
          image, { type: 'element', tagName: 'figcaption', properties: { ariaHidden: 'true' }, children: [{ type: 'text', value: image.properties.alt }] },
        ] });
      } else {
        section.children.push(node);
      }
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
    let preview: ChapterPreview | undefined;
    let tables: ReadingCase[] = [];
    const entry = layout === 'reader' ? byUnit[unitId]?.[locale] : undefined;
    const main = entry?.heading && entry.example ? `## ${entry.heading}\n\n${entry.example}\n\n${source}` : source;
    const unit = unitById.get(unitId as LearningUnitId);
    const chapter = layout === 'reader' && unit ? main + '\n\n' + readingTransfer(unit, locale, (await workbookProblem(unit.id, locale)).markdown) : main;
    const file = await unified().use(remarkParse).use(remarkGfm).use(remarkMath).use(remarkRehype)
      .use(rehypeSlug).use(() => (tree: Root) => {
        if (layout === 'reader') prepareReadingProse(tree, locale === 'ko');
        addTableFigures(tree, locale === 'ko');
        if (layout === 'reader' && !workedCaseFor(unitId)) tables = chapterTableCases(tree);
        if (layout === 'reader') formatReadingNotation(tree);
      }).use(rehypeKatex, { strict: 'error' })
      .use(() => (tree: Root) => {
        let equation = 0; let table = 0;
        visit(tree, 'element', node => {
          if (node.tagName === 'h2' && typeof node.properties.id === 'string') {
            const parts: string[] = []; visit(node, 'text', text => { parts.push(text.value); });
            outline.push({ id: node.properties.id, title: parts.join('') });
          }
          const heading = outline.at(-1);
          if (layout === 'reader' && heading && preview?.kind !== 'image' && node.tagName === 'img') {
            const { src, alt } = node.properties;
            if (typeof src === 'string' && typeof alt === 'string' && alt) preview = { kind: 'image', src, alt, heading };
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
            if (layout === 'reader' && heading && (!preview || (preview.kind === 'equation' && preview.tex.length > 48))) {
              visit(node, 'element', element => {
                const source = element.children[0];
                if (element.tagName !== 'annotation' || source?.type !== 'text') return;
                const tex = source.value.trim();
                if (tex && tex.length <= (preview ? 48 : 90) && !tex.includes('\\begin')) preview = { kind: 'equation', tex, heading };
              });
            }
            node.properties.tabIndex = 0; node.properties.role = 'region';
            node.properties.ariaLabel = locale === 'ko' ? `수식 ${++equation}. 필요하면 좌우 화살표로 스크롤하세요.` : `Equation ${++equation}. Use arrow keys to scroll if needed.`;
          }
        });
        if (layout === 'reader') layoutReaderSections(tree);
      }).use(rehypeStringify).process(chapter);
    if (file.messages.length) throw new Error(`Invalid math in ${unitId}.${locale}: ${file.messages[0].reason}`);
    return { html: String(file), outline, preview, tables, story: entry ? { question: entry.question, answer: entry.answer } :
      layout === 'reader' && unit ? openingPrediction(unit, locale) : undefined };
  };
  const [ko, en] = await Promise.all([render('ko'), render('en')]);
  const content: LearningContent = { ko: ko.html, en: en.html, outline: { ko: ko.outline, en: en.outline } };
  if (layout === 'reader') {
    content.preview = { ko: ko.preview, en: en.preview };
    content.readingCase = chooseReadingCase(unitId, workedCaseFor(unitId), {ko:ko.tables, en:en.tables});
  }
  if (ko.story || en.story) content.story = { ko: ko.story, en: en.story };
  return content;
}
