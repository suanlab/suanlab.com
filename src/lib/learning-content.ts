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

export interface LearningHeading { id: string; title: string; }
interface OpeningStory { question: string; answer: string }
export interface LearningContent {
  ko: string;
  en: string;
  outline: { ko: LearningHeading[]; en: LearningHeading[] };
  story?: Partial<Record<'ko' | 'en', OpeningStory>>;
}

// In the chapter reader a leading two-paragraph quotation is the opening question and answer.
function prepareReader(tree: Root): OpeningStory | undefined {
  const first = tree.children[0];
  let story: OpeningStory | undefined;
  if (first?.type === 'element' && first.tagName === 'blockquote') {
    const paragraphs = first.children.filter((n): n is Element => n.type === 'element');
    const lines = paragraphs.map(p => {
      const child = p.children[0];
      return p.tagName === 'p' && p.children.length === 1 && child.type === 'text' ? child.value : undefined;
    });
    const [question, answer] = lines;
    if (lines.length === 2 && question && answer) {
      story = { question, answer };
      tree.children.shift();
    }
  }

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
  return story;
}

export async function getLearningContent(unitId: string, layout: 'manuscript' | 'reader' = 'manuscript'): Promise<LearningContent> {
  if (!/^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$/.test(unitId)) throw new Error('Invalid learning unit ID');
  const render = async (locale: 'ko' | 'en') => {
    const source = await fs.readFile(path.join(process.cwd(), 'content/learning/physics-math-for-ai', `${unitId}.${locale}.md`), 'utf8');
    const outline: LearningHeading[] = [];
    let story: OpeningStory | undefined;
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
        if (layout === 'reader') story = prepareReader(tree);
      }).use(rehypeStringify).process(source);
    if (file.messages.length) throw new Error(`Invalid math in ${unitId}.${locale}: ${file.messages[0].reason}`);
    return { html: String(file), outline, story };
  };
  const [ko, en] = await Promise.all([render('ko'), render('en')]);
  const content: LearningContent = { ko: ko.html, en: en.html, outline: { ko: ko.outline, en: en.outline } };
  if (ko.story || en.story) content.story = { ko: ko.story, en: en.story };
  return content;
}
