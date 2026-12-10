import { proseNotation } from './learning-notation';
import { visit } from 'unist-util-visit';
import type { Element, ElementContent, Root } from 'hast';

const paragraph = (children: ElementContent[]): Element => ({type:'element',tagName:'p',properties:{},children});
function length(node: ElementContent): number {
  if (node.type === 'text') return node.value.length;
  return node.type === 'element' ? node.children.reduce((n,child)=>n+length(child),0) : 0;
}

// Keep authored emphasis, links, inline equations and code intact. Only break prose at a sentence boundary.
function splitParagraph(node: Element, ko: boolean): Element[] {
  const limit = ko ? 250 : 480;
  if (node.children.reduce((n,c)=>n+length(c),0) < limit) return [node];
  const groups: Element[] = [];
  let part: ElementContent[] = [], count = 0;
  const boundary = ko ? /(?<=[다요죠까][.?!])\s+/g : /(?<=[.!?])\s+(?=(?:The |This |If |For |In |When |Here |A |We |Instead|By |To |As |It |These |That |With ))/g;
  for (const child of node.children) {
    if (child.type !== 'text') { part.push(child); count += length(child); continue; }
    let start=0;
    for (const match of child.value.matchAll(boundary)) {
      const end=match.index!;
      if (count+end-start < limit*.55) continue;
      const text=child.value.slice(start,end);
      if(text) part.push({type:'text',value:text});
      if(part.length) groups.push(paragraph(part));
      part=[];count=0;start=end+match[0].length;
    }
    const rest=child.value.slice(start);
    if(rest) {part.push({type:'text',value:rest}); count+=rest.length;}
  }
  if(part.length) groups.push(paragraph(part));
  return groups.length>1 ? groups : [node];
}

export function prepareReadingProse(tree: Root, ko: boolean) {
  tree.children=tree.children.flatMap(node=>node.type==='element' && node.tagName==='p' ? splitParagraph(node,ko) : [node]);
  visit(tree,'element', node=>{
    if (node.tagName==='h3' && node.children[0]?.type==='text' && ['이 영역을 여는 문제','A starting problem for this domain'].includes(node.children[0].value)) node.properties.id='domain-starting-problem';
    if(node.tagName!=='blockquote')return;
    const first=node.children.find((c):c is Element=>c.type==='element' && c.tagName==='p');
    const lead=first?.children[0];
    if(lead?.type!=='text'||!lead.value.startsWith('[!solution]\n'))return;
    lead.value=lead.value.slice('[!solution]\n'.length);
    node.tagName='details';
    node.properties.className=['ai-reading-solution'];
    node.children.unshift({type:'element',tagName:'summary',properties:{},children:[{type:'text',value:ko?'풀이와 해석 보기':'Reveal the solution and interpretation'}]});
  });
}

export function formatReadingNotation(tree: Root) {
  function format(node: Element) {
    if (['a','code','pre','svg','math'].includes(node.tagName)) return;
    node.children = node.children.flatMap((child): ElementContent[] => {
      if(child.type==='element') { format(child); return [child]; }
      if(child.type!=='text' || !['p','strong','em','li','th','td'].includes(node.tagName)) return [child];
      return proseNotation(child.value).map(piece=>piece.math
        ? {type:'element',tagName:'code',properties:{className:['language-math','math-inline']},children:[{type:'text',value:piece.value}]}
        : {type:'text',value:piece.value});
    });
  }
  for(const node of tree.children) if(node.type==='element') format(node);
}
