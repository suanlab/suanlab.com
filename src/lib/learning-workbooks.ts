import fs from 'node:fs/promises';
import path from 'node:path';
import { learningLocation } from '@/data/learning-paths';
import type { BookLocale, LearningUnitId } from '@/data/interactive-book';

export interface WorkbookProblem {
  kind: 'holdout' | 'sign';
  rows: number[];
  markdown: string;
}
const cache = new Map<string, Promise<Map<string, WorkbookProblem>>>();

async function loadWorkbook(file: string) {
  const text = await fs.readFile(file,'utf8');
  const sections = text.split(/^<!-- unit: ([a-z0-9-]+) -->\r?$/m);
  const problems = new Map<string, WorkbookProblem>();
  for (let i=1;i<sections.length;i+=2) {
    const id = sections[i], section = sections[i+1].trim();
    const header = /^<!-- (holdout|sign) ([0-9]+(?:,[0-9]+)+) -->\s+/.exec(section);
    if (!header || problems.has(id)) throw new Error('Invalid workbook entry: '+id);
    problems.set(id, {kind:header[1] as WorkbookProblem['kind'], rows:header[2].split(',').map(Number), markdown:section.slice(header[0].length)});
  }
  return problems;
}

export async function workbookProblem(unit: LearningUnitId, language: BookLocale) {
  const location = learningLocation(unit)!;
  const file = path.join(process.cwd(),'content/learning/reading-practice',location.path.id+'.'+language+'.md');
  let book=cache.get(file);
  if(!book){
    book=loadWorkbook(file);
    if(process.env.NODE_ENV !== 'development') cache.set(file,book);
  }
  const problem=(await book).get(unit);
  if(!problem) throw new Error('Missing '+language+' workbook problem for '+unit);
  return problem;
}
