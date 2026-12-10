import { learningGuides, type BookLocale, type LearningUnit, type LearningGuide } from '@/data/interactive-book';
import { domainUnits, learningLocation } from '@/data/learning-paths';
import domainProblems from '@/data/reading-domain-problems.json';
import { bookPath } from '@/data/interactive-book';

const promptCounts = new Map<string, number>();
for (const guide of Object.values(learningGuides)) {
  for (const exp of guide.experiments) promptCounts.set(exp.predict.en, 1 + (promptCounts.get(exp.predict.en) ?? 0));
}

export function transferFor(unit: LearningUnit) {
  const guide: LearningGuide = learningGuides[unit.id];
  const experiments = guide.experiments;
  // Prefer a different condition from the default, with a question specific to this lesson.
  const item = experiments.slice(1).reverse().find(exp => promptCounts.get(exp.predict.en) === 1);
  if (item) return { name: item.title, question: item.predict, explanation: item.explain };
  const check = unit.questions.at(-1)!;
  return { name: undefined, question: check.question, explanation: {
    ko: check.options[check.answer].ko + '. ' + check.explanation.ko,
    en: check.options[check.answer].en + '. ' + check.explanation.en,
  } };
}

// A marker at the start of a blockquote is rendered as a keyboard-accessible native disclosure.
export function readingTransfer(unit: LearningUnit, language: BookLocale, study: string) {
  const ko = language === 'ko';
  const location = learningLocation(unit.id)!;
  const domain = location.domain.id as keyof typeof domainProblems;
  const primer = domainUnits(domain)[0];
  const problem = domainProblems[domain];
  const trial = transferFor(unit);
  const title = ko ? '조건을 바꾸어 다시 풀기' : 'Try a different condition';
  const head = '## ' + title;
  const section = [head, ko ? '### 단원 실험으로 돌아가기' : '### Return to the chapter experiment', trial.name ? '**' + trial.name[language] + '**' : '', trial.question[language],
    '> [!solution]\n> ' + trial.explanation[language],
    ko ? '[단원 실험에서 확인하기](#experiment)' : '[Check in the chapter lab](#experiment)', study];
  if (unit.id === primer) {
    section.push('### ' + (ko ? '이 영역을 여는 문제' : 'A starting problem for this domain'), problem.question[language],
      '> [!solution]\n> $' + problem.tex + '$\n>\n> ' + problem.interpretation[language]);
  } else {
    section.push(ko ? '[이 영역의 기초 문제와 풀이](' + bookPath + primer + '/#domain-starting-problem)' :
      '[Revisit the domain’s starting problem](' + bookPath + primer + '/#domain-starting-problem)');
  }
  return section.filter(Boolean).join('\n\n');
}

export function openingPrediction(unit: LearningUnit, locale: BookLocale) {
  const guide = learningGuides[unit.id];
  const experiment = guide.experiments.find(item => promptCounts.get(item.predict.en) === 1);
  if (experiment) return {question:experiment.predict[locale], answer:experiment.explain[locale],
    setup:guide.intuition[locale], exampleTitle:experiment.title[locale]};
  const q = unit.questions[0];
  return {question:q.question[locale], setup:guide.intuition[locale],
    options:q.options.map(option=>option[locale]), answer:q.options[q.answer][locale]+'. '+q.explanation[locale]};
}
