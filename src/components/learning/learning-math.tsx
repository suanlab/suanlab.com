'use client';
import { memo, useMemo } from 'react';
import { lessonFormulaTex, proseNotation } from '@/lib/learning-notation';
import guideLabels from '@/data/learning-guide-labels.ko.json';
import { renderToString } from 'katex';
export const LearningMath = memo(function LearningMath({ tex, display = false, label }: { tex: string; display?: boolean; label?: string }) {
  const html = useMemo(() => renderToString(tex, { displayMode: display, throwOnError: true, strict: 'error', trust: false, output: 'htmlAndMathml' }), [tex, display]);
  return display ? <div className="ai-learning-math ai-learning-math-block" tabIndex={0} role="region" aria-label={label ?? 'Equation'} dangerouslySetInnerHTML={{ __html: html }} /> : <span className="ai-learning-math" dangerouslySetInnerHTML={{ __html: html }} />;
});
export function GuideFormula({ value, language }: { value: string; language: 'ko' | 'en' }) {
  const tex = useMemo(() => lessonFormulaTex(value), [value]);
  return tex ? <LearningMath tex={tex} /> : <LearningText text={language === 'ko' ? (guideLabels as Record<string, string>)[value] ?? value : value} />;
}
export function LearningText({ text }: { text: string }) {
  return <>{text.split(/(\$[^$\n]+\$)/g).map((part, i) => part.startsWith('$') && part.endsWith('$') ? <LearningMath key={i} tex={part.slice(1, -1)} /> : proseNotation(part).map((piece,j) => piece.math ? <LearningMath key={i+'-'+j} tex={piece.value} /> : piece.value))}</>;
}
