'use client';

import type { ReactNode } from 'react';
import type { BookLocale } from '@/data/interactive-book';
import type { OpeningIllustration } from '@/lib/learning-opening-illustration';
import type { LabReading } from '@/data/chapter-lab-readings';
import { LearningMath, LearningText } from './learning-math';

export function LabReadingOpening({ reading, language, children }: { reading: LabReading; language: BookLocale; children: ReactNode }) {
  const ko = language === 'ko';
  return <section id="visual-intuition" className="ai-lab-opening" aria-labelledby="ai-opening-question">
    <h2 id="ai-opening-question"><LearningText text={reading.question[language]} /></h2>
    <details className="ai-opening-calculation">
      <summary>{ko ? '내 예상과 손계산 비교하기' : 'Check your prediction by hand'}</summary>
      <LearningMath tex={reading.tex} display label={ko ? '손계산' : 'Worked calculation'} />
      <p><LearningText text={reading.explanation[language]} /></p>
    </details>
    {children}
  </section>;
}

export function ManuscriptPreview({ image }: { image?: OpeningIllustration }) {
  if (!image) return null;
  return <figure className="ai-opening-preview">
    {/* The site's static textbook drawings keep their original dimensions and localized description. */}
    {/* eslint-disable-next-line @next/next/no-img-element */}
    <img src={image.src} alt={image.alt} loading="lazy" />
    <figcaption>{image.alt}</figcaption>
  </figure>;
}
