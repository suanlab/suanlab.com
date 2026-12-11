'use client';

import type { ReactNode } from 'react';
import Link from 'next/link';
import { ArrowRight, BookOpen, ChevronRight, FlaskConical } from 'lucide-react';
import { bookPath, interactiveBook, type BookLocale, type LearningUnit } from '@/data/interactive-book';
import type { ChapterPreview, FirstReadingPath } from '@/lib/learning-content';
import type { WorkedCase } from '@/data/learning-worked-cases';
import { sampleTex, sampleValue } from '@/lib/learning-sample-values';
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

function SamplePlate({ example, language }: { example: WorkedCase; language: BookLocale }) {
  const caption = example[language];
  const points = example.points.slice(0, 2);
  const values = points.map(([,y]) => sampleValue(y));
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  const position = (value: number) => 100 * (value - low) / (high - low || 1);
  const zero = position(0);
  return <div className="ai-plate-samples">
    <p><LearningText text={caption.story} /></p>
    <table><thead><tr><th scope="col"><LearningText text={caption.input} /></th><th scope="col"><LearningText text={caption.output} /></th></tr></thead>
      <tbody>{points.map(([x, y], index) => {
        const end = position(values[index]);
        return <tr key={x}><td><LearningMath tex={sampleTex(x)} /></td><td>
          <div className="ai-plate-value"><span className="ai-chart-track" aria-hidden="true">
            <i className="ai-chart-zero" style={{ left: zero + '%' }} />
            <i className="ai-chart-bar" style={{ left: Math.min(zero, end) + '%', width: Math.abs(end - zero) + '%' }} />
          </span><LearningMath tex={sampleTex(y)} /></div>
        </td></tr>;
      })}</tbody>
    </table>
  </div>;
}

export function ChapterHeader({ unit, language, domain, preview, primer, workedCase, readingPath }: {
  unit: LearningUnit; language: BookLocale; domain?: string; preview?: ChapterPreview; primer?: LearningUnit; workedCase?: WorkedCase; readingPath?: FirstReadingPath;
}) {
  const ko = language === 'ko';
  const sample = preview?.kind !== 'image' ? workedCase : undefined;
  const source = sample ? { id: 'worked-example', title: ko ? '예제의 다른 값 비교하기' : 'Compare more values in the example' } : preview?.heading;
  const plate = source && <figure className="ai-chapter-plate">
    {sample ? <SamplePlate example={sample} language={language} /> : preview?.kind === 'image'
      /* The manuscript artwork is already sized and localized for static export. */
      /* eslint-disable-next-line @next/next/no-img-element */
      ? <img src={preview.src} alt={preview.alt} />
      : preview?.kind === 'equation' && <LearningMath tex={preview.tex} display label={ko ? '본문 수식 미리보기' : 'Equation from the chapter'} />}
    <figcaption><a href={'#' + encodeURIComponent(source.id)}>
      <span>{source.title}</span><ArrowRight size={16} aria-hidden="true" />
    </a></figcaption>
  </figure>;
  return <header className="ai-chapter-header">
    <div className="container ai-book-wrap">
      <nav className="ai-chapter-crumbs" aria-label={ko ? '현재 위치' : 'Breadcrumbs'}>
        <Link href="/book/interactive/">Interactive Book</Link><ChevronRight size={14} aria-hidden="true" />
        <Link href={bookPath}>{interactiveBook.title[language]}</Link>
      </nav>
      <div className="ai-chapter-spread">
        <div className="ai-chapter-title">
          {domain && <p className="ai-chapter-domain">{domain}</p>}
          <h1>{unit.title[language]}</h1>
          <p className="ai-chapter-deck"><LearningText text={readingPath?.deck ?? unit.subtitle[language]} /></p>
          <div className="ai-chapter-links">
            {readingPath ? <>
              <a href="#lesson-opening"><BookOpen size={17} aria-hidden="true" />{ko ? '처음 읽기' : 'Start here'}</a>
              <a href={'#' + encodeURIComponent(readingPath.undergrad)}>{ko ? '학부 심화' : 'Explore the mathematics'}</a>
              <a href={'#' + encodeURIComponent(readingPath.research)}>{ko ? '연구로 이어 읽기' : 'Go further into research'}</a>
            </> : <>
              <a href="#theory"><BookOpen size={17} aria-hidden="true" />{ko ? '본문 읽기' : 'Read the chapter'}</a>
              <a href="#experiment"><FlaskConical size={17} aria-hidden="true" />{ko ? '실험 열기' : 'Explore the lab'}</a>
              {primer && <Link className="ai-primer-link" href={bookPath + primer.id + '/#lesson-opening'}>{ko ? '쉬운 예제부터 읽기' : 'Start with a simpler example'}</Link>}
            </>}
          </div>
        </div>
        {readingPath && preview?.kind !== 'image' && plate ? <details className="ai-pilot-extra">
          <summary>{ko ? '심화 예제 미리 보기' : 'Preview a more advanced example'}</summary>
          {plate}
        </details> : plate}
      </div>
    </div>
  </header>;
}
