'use client';

import { useEffect, useId, useRef, useState } from 'react';
import { domainExample } from '@/data/domain-visual-examples';
import { learningGuides, type BookLocale, type LearningUnitId } from '@/data/interactive-book';
import { learningLocation } from '@/data/learning-paths';
import { LearningMath, LearningText } from './learning-math';

export default function DomainVisualExample({ unitId, language }: { unitId: LearningUnitId; language: BookLocale }) {
  const location = learningLocation(unitId);
  const example = location && domainExample(location.domain.id);
  const [index, setIndex] = useState(0);
  const [activity, setActivity] = useState(0);
  const [showExplanation, setShowExplanation] = useState(false);
  const [playing, setPlaying] = useState(false);
  const section = useRef<HTMLElement>(null);
  const heading = useId();
  const count = example?.points.length ?? 0;
  const ko = language === 'ko';
  useEffect(() => {
    if (!playing || index + 1 >= count) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setIndex(i => Math.min(count - 1, i + 1)), 1500);
    return () => window.clearTimeout(timer);
  }, [playing, index, count]);
  useEffect(() => {
    const media = window.matchMedia('(prefers-reduced-motion: reduce)');
    const stopIfReduced = () => { if (media.matches) setPlaying(false); };
    media.addEventListener('change', stopIfReduced);
    const stopWhenHidden = () => { if (document.hidden) setPlaying(false); };
    const observer = new IntersectionObserver(entries => {
      if (!entries[0].isIntersecting) setPlaying(false);
    });
    if (section.current) observer.observe(section.current);
    document.addEventListener('visibilitychange', stopWhenHidden);
    return () => {
      media.removeEventListener('change', stopIfReduced);
      observer.disconnect();
      document.removeEventListener('visibilitychange', stopWhenHidden);
    };
  }, []);
  if (!example || !location) return null;

  const { points } = example;
  const current = points[index];
  const first = points[0].x, last = points[count - 1].x;
  const low = Math.min(0, ...points.map(p => p.y));
  const high = Math.max(0, ...points.map(p => p.y));
  const px = (x: number) => 52 + 300 * (x - first) / (last - first);
  const py = (y: number) => 144 - 104 * (y - low) / (high - low || 1);
  const axis = py(0);
  const stagger = points.some((p, i) => i > 0 && px(p.x) - px(points[i - 1].x) < 65);
  const choose = (next: number) => { setPlaying(false); setIndex(next); };
  const experiments = learningGuides[unitId].experiments;
  const experiment = experiments[activity];

  return <section className="ai-domain-example" id="visual-example" ref={section} aria-labelledby={heading} data-example-domain={location.domain.id}>
    <p className="ai-small">{location.domain.title[language]} · {ko ? '영역 기초 예제' : 'Domain warm-up'}</p>
    <h2 id={heading}>{example.question[language]}</h2>
    <div className="ai-domain-grid">
      <figure>
        <figcaption>{example.output[language]}</figcaption>
        <svg viewBox={stagger ? "0 0 400 200" : "0 0 400 180"} role="img" aria-label={points.slice(0, index + 1).map(p => `${example.input[language]} ${p.x}, ${example.output[language]} ${p.y}`).join('. ')}>
          <path d={`M38 20V148 M38 ${axis}H374`} fill="none" stroke="var(--learning-neutral)"/>
          <text x="29" y={axis + 4} textAnchor="end">0</text>
          {points.map((p, i) => <g key={p.x}>
            <text x={px(p.x)} y={stagger && i % 2 ? 191 : 170} textAnchor="middle">{p.x}</text>
            {i <= index && <g className={i === index ? 'ai-sample-current' : 'ai-sample-past'}>
              <line className="ai-sample-stick" style={{ transformOrigin: `0px ${axis}px` }}
                x1={px(p.x)} x2={px(p.x)} y1={axis} y2={py(p.y)} strokeWidth="6"/>
              <circle cx={px(p.x)} cy={py(p.y)} r={i === index ? 5 : 3}/>
              <text x={px(p.x)} y={py(p.y) + (p.y < 0 ? 14 : -10)} textAnchor="middle">{p.y}</text>
            </g>}
          </g>)}
        </svg>
        <figcaption>{example.input[language]} →</figcaption>
      </figure>
      <div className="ai-example-work">
        <p>{ko ? '입력값을 하나씩 골라 결과를 비교하세요.' : 'Select each input to compare the results.'}</p>
        <div role="group" aria-label={example.input[language]} className="ai-example-controls">
          {points.map((p, i) => <button type="button" key={p.x} aria-pressed={index === i} onClick={() => choose(i)}>{p.x}</button>)}
          <button className="ai-example-play" type="button" onClick={() => {
            if (index === count - 1) setIndex(0);
            setPlaying(!playing);
          }}>{playing ? (ko ? '일시 정지' : 'Pause') : (ko ? '순서대로 재생' : 'Play in order')}</button>
        </div>
        <p aria-live="polite">{example.input[language]} <strong>{current.x}</strong> → {example.output[language]} <strong>{current.y}</strong></p>
        <LearningMath display tex={example.tex} label={ko ? '그래프의 계산식' : 'Calculation behind the graph'}/>
        <p>{example.takeaway[language]}</p>
      </div>
    </div>
    {experiment && <details className="ai-example-bridge">
      <summary>{ko ? '이 단원의 실험으로 이어가기' : 'Apply this reading to the lesson experiment'}</summary>
      <label>{ko ? '비교할 예제' : 'Example to try'}
        <select value={activity} onChange={event => { setActivity(Number(event.target.value)); setShowExplanation(false); }}>
          {experiments.map((entry, i) => <option key={i} value={i}>{entry.title[language]}</option>)}
        </select>
      </label>
      <h3>{ko ? '무엇이 달라질까요?' : 'What do you expect to change?'}</h3>
      <p><LearningText text={experiment.predict[language]}/></p>
      <h3>{ko ? '바꿔 볼 조건' : 'What to change'}</h3>
      <p><LearningText text={experiment.action[language]}/></p>
      <a href="#experiment">{ko ? '실험 열기' : 'Open the experiment'} →</a>
      <button type="button" aria-expanded={showExplanation} onClick={() => setShowExplanation(!showExplanation)}>
        {showExplanation ? (ko ? '풀이 접기' : 'Hide explanation') : (ko ? '예측과 풀이 비교' : 'Compare your prediction')}
      </button>
      {showExplanation && <p><LearningText text={experiment.explain[language]}/></p>}
    </details>}
  </section>;
}
