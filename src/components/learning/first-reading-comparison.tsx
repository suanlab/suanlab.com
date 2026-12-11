'use client';

import { useState } from 'react';
import type { FirstReadingScene } from '@/lib/learning-content';
import type { ReadingCase } from '@/lib/learning-reading-case';
import { differenceTex, sampleTex, sampleValue } from '@/lib/learning-sample-values';
import { LearningMath, LearningText } from './learning-math';

function CaseLabel({ value }: { value: string }) {
  return /^[+-]?(?:\d*\.)?\d+(?:\/\d+)?$/.test(value)
    ? <LearningMath tex={sampleTex(value)} /> : <LearningText text={value} />;
}

export function FirstReadingComparison({ scene, example, quantity, ko }: { scene: FirstReadingScene; example: ReadingCase; quantity: string; ko: boolean }) {
  const [index, setIndex] = useState(1);
  const [guess, setGuess] = useState<number | null>(null);
  const [base, baseValue] = example.rows[0];
  const [next, nextValue] = example.rows[index];
  const values = example.rows.map(row => sampleValue(row[1]));
  const probability = /probability|fraction/i.test(quantity) && !/current|velocity|derivative/i.test(quantity)
    && values.every(v => v >= 0 && v <= 1);
  const counters = /^(passing trials|count H|stored coefficients|matrix count|particle count|classical bits)$/i.test(quantity)
    && values.every(v => Number.isInteger(v) && v >= 0 && v <= 24);
  const lo = probability || counters ? 0 : Math.min(...values);
  const hi = probability ? 1 : Math.max(...values);
  const span = hi - lo;
  const position = (v: number) => span ? (v - lo) / span : 0.5;
  const direction = Math.sign(values[index] - values[0]);
  const directions = ko ? ['작아진다', '같다', '커진다'] : ['Lower', 'The same', 'Higher'];
  const result = ko ? ['값이 작아졌습니다.', '두 값이 같습니다.', '값이 커졌습니다.'] : ['The value decreased.', 'The values are equal.', 'The value increased.'];
  return <section className="ai-investigation ai-first-comparison" aria-labelledby="first-comparison-title">
    <details className="ai-reading-solution"><summary><LearningText text={scene.question} /></summary><p><LearningText text={scene.answer} /></p></details>
    <h2 id="first-comparison-title">{ko ? '두 조건에서 숫자가 어떻게 달라질까요?' : 'What changes between two cases?'}</h2>
    <p><LearningText text={example.context} /></p>
    <p>{ko ? '먼저 기준을 읽어 보세요. ' : 'Start with the reference. '}<LearningText text={example.input} />{' · '}<CaseLabel value={base} />{' → '}<LearningText text={example.output} />{' · '}<LearningMath tex={sampleTex(baseValue)} /></p>
    {example.rows.length > 2 && <fieldset><legend>{ko ? '비교할 조건 고르기 · ' : 'Choose a comparison · '}<LearningText text={example.input} /></legend>
      <div className="ai-investigation-actions">{example.rows.slice(1).map(([value], i) => <button key={i} type="button"
        aria-label={(ko ? '비교할 조건 ' : 'Comparison case ') + value.replaceAll('$', '')} aria-pressed={index === i + 1}
        onClick={() => { setIndex(i + 1); setGuess(null); }}><CaseLabel value={value} /></button>)}</div>
    </fieldset>}
    <p>{ko ? '이번 조건 · ' : 'Selected case · '}<LearningText text={example.input} />{' · '}<CaseLabel value={next} /></p>
    <fieldset><legend><LearningText text={example.output} />{' · '}{ko ? '기준과 비교해 예상해 보세요.' : 'Predict how it compares with the reference.'}</legend>
      <div className="ai-investigation-actions">{directions.map((label, i) => <button type="button" key={i} aria-pressed={guess === i - 1} onClick={() => setGuess(i - 1)}>{label}</button>)}</div>
    </fieldset>
    <figure className="ai-compare-plot" data-view={counters ? 'count' : probability ? 'share' : 'position'}>
      <figcaption><LearningText text={example.output} />{' · '}{counters ? (ko ? '채운 칸 하나가 한 개입니다.' : 'Each filled tile counts as one.')
        : probability ? (ko ? '막대 전체가 1입니다. 채운 길이는 전체에서 차지하는 몫입니다.' : 'The full strip is one. Its filled length shows the share of the whole.')
        : (ko ? '두 줄은 같은 눈금입니다. 오른쪽일수록 큰 값입니다.' : 'Both rows use the same scale. Larger values lie farther right.')}</figcaption>
      {[0, index].map((row, i) => <div className="ai-compare-row" key={i}>
        <span>{i === 0 ? (ko ? '기준' : 'Reference') : (ko ? '선택' : 'Selected')}</span>
        {counters ? <span aria-hidden="true" className="ai-count-strip">{Array.from({length: Math.max(1, hi)}, (_, tile) => <i key={tile} data-filled={(i === 0 || guess !== null) && tile < values[row]} />)}</span>
          : probability ? <span aria-hidden="true" className="ai-share-strip"><i style={{ width: ((i === 0 || guess !== null) ? 100 * values[row] : 0) + '%' }} /></span>
          : <span aria-hidden="true" className="ai-compare-line"><i data-reference={i === 0}
            style={{ opacity: i === 0 || guess !== null ? 1 : 0, left: 100 * position(i === 0 || guess === null ? values[0] : values[row]) + '%' }} /></span>}
        <span>{i === 0 || guess !== null ? <LearningMath tex={sampleTex(example.rows[row][1])} /> : '?'}</span>
      </div>)}
    </figure>
    <p aria-live="polite">{guess !== null && <>{guess === direction ? (ko ? '예상과 같습니다. ' : 'Your prediction matches. ') : (ko ? '그림에서 두 값을 비교해 보세요. ' : 'Compare the two values in the figure. ')}{result[direction + 1]}<span className="sr-only">{(ko ? ' 선택한 값 ' : ' Selected value ')+ nextValue}</span></>}</p>
    <details key={index} className="ai-reading-solution"><summary>{ko ? '숫자로 확인하기' : 'Check with the numbers'}</summary>
      <p>{ko ? '선택한 값에서 기준값을 빼면 변화량입니다.' : 'Subtract the reference from the selected value to find the change.'}</p>
      <LearningMath tex={sampleTex(nextValue) + '-\\left(' + sampleTex(baseValue) + '\\right)=' + differenceTex(nextValue, baseValue)} display label={ko ? '변화량 계산' : 'Change calculation'} />
      <a href={'#' + encodeURIComponent(example.rowTargets?.[index] ?? example.source)}>{ko ? '본문에서 이 값 찾기' : 'Find this value in the chapter'}</a>
    </details>
  </section>;
}
