'use client';

import { useState } from 'react';
import type { ReadingCase } from '@/lib/learning-reading-case';
import { sameSampleValue, sampleTex, sampleValue } from '@/lib/learning-sample-values';
import { LearningMath, LearningText } from './learning-math';

function Value({ text }: { text: string }) {
  return /^[+-]?\d+(?:\.\d+)?(?:\/\d+)?$/.test(text) ? <LearningMath tex={sampleTex(text)} /> : <LearningText text={text} />;
}

export function ReadingPrediction({ example, ko }: { example: ReadingCase; ko: boolean }) {
  const [index, setIndex] = useState(1);
  const [guess, setGuess] = useState('');
  const [feedback, setFeedback] = useState<'match' | 'different' | 'invalid' | null>(null);
  const [key, value] = example.rows[index];
  const source = example.rowTargets?.[index] ?? example.source;
  const [first, initial] = example.rows[0];
  const options = [...new Set([1, example.rows.length > 2 ? example.rows.length - 1 : 0])];
  function compare(event: React.FormEvent) {
    event.preventDefault();
    const raw = guess.trim().replaceAll('−', '-').replace(/\s*\/\s*/g, '/');
    const parsed = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:\/\d+)?$/.test(raw) ? sampleValue(raw) : NaN;
    if (!Number.isFinite(parsed)) setFeedback('invalid');
    else setFeedback(sameSampleValue(raw,value) ? 'match' : 'different');
  }
  return <section id="chapter-prediction" className="ai-investigation ai-reading-prediction" aria-labelledby="prediction-title">
    <h3 id="prediction-title">{example.tex ? (ko ? '계산하기 전에 결과를 예상해 보세요' : 'Predict the result before calculating') : (ko ? '다른 조건에서 표의 값은 어떻게 달라질까요?' : 'Read a reference case, then try another row')}</h3>
    {example.tex ? <p><LearningText text={example.context} /></p> : <p>{ko ? '본문에서 사용할 표 ' : 'The table comes from '}<a href={'#'+encodeURIComponent(example.source)}><LearningText text={example.context} /></a></p>}
    <dl className="ai-reference-pair"><div><dt><LearningText text={example.input} /></dt><dd><Value text={first}/></dd></div>
      <div><dt><LearningText text={example.output} /></dt><dd><LearningMath tex={sampleTex(initial)}/></dd></div></dl>
    {example.tex && <details><summary>{ko ? '계산에 쓸 식' : 'Equation for this example'}</summary><LearningMath tex={example.tex} display label={ko?'예제 계산식':'Example equation'}/></details>}
    <fieldset><legend>{ko ? '이번에 확인할 조건' : 'Choose a case to check'}</legend>
      <div className="ai-investigation-actions">{options.map(i=><button type="button" key={i} aria-label={(ko ? '확인할 조건 ' : 'Check case ') + example.rows[i][0]} aria-pressed={index===i} onClick={()=>{setIndex(i);setGuess('');setFeedback(null);}}><Value text={example.rows[i][0]}/></button>)}</div>
    </fieldset>
    <form onSubmit={compare}><label>{ko ? '예상값 · ' : 'Your prediction · '}<LearningText text={example.output} />
      <input type="text" maxLength={64} value={guess} autoComplete="off" spellCheck={false} onChange={e=>{setGuess(e.target.value);setFeedback(null);}} placeholder={ko ? '숫자 또는 분수' : 'Number or fraction'} /></label>
      <button type="submit">{ko ? '예상값 대조' : 'Check prediction'}</button></form>
    <div aria-live="polite">{feedback && <p>{feedback==='invalid' ? (ko?'숫자 또는 분모가 0이 아닌 분수를 입력하세요.':'Enter a number or a fraction with a nonzero denominator.') : <>
      {feedback==='match' ? (ko?'예상값이 예제와 일치합니다. ':'Your prediction matches the example. ') : (ko?'예제에 기록된 값을 확인하세요. ':'Compare your prediction with the recorded value. ')}
      <LearningText text={example.output} />{' '}<LearningMath tex={sampleTex(value)}/></>}</p>}</div>
    <details key={index}><summary>{ko?'풀이와 근거 보기':'Reveal the result and its source'}</summary>
      <p><LearningText text={example.input}/>{' '}<Value text={key}/>{' → '}<LearningText text={example.output}/>{' '}<LearningMath tex={sampleTex(value)}/></p>
      {example.tex && <LearningMath tex={example.tex} display label={ko?'계산식':'Calculation'}/>}
      <a href={'#'+encodeURIComponent(source)}>{example.tex ? (ko?'원래 그래프에서 검산하기':'Check the original plot') : (ko?'원래 표의 행과 열 확인하기':'Check the row and column in the original table')}</a>
    </details>
  </section>;
}
