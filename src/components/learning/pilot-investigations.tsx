'use client';

import { useState } from 'react';
import type { BookLocale } from '@/data/interactive-book';
import { LearningMath } from './learning-math';

function MailFilter({ ko }: { ko: boolean }) {
  const [view, setView] = useState<'all' | 'flag' | 'spam'>('all');
  const [extra, setExtra] = useState(false);
  const mail = Array.from({ length: extra ? 11 : 10 }, (_, i) => ({
    spam: i < 2, flag: i === 0 || i === 2 || i === 3 || i === 10,
  }));
  const inView = (m: typeof mail[number]) => view === 'all' || m[view];
  const denominator = mail.filter(inView).length;
  return <section className="ai-investigation" aria-labelledby="mail-task">
    <h2 id="mail-task">{ko ? '필터가 표시한 메일은 얼마나 믿을 수 있을까요?' : 'How much can you trust a spam flag?'}</h2>
    <p>{ko ? '실제 스팸에는 ●, 필터가 표시한 메일에는 ⚑가 있습니다. 두 표시가 겹친 메일은 하나입니다. 분모로 삼을 메일을 골라 보세요.' : 'A dot ● marks actual spam. A flag ⚑ shows the filter’s decision. One message has both marks. Choose the group you want to count.'}</p>
    <div className="ai-investigation-actions">{(['all', 'flag', 'spam'] as const).map((key, i) =>
      <button key={key} type="button" aria-pressed={view === key} onClick={() => setView(key)}>{(ko ? ['전체 메일', '표시된 메일', '실제 스팸'] : ['All messages', 'Flagged mail', 'Actual spam'])[i]}</button>)}</div>
    <ol className="ai-mail-samples">{mail.map((m,i) => <li key={i} data-included={inView(m)} aria-label={ko
      ? `${i+1}번 메일, ${m.spam ? '스팸' : '정상'}, ${m.flag ? '표시됨' : '표시 없음'}, ${inView(m) ? '집계 포함' : '제외'}`
      : `Message ${i+1}, ${m.spam ? 'spam' : 'legitimate'}, ${m.flag ? 'flagged' : 'unflagged'}, ${inView(m) ? 'counted' : 'excluded'}`}>
      <span aria-hidden="true">{i+1}</span><b aria-hidden="true">{m.spam ? '●' : '○'} {m.flag ? '⚑' : ''}</b>
    </li>)}</ol>
    <p aria-live="polite">{view === 'all' ? (ko ? '먼저 한 그룹을 고르면 해당 메일만 진하게 남습니다.' : 'Choose a group to highlight the messages in its denominator.') : <>
      {view === 'flag' ? (ko ? '정밀도 ' : 'Precision ') : (ko ? '재현율 ' : 'Recall ')}
      <LearningMath tex={`=\\frac{1}{${denominator}}`} />. {ko ? '분자는 두 표시가 겹친 메일 한 통입니다.' : 'The numerator is the single message with both marks.'}
    </>}</p>
    <label><input type="checkbox" checked={extra} onChange={e => setExtra(e.target.checked)} /> {ko ? '정상 메일 한 통에 필터가 잘못 표시하면?' : 'Add one legitimate message that the filter flags by mistake'}</label>
  </section>;
}

function StepOnLoss({ ko }: { ko: boolean }) {
  const [step, setStep] = useState(0);
  const x = 2 + step;
  const px = (n: number) => 156 + n * 32;
  const py = (n: number) => 134 - n * 11;
  const curve = Array.from({length:65}, (_,i) => {
    const t = -3.2 + i / 10;
    return `${i ? 'L' : 'M'}${px(t)},${py(t*t)}`;
  }).join(' ');
  return <section className="ai-investigation" aria-labelledby="loss-task">
    <h2 id="loss-task">{ko ? '어느 쪽으로 한 걸음 옮기면 오차가 줄까요?' : 'Which step reduces the error?'}</h2>
    <p>{ko ? '목표값은 0, 현재 예측은 2입니다. 둘의 차이를 제곱한 값이 손실입니다. 출발점에서 움직일 방향과 거리를 골라 보세요.' : 'The target is zero and the prediction starts at two. The squared difference is the loss. Choose a direction and a distance from that starting point.'}</p>
    <svg viewBox="0 0 300 165" className="ai-loss-plot" role="img" aria-label={ko ? `가로축은 예측값, 세로축은 손실. 선택한 점은 (${x}, ${x*x})` : `Prediction on the horizontal axis, loss on the vertical. Selected point (${x}, ${x*x}).`}>
      <path d="M24 134H280 M156 144V12" className="ai-worked-axis" /><path d={curve} fill="none" stroke="var(--learning-blue)" strokeWidth="2" />
      <circle cx={px(2)} cy={py(4)} r="7" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx={px(x)} cy={py(x*x)} r="5" fill="var(--learning-orange)" className="ai-loss-point" />
      {[-3,0,2,3].map(v=><text key={v} x={px(v)} y="153" textAnchor="middle">{v}</text>)}
    </svg>
    <div className="ai-investigation-actions">{[0,-1,1,-5].map((v,i)=><button type="button" key={v} aria-pressed={step===v} onClick={()=>setStep(v)}>{(ko ? ['출발점','왼쪽 1칸','오른쪽 1칸','왼쪽 5칸'] : ['Start','Left by 1','Right by 1','Left by 5'])[i]}</button>)}</div>
    <p aria-live="polite"><LearningMath tex={`x=${x},\\quad L=(${x})^2=${x*x}`} />. {step===-5 ? (ko ? '내리막으로 출발해도 최솟점을 지나 너무 멀리 가면 손실이 커집니다.' : 'Even a downhill start can increase the loss if the step carries you too far past the minimum.') : step===-1 ? (ko ? '출발점의 손실 4보다 작습니다.' : 'The loss is smaller than its starting value of four.') : step===1 ? (ko ? '출발점보다 손실이 커졌습니다.' : 'The loss is larger than it was at the start.') : (ko ? '빈 원은 출발점입니다.' : 'The open circle marks the start.')}</p>
  </section>;
}

function SingleSpin({ ko }: { ko: boolean }) {
  const [inverse, setInverse] = useState(false);
  const [field, setField] = useState(0);
  const mean = Math.tanh(field);
  const positive = (1+mean)/2;
  return <section className="ai-investigation" aria-labelledby="spin-task">
    <h2 id="spin-task">{ko ? '평균을 먼저 정하면 어떤 외부장이 필요할까요?' : 'What field would produce a chosen mean?'}</h2>
    <p>{ko ? '스핀 하나는 −1 또는 +1입니다. 외부장은 두 상태의 상대적인 빈도를 바꿉니다. 막대의 두 조각은 여러 번 관찰했을 때의 확률입니다.' : 'A spin takes one of two values, −1 or +1. A field changes their relative frequencies. The two parts of the bar show probabilities over repeated observations.'}</p>
    <div className="ai-investigation-actions">{[false,true].map(v=><button type="button" key={String(v)} aria-pressed={inverse===v} onClick={()=>setInverse(v)}>{v ? (ko ? '평균 정하기' : 'Set the mean') : (ko ? '외부장 정하기' : 'Set the field')}</button>)}</div>
    <label>{inverse ? (ko ? '목표 평균' : 'Target mean') : (ko ? '외부장' : 'External field')}
      <input type="range" min={inverse ? -.96 : -Math.atanh(.96)} max={inverse ? .96 : Math.atanh(.96)} step={inverse ? .01 : "any"} value={inverse ? mean : field} onChange={e=>setField(inverse ? Math.atanh(e.target.valueAsNumber) : e.target.valueAsNumber)} />
    </label>
    <div className="ai-spin-bar" aria-hidden="true"><span style={{width:`${(1-positive)*100}%`}} /></div>
    <p aria-live="polite"><LearningMath tex={`P(-1)\\approx${(1-positive).toFixed(3)},\\quad P(+1)\\approx${positive.toFixed(3)}`} /> <LearningMath tex={`h\\approx${field.toFixed(3)},\\quad m\\approx${mean.toFixed(3)}`} /></p>
    <details><summary>{ko ? '평균이 0.5인 경우를 손으로 확인하기' : 'Check a mean of 0.5 by hand'}</summary>
      <p><LearningMath tex={String.raw`(+1)\tfrac34+(-1)\tfrac14=\tfrac12,\qquad h=\tfrac12\log 3`} />. {ko ? '같은 상태를 한쪽에서는 외부장으로, 다른 쪽에서는 평균으로 지정했습니다. 이것이 두 좌표를 바꾸어 보는 출발점입니다.' : 'We specified the same state in two ways, first by its field and then by its mean. This is the starting point for changing coordinates.'}</p>
    </details>
  </section>;
}

export function PilotInvestigation({ unit, language }: { unit: string; language: BookLocale }) {
  const ko = language === 'ko';
  if (unit === 'conditional-probability-independence') return <MailFilter ko={ko} />;
  if (unit === 'gradients') return <StepOnLoss ko={ko} />;
  if (unit === 'connected-generators-and-legendre-effective-actions') return <SingleSpin ko={ko} />;
  return null;
}
