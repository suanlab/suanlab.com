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
    <p>{ko ? '메일 열 통을 직접 읽었습니다. ●는 진짜 스팸, ○는 정상 메일, ⚑는 필터가 단 깃발입니다. 깃발이 달린 메일 하나를 고른다면 스팸일 확률은 얼마일까요? 먼저 머릿속으로 세고 묶음을 골라 보세요.' : 'You checked ten messages by hand. A solid dot ● means spam, an open circle ○ means legitimate mail, and ⚑ is the filter’s flag. If you pick a flagged message, what is the chance it is spam? Count first, then select a pile.'}</p>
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

const routes = [
  { ko: '동쪽 3 m, 북쪽 4 m', en: 'East 3 m, north 4 m', points: [[0, 0], [3, 0], [3, 4]] },
  { ko: '대각선 지름길', en: 'Diagonal shortcut', points: [[0, 0], [3, 4]] },
  { ko: '동쪽 3 m 갔다 돌아오기', en: 'East 3 m and back', points: [[0, 0], [3, 0], [0, 0]] },
] as const;

function WalkOnMap({ ko }: { ko: boolean }) {
  const [choice, setChoice] = useState(0);
  const route = routes[choice];
  const [east, north] = route.points[route.points.length - 1];
  const distance = route.points.reduce<number>((sum, [x, y], i) => {
    if (i === 0) return sum;
    const [lastX, lastY] = route.points[i - 1];
    return sum + Math.hypot(x - lastX, y - lastY);
  }, 0);
  const straight = Math.hypot(east, north);
  const x = (v: number) => 50 + 32 * v;
  const y = (v: number) => 158 - 32 * v;
  const description = ko ? `걸은 거리 ${distance}미터. 도착점은 출발점에서 동쪽 ${east}미터, 북쪽 ${north}미터입니다.`
    : `Walked ${distance} metres. The finish is ${east} metres east and ${north} metres north of the start.`;
  return <section className="ai-investigation" aria-labelledby="map-task">
    <h2 id="map-task">{ko ? '같은 곳에 도착하면 걸은 거리도 같을까요?' : 'If you finish at the same place, did you walk the same distance?'}</h2>
    <p>{ko ? '집에서 동쪽으로 세 칸, 북쪽으로 네 칸 걷습니다. 한 칸은 1미터입니다. 모퉁이를 도는 길과 지름길 중 어느 쪽이 짧을지 예상하고 경로를 골라 보세요.' : 'Walk three squares east from home and four north. Each square is one metre. Predict how cutting across the corner will change your walk, then choose a route.'}</p>
    <div className="ai-investigation-actions">{routes.map((r, i) =>
      <button key={r.en} type="button" aria-pressed={choice === i} onClick={() => setChoice(i)}>{ko ? r.ko : r.en}</button>
    )}</div>
    <svg className="ai-map-plot" viewBox="0 0 238 200" role="img" aria-label={description}>
      <defs><marker id="walk-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">
        <path d="M0 0L8 4 0 8 2 4Z" fill="currentColor" />
      </marker></defs>
      {[0,1,2,3,4].map(n => <g key={n} stroke="currentColor" opacity=".2">
        <path d={`M${x(n)} ${y(0)}V${y(4)} M${x(0)} ${y(n)}H${x(4)}`} />
      </g>)}
      <polyline key={choice} className="ai-walking-route" pathLength={1} points={route.points.map(([e,n]) => `${x(e)},${y(n)}`).join(' ')} fill="none" stroke="var(--learning-blue)" strokeWidth="7" strokeLinejoin="round" />
      {straight > 0 && <line x1={x(0)} y1={y(0)} x2={x(east)} y2={y(north)} stroke="currentColor" strokeWidth="2" strokeDasharray="5 3" markerEnd="url(#walk-arrow)" />}
      <rect x={x(0)-4} y={y(0)-4} width="8" height="8" fill="currentColor" />
      <circle cx={x(east)} cy={y(north)} r="7" stroke="currentColor" fill="none" strokeWidth="2" />
      <text x={x(0)} y="178">{ko ? '출발' : 'Start'}</text>
      <text x={x(east)+10} y={y(north)-6}>{ko ? '도착' : 'Finish'}</text>
      <text x="4" y="23">{ko ? '북 ↑' : 'N ↑'}</text><text x="190" y="177">{ko ? '동 →' : 'E →'}</text>
    </svg>
    <p>{ko ? '굵은 선은 걸은 길, 점선 화살표는 출발점에서 도착점까지의 변위입니다.' : 'The thick line traces your walk. The dashed arrow shows displacement from start to finish.'}</p>
    <p aria-live="polite">{description} {ko ? '두 지점 사이의 곧은 거리 ' : 'Straight-line distance '}
      <LearningMath tex={`${straight}\\,\\mathrm{m}`} />. {straight === 0 ? (ko ? '다시 집에 왔으므로 변위 화살표의 길이는 0입니다.' : 'Back at home, the displacement arrow has zero length.') :
        choice === 1 ? (ko ? '지름길에서는 걸은 길과 화살표가 겹칩니다.' : 'On the shortcut, the path lies on the displacement arrow.') :
        (ko ? '모퉁이를 돌면 걸은 길이 화살표보다 길어집니다.' : 'Turning the corner makes the walk longer than the arrow.')}</p>
    <details><summary>{ko ? '앞의 두 경로에서 곧은 거리가 5미터인 까닭' : 'Why is the straight distance five metres on the first two routes?'}</summary>
      <p>{ko ? '모퉁이가 직각인 삼각형입니다. 곧은 거리의 제곱은 두 짧은 변을 각각 제곱해서 더한 값입니다.' : 'The corner forms a right angle. Square the two legs and add to get the square of the straight distance.'} <LearningMath tex="3^2+4^2=25=5^2" />.</p>
    </details>
  </section>;
}

function StepOnLoss({ ko }: { ko: boolean }) {
  const [prediction, setPrediction] = useState(13);
  const error = prediction - 10;
  const score = (t: number) => (t - 10) ** 2;
  const x = (t: number) => 34 + (t - 6) * 30;
  const y = (loss: number) => 128 - loss * 6;
  const curve = Array.from({length:81}, (_, i) => {
    const t = 6 + i / 10;
    return `${i ? 'L' : 'M'}${x(t)},${y(score(t))}`;
  }).join(' ');
  return <section className="ai-investigation" aria-labelledby="loss-task">
    <h2 id="loss-task">{ko ? '버스 예측을 어느 쪽으로 고칠까요?' : 'Which way should the bus estimate move?'}</h2>
    <p>{ko ? '앱은 13분을 예상했고 실제 대기는 10분이었습니다. 틀린 시간을 제곱한 점수가 손실입니다. 12분으로 고치면 점수가 어떻게 될까요? 목표를 지나 6분까지 옮긴 경우도 비교해 보세요.' : 'The app predicted 13 minutes and the bus took 10. Score each estimate by squaring its error. Predict the score at 12 minutes, then see what happens if you move past the target to six.'}</p>
    <div className="ai-investigation-actions">{[13,12,10,6].map(t =>
      <button type="button" key={t} aria-pressed={prediction === t} onClick={() => setPrediction(t)}>{t === 13 ? (ko ? '처음 13분' : 'Start at 13 min') : (ko ? `${t}분` : `${t} min`)}</button>
    )}</div>
    <svg viewBox="0 0 300 178" className="ai-loss-plot" role="img" aria-label={ko ? `예측 ${prediction}분, 손실 ${score(prediction)}. 바닥은 10분입니다.` : `Estimate ${prediction} minutes, loss ${score(prediction)}. The curve bottoms out at ten minutes.`}>
      <text x="8" y="13">{ko ? '손실 (분²)' : 'Loss (min²)'}</text>
      <path d="M32 22V128H284" className="ai-worked-axis" />
      {[0,4,9,16].map(t => <text key={t} x="26" y={y(t)+3} textAnchor="end">{t}</text>)}
      <path d={curve} fill="none" stroke="var(--learning-blue)" strokeWidth="2" />
      <circle cx={x(13)} cy={y(9)} r="7" fill="none" stroke="currentColor" strokeWidth="2" />
      <circle cx={x(prediction)} cy={y(score(prediction))} r="5" fill="var(--learning-orange)" className="ai-loss-point" />
      {[6,8,10,12,13,14].map(t => <text key={t} x={x(t)} y="146" textAnchor="middle">{t}</text>)}
      <text x="155" y="168" textAnchor="middle">{ko ? '앱의 예측 (분)' : 'App estimate (min)'}</text>
    </svg>
    <p aria-live="polite"><LearningMath tex={`(${prediction}-10)^2=${score(prediction)}`} />. {prediction === 6
      ? (ko ? '4분 일찍 예측해 처음 손실 9보다 커졌습니다. 방향을 정해도 보폭은 따로 골라야 합니다.' : 'The estimate is four minutes early and the loss exceeds its starting value of nine. Direction and step length both matter.')
      : prediction === 10 ? (ko ? '실제 대기 시간과 같아서 손실은 0입니다.' : 'The estimate matches the actual wait. Its loss is zero.')
      : (ko ? `${error}분 길게 예측했습니다. 빈 원은 출발점, 채운 점은 지금 선택한 예측입니다.` : `The estimate is ${error} minutes too long. The open circle is the starting point and the filled dot is your selection.`)}</p>
  </section>;
}

function SingleSpin({ ko }: { ko: boolean }) {
  const [inverse, setInverse] = useState(false);
  const [field, setField] = useState(0);
  const mean = Math.tanh(field);
  const positive = (1 + mean) / 2;
  const maxField = Math.atanh(.96);
  return <section className="ai-investigation" aria-labelledby="spin-task">
    <h2 id="spin-task">{ko ? '반 점이 나오는 면이 없어도 평균은 반 점이 될까요?' : 'Can a two-sided token average half a point?'}</h2>
    <p>{ko ? '한 번 읽으면 −1점 또는 +1점입니다. 손잡이가 가운데면 두 면이 반반이라 평균은 0입니다. 어느 쪽이 더 자주 나와야 평균이 반 점이 될까요? 외부장은 이 손잡이의 설정값입니다.' : 'Each reading scores −1 or +1. With the dial centred, the two outcomes are equally likely and average zero. Which outcome should you favour to average half a point? The dial setting is called the field.'}</p>
    <div className="ai-investigation-actions">{[false,true].map(value =>
      <button type="button" key={String(value)} aria-pressed={inverse === value} onClick={() => setInverse(value)}>
        {value ? (ko ? '평균 정하기' : 'Set the mean') : (ko ? '외부장 정하기' : 'Set the field')}
      </button>
    )}</div>
    <label>{inverse ? (ko ? '목표 평균' : 'Target mean') : (ko ? '외부장' : 'External field')}
      <input type="range" min={inverse ? -.96 : -maxField} max={inverse ? .96 : maxField} step={inverse ? .01 : 'any'}
        value={inverse ? mean : field} onChange={e => setField(inverse ? Math.atanh(e.target.valueAsNumber) : e.target.valueAsNumber)} />
    </label>
    <div className="ai-investigation-actions">
      <button type="button" onClick={() => setField(Math.log(3) / 2)}>{ko ? '양수와 음수를 3 대 1로 맞추기' : 'Set the odds to three positive for one negative'}</button>
      <button type="button" onClick={() => setField(0)}>{ko ? '반반으로 되돌리기' : 'Return to equal odds'}</button>
    </div>
    <div className="ai-spin-bar" aria-hidden="true"><span style={{width:`${(1-positive)*100}%`}} /></div>
    <p className="ai-spin-key">{ko ? '왼쪽은 −1점, 오른쪽은 +1점이 나올 확률입니다.' : 'The left segment is the chance of −1 and the right segment is the chance of +1.'}</p>
    <p aria-live="polite">{ko ? '두 면의 확률 ' : 'Outcome probabilities '}
      <LearningMath tex={`P(-1)\\approx${(1-positive).toFixed(3)},\\quad P(+1)\\approx${positive.toFixed(3)}`} />. {ko ? '손잡이 설정과 평균 ' : 'Dial setting and mean '}
      <LearningMath tex={`h\\approx${field.toFixed(3)},\\quad m\\approx${mean.toFixed(3)}`} />.</p>
    <p>{inverse ? (ko ? '평균을 정하고 외부장 모드로 바꿔 보세요. 같은 확률을 만드는 손잡이 위치에 그대로 있습니다.' : 'Set a mean, then switch to field mode. The dial stays at the setting that gives those same probabilities.') : (ko ? '확률을 바꾼 뒤 평균 정하기를 눌러 보세요. 이제 원하는 평균을 정하면 필요한 손잡이 위치가 따라옵니다.' : 'Change the odds, then choose Set the mean. Now you give the desired average and the dial follows.')}</p>
    <details><summary>{ko ? '평균 반 점을 손으로 확인하기' : 'Check a mean of half a point by hand'}</summary>
      <p>{ko ? '양수가 네 번 중 세 번꼴이면 평균은 ' : 'With three positive outcomes for every negative outcome on average, the mean is '}
        <LearningMath tex={String.raw`(+1)\tfrac34+(-1)\tfrac14=\tfrac12`} />.
        {ko ? ' 이 모형에서는 양수와 음수의 가중치 비가 ' : ' In this model the ratio of positive to negative weights is '}
        <LearningMath tex="e^{2h}" />. {ko ? '이 비가 3이 되는 설정은 ' : 'The setting that gives a ratio of three is '}
        <LearningMath tex={String.raw`h=\tfrac12\log 3`} />.</p>
    </details>
  </section>;
}

export function PilotInvestigation({ unit, language }: { unit: string; language: BookLocale }) {
  const ko = language === 'ko';
  if (unit === 'conditional-probability-independence') return <MailFilter ko={ko} />;
  if (unit === 'vectors-and-forces') return <WalkOnMap ko={ko} />;
  if (unit === 'gradients') return <StepOnLoss ko={ko} />;
  if (unit === 'connected-generators-and-legendre-effective-actions') return <SingleSpin ko={ko} />;
  return null;
}
