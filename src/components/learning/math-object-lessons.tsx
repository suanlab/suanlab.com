'use client';

import { useId, useState } from 'react';
import type { BookLocale } from '@/data/interactive-book';
import { LearningMath } from './learning-math';

export function RankPicture({ language }: { language: BookLocale }) {
  const [height, setHeight] = useState(1);
  const id = useId();
  const ko = language === 'ko';
  const origin = 172, end = origin - 62 * height;
  const first = ko ? '첫 열' : 'First column', second = ko ? '둘째 열' : 'Second column';
  return <section className="ai-object-lesson" aria-labelledby={id}>
    <h2 id={id}>{ko ? '두 화살표로 평면을 채울 수 있을까요?' : 'Can these two arrows span a plane?'}</h2>
    <p>{ko ? '가로 화살표는 고정하고 둘째 화살표의 높이를 바꿔 보세요. 두 화살표를 변으로 하는 평행사변형은 언제 선분이 될까요?' : 'Keep the horizontal arrow fixed and change the height of the other arrow. When does the parallelogram they form collapse to a segment?'}</p>
    <svg className="ai-object-graphic" viewBox="0 0 380 350" role="img" aria-label={ko ? `둘째 화살표의 높이 ${height}, 랭크 ${height === 0 ? 1 : 2}` : `Second arrow height ${height}, rank ${height === 0 ? 1 : 2}`}>
      <defs>{['blue', 'orange'].map(color => <marker key={color} id={id + color} viewBox="0 0 10 8" refX="8" refY="4" markerWidth="5" markerHeight="5" orient="auto"><path d="M0 0L9 4L0 8Z" fill={`var(--learning-${color})`}/></marker>)}</defs>
      <path d="M38 172H340M72 28V316" className="ai-worked-axis"/>
      <path d={`M72 ${origin}h100l100 ${end-origin}h-100Z`} fill="var(--learning-blue)" fillOpacity=".14" stroke="var(--learning-blue)" strokeDasharray="4 4" />
      <line x1="72" y1={origin} x2="172" y2={origin} stroke="var(--learning-blue)" strokeWidth="7" markerEnd={`url(#${id}blue)`}/>
      <line x1="72" y1={origin} x2="172" y2={end} stroke="var(--learning-orange)" strokeWidth="3" markerEnd={`url(#${id}orange)`}/>
      <text x="86" y="194">{first} (1, 0)</text>
      <text x="183" y={end - 8}>{second} (1, {height})</text>
    </svg>
    <label className="ai-object-control">{ko ? '둘째 열의 높이' : 'Height of the second column'} <LearningMath tex={`h=${height}`} />
      <input type="range" min="-2" max="2" step="1" value={height} onChange={e => setHeight(Number(e.target.value))}/>
    </label>
    <output aria-live="polite"><LearningMath tex={`\\operatorname{rank}\\begin{pmatrix}1&1\\\\0&${height}\\end{pmatrix}=${height === 0 ? 1 : 2}`} />{' '}
      {height === 0 ? (ko ? '두 열이 겹칩니다. 합을 만들어도 가로선 위에 머뭅니다.' : 'The columns coincide. Every sum stays on the horizontal line.') : (ko ? '둘째 열에 세로 성분이 남아 있어 두 방향으로 움직일 수 있습니다.' : 'The second column has a vertical component, giving two independent directions.')}
    </output>
  </section>;
}

const pairs = ['AB','BA','AC','CA','BC','CB'];

export function CountingPicture({ language }: { language: BookLocale }) {
  const [ordered, setOrdered] = useState(true);
  const ko = language === 'ko', id = useId();
  const roles = ko ? '두 역할 배정' : 'Assign two roles', team = ko ? '두 명의 팀' : 'Choose a team';
  return <section className="ai-object-lesson" aria-labelledby={id}>
    <h2 id={id}>{ko ? 'A와 B가 자리를 바꾸면 새 경우일까요?' : 'Does swapping A and B give a new outcome?'}</h2>
    <p>{ko ? '세 사람 A, B, C 중 두 명을 고릅니다. 발표자와 기록자를 정할 때와, 역할 없이 팀만 정할 때를 비교하세요.' : 'Choose two of A, B and C. Compare assigning a presenter and a recorder with choosing a team without roles.'}</p>
    <div className="ai-worked-controls" role="group" aria-label={ko ? '세는 방식' : 'Counting rule'}>
      <button type="button" aria-pressed={ordered} onClick={() => setOrdered(true)}>{roles}</button>
      <button type="button" aria-pressed={!ordered} onClick={() => setOrdered(false)}>{team}</button>
    </div>
    <svg className="ai-object-graphic" viewBox="0 0 360 170" role="img" aria-label={ordered ? (ko ? '역할을 구분한 여섯 쌍' : 'Six ordered pairs') : (ko ? '각 쌍이 같은 팀으로 합쳐져 세 팀' : 'Reversed pairs merge into three teams')}>
      {pairs.map((pair,i) => <g key={pair} className="ai-counting-tile" style={{transform:`translate(${ordered ? 70 + (i%2)*144 : 142}px, ${8+Math.floor(i/2)*53}px)`, opacity: !ordered && i%2 ? 0 : 1}}>
        <rect width="76" height="42" rx="6" fill="var(--learning-blue)" fillOpacity=".12" stroke="var(--learning-blue)"/>
        <text x="38" y="27" textAnchor="middle">{ordered ? pair.split('').join(' → ') : '{'+pair.split('').join(', ')+'}'}</text>
      </g>)}
    </svg>
    <output aria-live="polite"><LearningMath tex={ordered ? 'P(3,2)=3\\cdot2=6' : '\\binom32=\\frac{3\\cdot2}{2!}=3'}/>{' '}
      {ordered ? (ko ? '발표자 A·기록자 B와 발표자 B·기록자 A는 서로 다른 배정입니다.' : 'A presenting with B recording differs from B presenting with A recording.') : (ko ? 'AB와 BA는 같은 팀입니다. 세 팀 모두 정확히 두 번씩 세어졌습니다.' : 'AB and BA are the same team. Each of the three teams was counted exactly twice.')}
    </output>
  </section>;
}
