'use client';

import { useId, useState } from 'react';
import { LearningMath } from './learning-math';

export default function ShearScene({ language }: { language: 'ko' | 'en' }) {
  const id = useId();
  const [step, setStep] = useState(0);
  const k = step / 4;
  const end = 1 + 2 * k;
  const ko = language === 'ko';
  return <section className="ai-shear" aria-labelledby={id}>
    <h2 id={id}>{ko ? '격자의 위쪽을 옆으로 밀면?' : 'What if you slide the top of the grid sideways?'}</h2>
    <p>{ko ? '슬라이더를 움직이며 두 번째 줄의 점을 따라가세요. 바닥에 있는 점은 그대로 있고, 위쪽 점은 높이에 비례해 옆으로 움직입니다.' : 'Move the slider and follow the point two rows up. Points on the horizontal axis stay put. Higher points shift sideways in proportion to their height.'}</p>
    <svg viewBox="0 0 480 208" role="img" aria-label={ko ? `전단된 격자에서 점의 좌표는 (${end}, 2)` : `The point on the sheared grid is at (${end}, 2)`}>
      <g transform="translate(220 166) scale(39 -39)" strokeWidth=".032" fill="none">
        <path d="M-5 0h11 M0 -1v5" stroke="var(--learning-neutral)"/>
        <g transform={`matrix(1 0 ${k} 1 0 0)`}>
          <rect x="0" y="0" width="1" height="1" fill="var(--learning-blue)" fillOpacity=".2"/>
          {[-2,-1,0,1,2].map(x => <path key={x} d={`M${x} 0v3`} stroke="var(--learning-blue)"/>)}
          {[0,1,2,3].map(y => <path key={y} d={`M-2 ${y}h4`} stroke="var(--learning-blue)"/>)}
        </g>
        <path d="M0 0L1 2" stroke="var(--learning-neutral)" strokeDasharray=".1 .08"/>
        <path d={`M0 0L${end} 2`} stroke="var(--learning-orange)" strokeWidth=".075"/>
        <circle cx={end} cy="2" r=".11" fill="var(--learning-orange)"/>
      </g>
    </svg>
    <label>{ko ? '전단 계수' : 'Shear factor'} <input type="range" min="-4" max="4" step="1" value={step} aria-valuetext={String(k)} onChange={e => setStep(Number(e.target.value))}/><output>{k}</output></label>
    <LearningMath display tex={`\\begin{gathered}A=\\begin{pmatrix}1&${k}\\\\0&1\\end{pmatrix}\\\\ A\\binom{1}{2}=\\binom{1+2(${k})}{2}=\\binom{${end}}{2}\\end{gathered}`}/>
  </section>;
}
