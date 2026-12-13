'use client';

import { useCallback, useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { ArrowLeft, ArrowRight, Camera, Check, Map as MapIcon, Pause, Play, RotateCcw, Footprints, Box } from 'lucide-react';
import { useLanguage } from '@/components/language-provider';
import { useSceneActivity } from '@/components/motion/use-scene-activity';
import { useSiteMotion } from '@/components/motion/motion-provider';
import { LearningMath } from '../learning-math';
import { CampusViewport } from './viewport';
import { campusFrame, measured, routeLength, testTurns, trainingRuns, wetStride, type Stop, type View } from './model';

const stops: Stop[] = ['corner','signal','calibration'];
const titles = {
  corner: ['모퉁이 돌기','Round the corner'],
  signal: ['표지판이 사라지면','Lose the landmark'],
  calibration: ['경험으로 고치기','Learn from past runs'],
};
const readings = [
  ['vectors-and-forces', '벡터와 변위', 'Vectors and displacement'],
  ['kalman-position-velocity', '센서로 위치 보정하기', 'Correct a position estimate'],
  ['gradients', '오차를 줄이는 방향', 'Find a direction that reduces error'],
];

export default function CampusRobotLesson({ bookPath }: { bookPath: string }) {
  const { language } = useLanguage(), ko = language === 'ko';
  const t = (k: string,e: string) => ko ? k : e;
  const [stop,setStop] = useState<Stop>('corner');
  const [view,setView] = useState<View>('map');
  const [distance,setDistance] = useState(0);
  const [guess,setGuess] = useState<number | null>(null);
  const [slippery,setSlippery] = useState(true);
  const [stride,setStride] = useState(1);
  const [scanned,setScanned] = useState(false);
  const [playing,setPlaying] = useState(false);
  const [failed,setFailed] = useState(false);
  const activity = useRef<HTMLElement>(null);
  const questionHeading = useRef<HTMLHeadingElement>(null);
  const active = useSceneActivity(activity);
  const { canAnimate } = useSiteMotion();
  const length = routeLength(stop);
  const frame = campusFrame(stop,distance,slippery,stride,scanned);
  const testDistance = testTurns * wetStride;
  const canDrive = stop === 'calibration' || guess !== null;
  const index = stops.indexOf(stop);
  const loseRenderer = useCallback(() => { setFailed(true); setView('map'); },[]);
  useEffect(() => {
    if (window.matchMedia('(min-width: 700px)').matches) setView('campus');
  },[]);
  useEffect(() => {
    if (!playing) return;
    if (!active || frame.complete) { setPlaying(false); return; }
    let last = performance.now();
    const timer = window.setInterval(() => {
      const now = performance.now(), delta = Math.min((now - last) / 1000, .15);
      last = now; setDistance(d => Math.min(length, d + delta * 1.65));
    },50);
    return () => window.clearInterval(timer);
  },[playing,active,frame.complete,length]);
  function rewind() { setPlaying(false); setScanned(false); setDistance(0); }
  function changeStop(next: Stop) { rewind(); setStop(next); setGuess(null); }
  function choose(n: number) { rewind(); setGuess(n); }
  function calibrate(value: number) { rewind(); setStride(value); }
  const choices = stop === 'corner' ? [1,5,7] : [3,4,5];
  const expected = stop === 'corner' ? 5 : (slippery ? 5 : 4);
  const question = {
    corner: t('동쪽 3 m, 북쪽 4 m를 달리면 출발점에서 얼마나 떨어질까요?', 'After 3 m east and 4 m north, how far is the robot from its starting point?'),
    signal: t('도착할 때 바퀴 기록은 로봇이 모퉁이에서 북쪽으로 몇 m 갔다고 할까요?', 'At delivery, how far north of the corner will the wheel counter say the robot went?'),
    calibration: t('지난 기록을 보면 바퀴 한 바퀴를 몇 m로 세는 게 좋을까요?', 'From the earlier runs, how many metres should one wheel turn count for?'),
  }[stop];
  return <div className="ai-book campus-lesson" lang={language}>
    <div className="container campus-wrap">
      <nav className="campus-crumbs" aria-label={t('현재 위치','Breadcrumbs')}>
        <Link href="/book/interactive/">Interactive Book</Link><span aria-hidden="true">/</span>
        <Link href="/book/interactive/#scenes">{t('장면으로 배우기','Learn through scenes')}</Link>
      </nav>
      <header className="campus-heading">
        <h1>{t('캠퍼스 배달 로봇','Campus delivery robot')}</h1>
        <p>{t('도서관 모퉁이를 돌아도 로봇은 자기 위치를 알까요? 위에서 본 경로와 로봇이 센서로 짐작한 경로를 따라가 보세요.', 'Does a robot know where it is after turning a corner? Follow the route from above, then see what the robot can infer from its sensors.')}</p>
      </header>
      <nav className="campus-stops" aria-label={t('탐험 순서','Scene chapters')}>{stops.map((s,i) => <button type="button" key={s}
        aria-current={s === stop ? 'step' : undefined} onClick={() => changeStop(s)}><span>{i+1}</span>{titles[s][ko ? 0 : 1]}</button>)}</nav>

      <section className="campus-activity" ref={activity} aria-labelledby="campus-question">
        <h2 id="campus-question" ref={questionHeading} tabIndex={-1}>{question}</h2>
        <div className="campus-stage">
          <div className="campus-viewbar" role="group" aria-label={t('관찰 시점','Viewpoint')}>
            {([['campus',Box,t('캠퍼스','Campus')],['camera',Camera,t('로봇 카메라','Robot camera')],['map',MapIcon,t('평면 지도','Map')]] as const)
              .map(([v,Icon,label]) => <button key={v} type="button" aria-pressed={view === v} onClick={() => {setFailed(false); setView(v);}}><Icon size={16} aria-hidden="true"/>{label}</button>)}
          </div>
          <CampusViewport frame={frame} view={view} ko={ko} onFailure={loseRenderer} guess={guess} choose={choose} />
          <div className="campus-status"><span className="campus-beacon-status" data-visible={frame.seesSign}>{frame.seesSign
            ? t('표지판 보임','Beacon visible') : t('도서관이 표지판을 가림','Library blocks the beacon')}</span>
            <span>{view === 'camera' ? t('카메라는 표지판 쪽을 봅니다.','Camera aimed at the beacon.') : t('파란 실선 · 실제 주행','Blue line · actual path')}</span>
          </div>
        </div>
        {failed && <p role="status">{t('이 기기에서는 평면 지도로 이어갑니다. 같은 경로와 센서 값을 사용할 수 있습니다.', 'Continuing on the map with the same route and sensor readings.')}</p>}

        <div className="campus-task">
          {stop === 'corner' && <p>{t('로봇은 건물 옆길을 따라갑니다. 출발점과 도착점을 끈 하나로 곧게 잇는다고 생각하고 길이를 골라 보세요.', 'The robot follows the pavement around the library. Imagine stretching a string straight from departure to delivery. Choose its length.')}</p>}
          {stop === 'signal' && <>
            <p>{t('모퉁이에서 위치를 확인했습니다. 이제 북쪽으로 실제 4 m를 갑니다. 로봇은 바퀴 한 바퀴를 1 m로 셉니다. 카메라로 시야를 바꿔 표지판이 사라지는 곳을 찾아보세요.', 'The robot fixes its position at the corner and travels 4 actual metres north. It counts every wheel turn as 1 m. Switch to the robot camera to find where the landmark disappears.')}</p>
            <label className="campus-check"><input type="checkbox" checked={slippery} onChange={e=> {setSlippery(e.target.checked); rewind(); setGuess(null);}} />
              {t('북쪽 길에서 바퀴 미끄러짐','Wheel slip on the north path')}</label>
            <p>{slippery ? t('한 바퀴를 굴려도 실제로는 0.8 m 갑니다.', 'One full turn moves the robot only 0.8 m.') : t('마른 길에서는 한 바퀴에 실제 1 m 갑니다.', 'On dry paving, one turn moves it 1 m.')}</p>
          </>}
          {stop !== 'calibration' ? <fieldset><legend>{stop === 'corner' ? t('직선거리 예상','Predict the straight-line distance') : t('지도에 찍을 예상 위치','Pin your predicted wheel estimate')}</legend>
            <div className="campus-choices">{choices.map(n => <button type="button" key={n} aria-pressed={guess === n} onClick={() => choose(n)}>
              {stop === 'signal' && t('북쪽 ','North ')}{n} m</button>)}</div></fieldset> : <>
            <p>{t('같은 미끄러운 길에서 바퀴 회전 수와 실제 거리를 세 번 기록했습니다. 환산값을 맞춘 뒤, 처음 가는 배송 지점까지 북쪽으로 3바퀴를 굴려 시험하세요.', 'On the same slippery surface, three earlier runs recorded wheel turns and actual distance. Set your conversion, then test it on a new delivery with three turns north.')}</p>
            <table className="campus-records"><caption>{t('이전 주행 기록','Earlier runs')}</caption><thead><tr><th scope="col">{t('북쪽 바퀴 회전 수','Northbound wheel turns')}</th><th scope="col">{t('실제 이동 거리','Measured distance')}</th></tr></thead>
              <tbody>{trainingRuns.map(run=><tr key={run.turns}><td>{run.turns}</td><td>{run.metres} m</td></tr>)}</tbody></table>
            <label className="campus-stride">{t('한 바퀴당 예상 거리','Estimated distance per turn')} <strong>{measured(stride)} m</strong>
              <input type="range" min=".6" max="1.2" step=".05" value={stride} aria-valuetext={measured(stride)+' m'} onChange={e=>calibrate(Number(e.target.value))}/></label>
          </>}
          <div className="campus-drive">
            {canAnimate && <button className="campus-primary" type="button" disabled={!canDrive || frame.complete} onClick={()=>setPlaying(!playing)}>{playing ? <Pause/> : <Play/>}{playing ? t('일시정지','Pause') : t('주행 재생','Play route')}</button>}
            <button type="button" disabled={!canDrive || frame.complete} onClick={()=> {setPlaying(false); setDistance(d=>Math.min(length, Math.floor(d + .000001) + 1));}}><Footprints/>{t('한 걸음','Step forward')}</button>
            <button type="button" disabled={distance === 0 && !playing} onClick={rewind}><RotateCcw/>{t('출발점으로','Rewind')}</button>
          </div>
          <p className="campus-readout" aria-live={playing ? 'off' : 'polite'}>
            {view === 'camera'
              ? (stop === 'corner' ? <>{t('바퀴로 잰 주행 거리','Wheel distance')} · {measured(frame.travelled)} m</> : <>{t('북쪽 바퀴 회전 수','Northbound wheel turns')} · {measured(frame.turns)}</>)
              : <>{t('실제 위치','Actual position')} · {t('동','E')} {measured(frame.actual.east)} m / {t('북','N')} {measured(frame.actual.north)} m</>}
            {stop !== 'corner' && <> · {t('북쪽 추정값','Estimated north')} {measured(frame.estimated.north)} m</>}</p>
          {stop !== 'corner' && view !== 'camera' && <p className="campus-key">{t('주황 점선은 바퀴 기록으로 그린 길이고, 주황 고리는 현재 추정 위치입니다.', 'Orange dashes trace the wheel record. The orange ring marks the current position estimate.')}</p>}
        </div>
        {frame.complete && <div className="campus-result" aria-labelledby="result-heading"><h3 id="result-heading"><Check size={20} aria-hidden="true"/>{t('도착해서 비교하기','Compare at delivery')}</h3>
          {stop === 'corner' && <p>{t('내 예상','Your prediction')} {guess} m · {t('실제 직선거리는 5 m입니다. 로봇은 길을 꺾어 총 7 m를 달렸습니다. 벡터는 출발점에서 도착점까지의 방향과 길이를 담습니다.', 'The endpoints are 5 m apart. The robot travelled 7 m around the corner. Its displacement vector describes the direction and distance between those endpoints.')}</p>}
          {stop === 'signal' && <><p>{t('내 예상','Your prediction')} {guess} m · {t('바퀴의 추정','Wheel estimate')} {expected} m · {t('실제 북쪽 거리','Actual distance north')} 4 m. {slippery ? t('바퀴가 헛돈 만큼 위치를 더 멀리 짐작했습니다.', 'The spinning wheels made the robot estimate too much progress.') : t('미끄러지지 않아 두 값이 일치합니다.', 'With no slip, the two distances agree.')}</p>
            <button type="button" disabled={scanned} onClick={()=>setScanned(true)}>{t('도착점 위치표 읽기','Scan the delivery marker')}</button>
            {scanned && <p role="status">{t('로봇은 멈춰 있습니다. 도착점의 위치표가 알려 준 북쪽 4 m로 지도 속 추정값을 갱신했습니다.', 'The robot stayed still. A fresh reading from the delivery marker set its estimated position to 4 m north.')}</p>}</>}
          {stop === 'calibration' && <p>{t('새 주행의 예측','New-run prediction')} {measured(testTurns*stride)} m · {t('실측','Measured')} {measured(testDistance)} m · {t('차이의 크기','Absolute error')} {measured(Math.abs(testTurns*stride-testDistance))} m. {t('환산값을 바꿔 같은 주행을 다시 시험할 수 있습니다.', 'Change the conversion to retest the same run.')}</p>}
          <details><summary>{t('숫자로 확인하기','Check the numbers')}</summary>
            {stop === 'corner' ? <><LearningMath display label={t('경로 길이와 변위 크기','Path length and displacement magnitude')} tex={String.raw`3+4=7,\qquad \sqrt{3^2+4^2}=5`}/>
              <p>{t('걸어간 길은 두 변을 더하고, 곧은 거리는 직각삼각형의 빗변을 잽니다.', 'Add the two sides for the travelled path. The straight-line distance is the hypotenuse of the right triangle.')}</p></>
              : stop === 'signal' ? <><LearningMath display label={t('실제 거리와 회전 수','Distance and wheel count')} tex={`4 / ${slippery ? '0.8' : '1'} = ${expected},\\qquad ${expected} \\times 1 = ${expected}`}/><p>{t('첫 계산은 바퀴가 돈 횟수입니다. 둘째 계산은 로봇이 그 횟수를 거리로 바꾼 값입니다.', 'First find the number of turns. Then convert those turns using the robot’s own distance-per-turn setting.')}</p></>
              : <><LearningMath display label={t('기록으로 구한 환산값','Conversion from the records')} tex={String.raw`a=\frac{1.6+3.2+4.8}{2+4+6}=0.8`}/>
                <LearningMath display label={t('새 주행의 제곱 오차','Squared error on the new run')} tex={`L=(3\\times ${measured(stride)}-2.4)^2=${Number(((testTurns * stride - testDistance) ** 2).toFixed(4))}`}/>
                <p>{t('여기서 학습한 값은 한 바퀴의 길이 하나입니다. 마지막 3바퀴 기록은 이 값을 정할 때 쓰지 않았습니다. 노면이 바뀌면 다시 측정해야 합니다.', 'The learned parameter is the distance per turn. The three-turn test was held out when fitting it. A different surface calls for fresh measurements.')}</p></>}
          </details>
          {index < 2 && <button type="button" onClick={()=>{changeStop(stops[index+1]); requestAnimationFrame(()=>questionHeading.current?.focus());}}>{titles[stops[index+1]][ko ? 0 : 1]}<ArrowRight size={16}/></button>}
          {index === 2 && <details><summary>{t('생각해 보기 · 로봇이 멈췄는데 지도 위 점이 움직일 수 있을까요?', 'Try a new case · Can the map dot move while the robot stands still?')}</summary>
            <p>{t('가능합니다. 정지한 채 새 표지판을 읽으면 센서 정보가 바뀝니다. 추정 위치가 수정되어도 실제 이동 거리는 영입니다.', 'Yes. Reading a fresh landmark changes the information available. The estimated position can be corrected even when the actual distance travelled is zero.')}</p></details>}
        </div>}
      </section>
      <noscript><p>{t('정적 예제 · 로봇이 동쪽 3 m와 북쪽 4 m를 달리면 주행 거리는 7 m, 출발점에서의 직선거리는 5 m입니다. 미끄러운 길에서 한 바퀴에 0.8 m 이동하면 다섯 바퀴의 실제 거리는 4 m입니다.', 'Worked example · Driving 3 m east and 4 m north covers 7 m and leaves the robot 5 m from its start. At 0.8 m per turn, five turns on slippery paving move it 4 m.')}</p></noscript>
      <section className="campus-reading"><h2>{t('교재에서 이어 읽기','Continue in the book')}</h2>
        <div>{readings.map(([id,k,e])=><Link key={id} href={bookPath+id+'/#lesson-opening'}>{ko?k:e}<ArrowRight size={15} aria-hidden="true"/></Link>)}</div>
        <Link href="/book/interactive/#scenes"><ArrowLeft size={16} aria-hidden="true"/>{t('장면으로 배우기 목록','Back to scene learning')}</Link>
      </section>
    </div>
  </div>;
}
