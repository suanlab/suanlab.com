import Link from 'next/link';
import { bookPath, type BookLocale, type BookText, type LearningUnitId } from '@/data/interactive-book';

type Stop = [LearningUnitId, string, string];
const trails: { question: BookText; stops: Stop[] }[] = [
  { question: { ko: '스팸 표시를 얼마나 믿을 수 있을까요?', en: 'Can you trust a spam flag?' }, stops: [
    ['numbers-ratios-units', '비율 읽기', 'Read a ratio'], ['probability-spaces-events', '어떤 메일을 셀까', 'Choose which messages count'],
    ['conditional-probability-independence', '스팸 표시 시험하기', 'Test the spam flag'], ['predictive-uncertainty-calibration', '예측 확률 확인하기', 'Check predicted chances']] },
  { question: { ko: 'AI는 틀린 예측을 어떻게 고칠까요?', en: 'How can AI correct a prediction?' }, stops: [
    ['equations-inequalities', '수직선 읽기', 'Read the number line'], ['regression-residuals-diagnostics', '예측이 빗나간 양', 'Measure a miss'],
    ['gradients', '버스 도착 예측 고치기', 'Adjust a bus prediction'], ['smoothness-learning-rate', '보폭 정하기', 'Choose a step size']] },
  { question: { ko: '휴대폰 지도는 내 이동을 어떻게 기록할까요?', en: 'How does a phone map track a walk?' }, stops: [
    ['trigonometry-coordinates', '위치 표시하기', 'Mark a location'], ['vectors-and-forces', '두 경로 걸어보기', 'Walk two routes'],
    ['kalman-position-velocity', '센서로 위치 보정하기', 'Update a position from a sensor']] },
];

export function ReadingTrails({ language }: { language: BookLocale }) {
  const ko = language === 'ko';
  return <section className="ai-reading-trails" aria-labelledby="reading-trails-title">
    <h2 id="reading-trails-title">{ko ? '궁금한 질문에서 시작하기' : 'Start with a question'}</h2>
    <div>{trails.map(trail => <article key={trail.question.en}><h3>{trail.question[language]}</h3>
      <ol>{trail.stops.map(([id, k, e]) => <li key={id}><Link href={bookPath + id + '/#lesson-opening'}>{ko ? k : e}</Link></li>)}</ol>
    </article>)}</div>
  </section>;
}
