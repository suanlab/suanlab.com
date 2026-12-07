'use client';

import { memo, useEffect, useId, useRef, useState, type KeyboardEvent, type MouseEvent } from 'react';
import { SamplePlayButton, useSamplePlayback } from './sample-playback';
import type { WorkedCase } from '@/data/learning-worked-cases';
import { differenceTex, sampleTex, sampleValue } from '@/lib/learning-sample-values';
import { LearningMath, LearningText } from './learning-math';

type Locale = 'ko' | 'en';

function Delta({ current, reference, ko }: { current: string; reference: string; ko: boolean }) {
  return <output className="ai-pair-delta" aria-live="polite" aria-atomic="true">
    {ko ? '출력 변화량' : 'Change in output'}{' '}
    <LearningMath tex={`\\Delta y = ${sampleTex(current)} - \\left(${sampleTex(reference)}\\right) = ${differenceTex(current, reference)}`} />
  </output>;
}

function WorkedFigure({ unit, example, language }: { unit: string; example: WorkedCase; language: Locale }) {
  const [reference, setReference] = useState(0);
  const playback = useSamplePlayback(example.points.length, 1);
  const { index: current, select: setCurrent } = playback;
  const caption = example[language];
  const ko = language === 'ko';
  const xs = example.points.map(([x]) => sampleValue(x));
  const ys = example.points.map(([, y]) => sampleValue(y));
  const minX = Math.min(...xs), maxX = Math.max(...xs);
  const minY = Math.min(0, ...ys), maxY = Math.max(0, ...ys);
  const px = (x: number) => 60 + 288 * (x - minX) / (maxX - minX || 1);
  const py = (y: number) => 124 - 104 * (y - minY) / (maxY - minY || 1);
  const [x, y] = example.points[current];
  const [rx, ry] = example.points[reference];
  function selectOnPlot(event: MouseEvent<SVGSVGElement>) {
    const matrix = event.currentTarget.getScreenCTM();
    if (!matrix) return;
    const hit = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const distances = xs.map((value, i) => Math.hypot(px(value) - hit.x, py(ys[i]) - hit.y));
    setCurrent(distances.indexOf(Math.min(...distances)));
  }
  function stepOnPlot(event: KeyboardEvent<SVGSVGElement>) {
    const last = xs.length - 1;
    const positions: Record<string, number> = {
      ArrowLeft: current - 1, ArrowDown: current - 1, ArrowRight: current + 1, ArrowUp: current + 1,
      Home: 0, End: last,
    };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    setCurrent(Math.max(0, Math.min(last, positions[event.key])));
  }
  return <figure id="worked-example" className="ai-worked-figure" data-worked-unit={unit}>
    <figcaption><LearningText text={caption.story} /></figcaption>
    <div className="ai-worked-axes"><LearningText text={caption.output} /></div>
    <svg className="ai-worked-plot" viewBox="0 0 380 155" role="slider" tabIndex={0}
      aria-label={ko ? '비교할 점 선택' : 'Select a comparison point'}
      aria-valuemin={1} aria-valuemax={xs.length} aria-valuenow={current + 1}
      aria-valuetext={`${caption.input} ${x}, ${caption.output} ${y}`}
      onClick={selectOnPlot} onKeyDown={stepOnPlot}>
      <path className="ai-worked-axis" d={`M50 12V130 M50 ${py(0)}H360`} />
      <text x="44" y={py(0) + 4} textAnchor="end">0</text>
      {[minY, maxY].filter(v => v !== 0).map(v => <text key={v} x="44" y={py(v) + 4} textAnchor="end">{example.points[ys.indexOf(v)][1]}</text>)}
      <text x={px(minX)} y="148" textAnchor="middle">{example.points[xs.indexOf(minX)][0]}</text>
      <text x={px(maxX)} y="148" textAnchor="middle">{example.points[xs.indexOf(maxX)][0]}</text>
      {ys.map((v, i) => <g key={example.points[i][0]}>
        <path className="ai-worked-stem" d={`M${px(xs[i])} ${py(0)}V${py(v)}`} />
        <circle className="ai-worked-dot" cx={px(xs[i])} cy={py(v)} r="4" />
      </g>)}
      <circle className="ai-worked-reference" cx={px(xs[reference])} cy={py(ys[reference])} r="10" />
      <circle key={current} className="ai-worked-selected" cx={px(xs[current])} cy={py(ys[current])} r="6" />
    </svg>
    <div className="ai-worked-axes ai-worked-x"><LearningText text={caption.input} /></div>
    <div className="ai-worked-controls" role="group" aria-label={caption.input}>
      {example.points.map(([value], index) => <button type="button" key={value} aria-label={(ko ? '입력값 ' : 'Input ') + value} aria-pressed={index === current} onClick={() => setCurrent(index)}>
        <LearningMath tex={sampleTex(value)} />
      </button>)}
      <SamplePlayButton playback={playback} ko={ko} />
    </div>
    <output className="ai-worked-reading" aria-live="polite">
      <LearningText text={caption.output} />{' '}<LearningMath tex={sampleTex(y)} />
    </output>
    <details className="ai-worked-rule">
      <summary>{ko ? '두 점 비교와 계산식 보기' : 'Compare two points and see the calculation'}</summary>
      <div className="ai-worked-legend">
        <span>○ {ko ? '기준' : 'Reference'} <LearningMath tex={`(${sampleTex(rx)},${sampleTex(ry)})`} /></span>
        <span>● {ko ? '선택' : 'Selected'} <LearningMath tex={`(${sampleTex(x)},${sampleTex(y)})`} /></span>
        <button className="ai-compare-button" type="button" onClick={() => setReference(current)}>{ko ? '선택한 점을 기준으로 고정' : 'Use selected point as reference'}</button>
      </div>
      <Delta current={y} reference={ry} ko={ko} />
      <LearningMath tex={example.tex} display label={ko ? '예제 계산식' : 'Worked example equation'} />
    </details>
  </figure>;
}

// Preserve manuscript nodes, including the trigger that receives focus when a dialog closes.
const Markup = memo(function Markup({ html }: { html: string }) {
  return <div className="ai-prose" dangerouslySetInnerHTML={{ __html: html }} />;
});

function readableLabel(element: Element) {
  const copy = element.cloneNode(true) as Element;
  for (const formula of copy.querySelectorAll('.katex')) {
    formula.replaceWith(formula.querySelector('annotation')?.textContent ?? '');
  }
  return copy.textContent?.trim() ?? '';
}

interface TableSeries { titleHtml: string; rows: { label: string; mathLabelHtml?: string; value: string }[] }

function RowComparison({ series, ko }: { series: TableSeries; ko: boolean }) {
  const [reference, setReference] = useState(0);
  const playback = useSamplePlayback(series.rows.length, 1);
  const { index: current, select: setCurrent } = playback;
  const values = series.rows.map(r => sampleValue(r.value));
  const low = Math.min(0, ...values), high = Math.max(0, ...values);
  const position = (n: number) => 100 * (n - low) / (high - low || 1);
  const origin = position(0);
  function row(index: number, update: (n: number) => void, label: string) {
    const end = position(values[index]);
    return <div className="ai-pair-row"><label>{label}
      <select value={index} onChange={event => update(Number(event.target.value))}>
        {series.rows.map((r, i) => <option value={i} key={i}>{r.mathLabelHtml ? (ko ? '행 ' : 'Row ') + (i + 1) : r.label}</option>)}
      </select>
    </label>
      {series.rows[index].mathLabelHtml && <span dangerouslySetInnerHTML={{ __html: series.rows[index].mathLabelHtml! }} />}
      <div className="ai-pair-reading">
      <span className="ai-chart-track" aria-hidden="true">
        <i className="ai-chart-zero" style={{ left: origin + '%' }} />
        <i className="ai-chart-bar" style={{ left: Math.min(origin, end) + '%', width: Math.abs(end - origin) + '%' }} />
      </span>
      <LearningMath tex={sampleTex(series.rows[index].value)} />
    </div></div>;
  }
  return <>
    {row(reference, setReference, ko ? '기준 행' : 'Reference row')}
    {row(current, setCurrent, ko ? '비교 행' : 'Comparison row')}
    <SamplePlayButton playback={playback} ko={ko} />
    <Delta current={series.rows[current].value} reference={series.rows[reference].value} ko={ko} />
  </>;
}

function revealDetails(target: Element) {
  let disclosure = target.closest('details');
  let opened = false;
  while (disclosure) {
    if (!disclosure.open) {
      disclosure.open = true;
      opened = true;
    }
    disclosure = disclosure.parentElement?.closest('details') ?? null;
  }
  return opened;
}

export default function ReaderProse({ unit, html, language, workedCase }: { unit: string; html: string; language: Locale; workedCase?: WorkedCase }) {
  const [series, setSeries] = useState<TableSeries | null>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const heading = useId();
  const ko = language === 'ko';
  const manuscript = useRef<HTMLDivElement>(null);
  useEffect(() => {
    function revealFragment() {
      let id: string;
      try { id = decodeURIComponent(window.location.hash.slice(1)); } catch { return; }
      const target = id && document.getElementById(id);
      if (target && revealDetails(target)) target.scrollIntoView({ block: 'start' });
    }
    // Clicking the current fragment a second time does not fire hashchange.
    function followSameFragment(event: globalThis.MouseEvent) {
      const link = event.target instanceof Element && event.target.closest('a[href^="#"]');
      if (link && link.getAttribute('href') === window.location.hash) revealFragment();
    }
    const printSections = new Set<HTMLDetailsElement>();
    function expandForPrint() {
      for (const section of manuscript.current?.querySelectorAll<HTMLDetailsElement>('.ai-reading-section:not([open])') ?? []) {
        printSections.add(section);
        section.open = true;
      }
    }
    function restoreAfterPrint() {
      for (const section of printSections) section.open = false;
      printSections.clear();
    }
    revealFragment();
    window.addEventListener('beforeprint', expandForPrint);
    window.addEventListener('afterprint', restoreAfterPrint);
    window.addEventListener('hashchange', revealFragment);
    document.addEventListener('click', followSameFragment);
    return () => {
      window.removeEventListener('beforeprint', expandForPrint);
      window.removeEventListener('afterprint', restoreAfterPrint);
      window.removeEventListener('hashchange', revealFragment);
      document.removeEventListener('click', followSameFragment);
    };
  }, [unit, language]);
  function showFirstChart() {
    const chart = manuscript.current?.querySelector<HTMLDetailsElement>('.ai-table-figure');
    if (!chart) return;
    revealDetails(chart);
    chart.querySelector('summary')?.focus({ preventScroll: true });
    chart.scrollIntoView({ block: 'start' });
  }
  function openSeries(event: MouseEvent<HTMLDivElement>) {
    if (!(event.target instanceof Element)) return;
    const column = event.target.closest('button.ai-compare-button')?.closest('.ai-table-figure details');
    const summary = column?.querySelector('summary');
    if (!column || !summary) return;
    const rows = Array.from(column.querySelectorAll<HTMLElement>('li[data-value]'), li => {
      const label = li.firstElementChild!;
      return { label: readableLabel(label), mathLabelHtml: label.querySelector('.katex') ? label.innerHTML : undefined, value: li.dataset.value! };
    });
    if (rows.length < 2) return;
    setSeries({ titleHtml: summary.innerHTML, rows });
    dialog.current?.showModal();
  }
  return <>
    <div ref={manuscript} className="ai-unit-manuscript" onClick={openSeries}>
      {workedCase
        ? <WorkedFigure unit={unit} example={workedCase} language={language} />
        : <button type="button" className="ai-compare-button ai-first-chart" onClick={showFirstChart}>{ko ? '첫 번째 표를 그래프로 펼쳐 보기' : 'Open the first table as a graph'}</button>}
      <Markup html={html} />
    </div>
    <dialog className="ai-scene-dialog ai-pair-dialog" aria-labelledby={heading} ref={dialog} onClose={() => setSeries(null)}>
      <h2 id={heading}>{ko ? '두 행 비교' : 'Compare two rows'} · {series && <span dangerouslySetInnerHTML={{ __html: series.titleHtml }} />}</h2>
      {series && <RowComparison series={series} ko={ko} />}
      <button type="button" className="ai-compare-button" onClick={() => dialog.current?.close()}>{ko ? '닫기' : 'Close'}</button>
    </dialog>
  </>;
}
