'use client';

import { useEffect, useRef, useState } from 'react';
import { Button } from '@/components/ui/button';

type Scene = {
  heading: string;
  element: Element;
  context?: Element;
  symbols: Set<string>;
};

function identifierNames(element: Element) {
  // KaTeX can emit sentence punctuation as an mi element too.
  return new Set(Array.from(element.querySelectorAll('math mi'), node => node.textContent ?? '')
    .filter(name => /^\p{L}[\p{L}\p{M}]*$/u.test(name)));
}

function collectScenes(prose: Element) {
  const scenes: Scene[] = [];
  let heading = '';
  for (const element of prose.querySelectorAll('h2, h3, .katex-display, img')) {
    if (element.matches('h2, h3')) {
      heading = element.textContent ?? '';
      continue;
    }
    const block = element.closest('p, .ai-manuscript-figure') ?? element;
    const context = block.previousElementSibling;
    const symbols = identifierNames(element);
    scenes.push({
      heading, element, symbols,
      context: context?.matches('p') && !context.querySelector('img, .katex-display') ? context : undefined,
    });
  }
  return scenes;
}

// Every fragment comes from the same authored, statically rendered chapter.
function sceneMarkup(scene: Scene, common: Set<string>) {
  const figure = scene.element.cloneNode(true) as Element;
  // KaTeX groups simple Latin identifiers in spans. Only mark exact glyphs
  // also present as MathML identifiers in both equations.
  for (const glyph of figure.querySelectorAll('.katex-html .mord')) {
    if (!glyph.children.length && common.has(glyph.textContent ?? '')) glyph.classList.add('ai-shared-symbol');
  }
  return figure.outerHTML;
}

// A glyph that occurs twice has no unique visual destination.
function uniqueGlyphs(figure: Element) {
  const identifiers = identifierNames(figure);
  const matches = new Map<string, HTMLElement | null>();
  for (const node of figure.querySelectorAll<HTMLElement>('.katex-html .mord')) {
    const symbol = node.textContent;
    if (node.children.length || !symbol || !identifiers.has(symbol)) continue;
    matches.set(symbol, matches.has(symbol) ? null : node);
  }
  return matches;
}

export default function ManuscriptScenes({ language }: { language: 'ko' | 'en' }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [scenes, setScenes] = useState<Scene[]>([]);
  const [index, setIndex] = useState(0);
  const [pinned, setPinned] = useState<number | null>(null);
  const previousPositions = useRef(new Map<string, DOMRect>());
  const ko = language === 'ko';
  function moveTo(next: number) {
    const previous = dialog.current?.querySelector('.ai-manuscript-frame:last-child .ai-frame-figure');
    previousPositions.current.clear();
    if (previous && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      for (const [symbol, glyph] of uniqueGlyphs(previous)) {
        if (glyph) previousPositions.current.set(symbol, glyph.getBoundingClientRect());
      }
    }
    setIndex(next);
  }
  useEffect(() => {
    const next = dialog.current?.querySelector('.ai-manuscript-frame:last-child .ai-frame-figure');
    const animations: Animation[] = [];
    if (next && previousPositions.current.size && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
      for (const [symbol, glyph] of uniqueGlyphs(next)) {
        const old = previousPositions.current.get(symbol);
        if (!glyph || !old) continue;
        const rect = glyph.getBoundingClientRect();
        const dx = old.left - rect.left, dy = old.top - rect.top;
        // Keep the transition inside the equation when the page layout changes.
        if (Math.hypot(dx, dy) > 180) continue;
        glyph.style.display = 'inline-block';
        animations.push(glyph.animate([
          { transform: `translate(${dx}px, ${dy}px)`, color: 'var(--learning-blue)' },
          { transform: 'translate(0, 0)' },
        ], { duration: 520, easing: 'ease-out' }));
      }
    }
    previousPositions.current.clear();
    return () => animations.forEach(animation => animation.cancel());
  }, [index]);
  const open = () => {
    const prose = dialog.current?.closest('article')?.querySelector('.ai-prose');
    if (!prose) return;
    const frames = collectScenes(prose);
    if (!frames.length) return;
    setScenes(frames);
    setIndex(0);
    setPinned(null);
    dialog.current?.showModal();
  };
  const current = scenes[index];
  const reference = pinned === null ? undefined : scenes[pinned];
  const common = new Set(reference && current ? [...reference.symbols].filter(s => current.symbols.has(s)) : []);
  function panel(scene: Scene, position: number, label: string) {
    return <section className="ai-manuscript-frame" key={label + position}>
      <small>{label} · {position + 1} / {scenes.length}</small>
      <h3>{scene.heading}</h3>
      <div className="ai-frame-figure" dangerouslySetInnerHTML={{ __html: sceneMarkup(scene, common) }} />
      {scene.context && <div className="ai-frame-context" dangerouslySetInnerHTML={{ __html: scene.context.innerHTML }} />}
    </section>;
  }
  return <>
    <Button type="button" variant="outline" onClick={open}>{ko ? '본문 수식·그림 비교하기' : 'Explore equations and figures'}</Button>
    <dialog ref={dialog} className="ai-scene-dialog" aria-label={ko ? '본문 수식과 그림' : 'Chapter equations and figures'}>
      <div className="ai-scene-controls"><h2>{ko ? '수식과 그림' : 'Equations and figures'}</h2>
        <Button type="button" variant="outline" onClick={() => dialog.current?.close()}>{ko ? '닫기' : 'Close'}</Button>
      </div>
      {current && <>
        <div className="ai-scene-controls">
          <Button type="button" variant="outline" disabled={!index} onClick={() => moveTo(index - 1)}>{ko ? '이전' : 'Previous'}</Button>
          <label>{ko ? '장면 ' : 'Scene '}<select value={index} onChange={e => moveTo(Number(e.target.value))}>{scenes.map((scene, i) => <option key={i} value={i}>{i + 1}. {scene.heading}</option>)}</select></label>
          <Button type="button" variant="outline" disabled={index === scenes.length - 1} onClick={() => moveTo(index + 1)}>{ko ? '다음' : 'Next'}</Button>
          {scenes.length > 1 && <Button type="button" variant="outline" onClick={() => {
            if (reference) setPinned(null);
            else { setPinned(index); setIndex(index < scenes.length - 1 ? index + 1 : index - 1); }
          }}>{reference ? (ko ? '비교 종료' : 'End comparison') : (ko ? '이 장면 고정하고 비교' : 'Pin and compare')}</Button>}
        </div>
        <div className="ai-scene-panels" aria-live="polite">
          {reference && panel(reference, pinned!, ko ? '고정한 장면' : 'Pinned scene')}
          {panel(current, index, ko ? '현재 장면' : 'Current scene')}
        </div>
        {reference && common.size > 0 && <p>{ko ? '두 식에 함께 쓰인 기호' : 'Symbols in both equations'} · {[...common].join(', ')}</p>}
      </>}
    </dialog>
  </>;
}
