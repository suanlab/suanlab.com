'use client';

import { useEffect, useRef } from 'react';
import { MotionControls, useSiteMotion } from '@/components/motion/motion-provider';
import { drawIllustration, drawInlineGraph } from './graph-drawing';

const selector = 'svg[viewBox], img[src^="/assets/learning/"], .scalar-gibbs-axes canvas';

async function draw(graph: Element, signal: AbortSignal) {
  if (graph instanceof HTMLImageElement) return drawIllustration(graph, signal);
  if (graph instanceof SVGSVGElement) return drawInlineGraph(graph, signal);
  // Reveal the computed Gibbs samples from left to right along their x-coordinate.
  const sweep = graph.animate([{ clipPath: 'inset(0 100% 0 0)' }, { clipPath: 'inset(0 0 0 0)' }], 850);
  const stop = () => sweep.cancel();
  signal.addEventListener('abort', stop, { once: true });
  try { await sweep.finished; }
  finally { signal.removeEventListener('abort', stop); }
}

export default function ChapterGraphMotion({ ko, unit }: { ko: boolean; unit: string }) {
  const control = useRef<HTMLDivElement>(null);
  const { canAnimate } = useSiteMotion();
  useEffect(() => {
    const reader = control.current?.closest('.ai-reader');
    if (!reader || !canAnimate || !window.IntersectionObserver || !Element.prototype.animate) return;
    const print = window.matchMedia('print');
    const active = new Map<Element, AbortController>();
    function stop(graph: Element) {
      active.get(graph)?.abort();
      active.delete(graph);
    }
    const seen = new WeakSet<Element>();
    const observer = new IntersectionObserver(entries => {
      for (const { target, isIntersecting, intersectionRatio } of entries) {
        if (!isIntersecting) { stop(target); continue; }
        if (intersectionRatio < .15 || seen.has(target) || document.hidden || print.matches) continue;
        seen.add(target);
        const controller = new AbortController();
        active.set(target, controller);
        void draw(target, controller.signal)
          .then(drawn => { if (drawn === false) seen.delete(target); })
          .catch(() => { /* On cancellation or a failed image load the full graph stays available. */ })
          .finally(() => { active.delete(target); observer.unobserve(target); });
      }
    }, { threshold: [0, .15] });
    function register(node: Element) {
      const matches = node.matches(selector) ? [node] : node.querySelectorAll(selector);
      for (const graph of matches) {
        if (!graph.closest('#lesson-opening, .ai-reader-flow') ||
            graph.closest('.katex, .lucide, .ai-worked-figure')) continue;
        if (!seen.has(graph)) observer.observe(graph);
      }
    }
    register(reader);
    const changes = new MutationObserver(records => {
      for (const record of records) {
        const svg = record.target instanceof Element && record.target.closest('svg');
        if (svg) {
          // A worker may populate an empty set of axes after it reaches the viewport.
          if (!seen.has(svg) && Array.from(record.addedNodes).some(n => n instanceof SVGGraphicsElement)) register(svg);
          continue;
        }
        if (record.target instanceof Element && record.target.closest('.katex')) continue;
        for (const node of record.removedNodes) {
          if (!(node instanceof Element)) continue;
          const graphs = node.matches(selector) ? [node] : node.querySelectorAll(selector);
          for (const graph of graphs) { observer.unobserve(graph); stop(graph); }
        }
        for (const node of record.addedNodes) if (node instanceof Element) register(node);
      }
    });
    changes.observe(reader, { subtree: true, childList: true });
    function stopAll() { active.forEach((_, graph) => stop(graph)); }
    function visibility() {
      if (document.hidden) stopAll();
      else { observer.disconnect(); register(reader!); }
    }
    document.addEventListener('visibilitychange', visibility);
    window.addEventListener('beforeprint', stopAll);
    return () => {
      changes.disconnect(); observer.disconnect(); stopAll();
      document.removeEventListener('visibilitychange', visibility);
      window.removeEventListener('beforeprint', stopAll);
    };
  }, [canAnimate, ko, unit]);

  return <div ref={control} className="ai-graph-motion-option"><MotionControls /></div>;
}
