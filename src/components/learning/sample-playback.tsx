'use client';

import { useEffect, useRef, useState } from 'react';
import { useSiteMotion } from '@/components/motion/motion-provider';

export function useSamplePlayback(count: number, initial: number, interval = 1150) {
  const { canAnimate } = useSiteMotion();
  const [index, setIndex] = useState(initial);
  const [playing, setPlaying] = useState(false);
  const button = useRef<HTMLButtonElement>(null);
  const started = useRef(false);

  useEffect(() => {
    if (!playing) return;
    const element = button.current;
    const stop = () => setPlaying(false);
    if (!element || index >= count - 1 || !canAnimate || document.hidden) {
      stop();
      return;
    }
    const timer = window.setTimeout(() => setIndex(index + 1), interval);
    const onVisibility = () => { if (document.hidden) stop(); };
    const observer = window.IntersectionObserver && new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) stop();
    });
    observer?.observe(element.closest('figure, dialog, .ai-domain-grid') ?? element);
    document.addEventListener('visibilitychange', onVisibility);
    window.addEventListener('beforeprint', stop);
    return () => {
      window.clearTimeout(timer);
      observer?.disconnect();
      document.removeEventListener('visibilitychange', onVisibility);
      window.removeEventListener('beforeprint', stop);
    };
  }, [index, playing, count, interval, canAnimate]);

  function select(next: number) {
    setPlaying(false);
    started.current = true;
    setIndex(next);
  }
  function toggle() {
    if (!canAnimate) return;
    if (!playing && (!started.current || index === count - 1)) setIndex(0);
    started.current = true;
    setPlaying(!playing);
  }
  return { index, select, playing, toggle, button };
}

export function SamplePlayButton({ playback, ko, className = 'ai-compare-button ai-sample-play' }: { playback: ReturnType<typeof useSamplePlayback>; ko: boolean; className?: string }) {
  return <button type="button" className={className} ref={playback.button} onClick={playback.toggle}>
    {playback.playing ? (ko ? '일시 정지' : 'Pause') : (ko ? '순서대로 재생' : 'Play in order')}
  </button>;
}
