'use client';

import { useEffect, useRef, useState } from 'react';
import Link from 'next/link';
import { ChevronDown, List } from 'lucide-react';
import { bookPath } from '@/data/interactive-book';
import type { FirstReadingPath, LearningHeading } from '@/lib/learning-content';

const wideLayout = '(min-width: 78rem)';

export default function LessonContents({ outline, ko, readingPath, openingLab }: {
  outline: LearningHeading[];
  ko: boolean;
  openingLab: boolean;
  readingPath?: FirstReadingPath;
}) {
  const menu = useRef<HTMLDetailsElement>(null);
  const [current, setCurrent] = useState('lesson-opening');
  const previousOutline = useRef(outline);
  const previousPath = useRef(readingPath);

  useEffect(() => {
    const element = menu.current;
    if (!element) return;
    const wide = window.matchMedia(wideLayout);
    const setLayout = () => { element.open = wide.matches; };
    setLayout();
    wide.addEventListener('change', setLayout);
    return () => wide.removeEventListener('change', setLayout);
  }, []);

  useEffect(() => {
    const element = menu.current;
    if (!element) return;
    const previous = previousOutline.current;
    const priorPath = previousPath.current;
    previousOutline.current = outline;
    previousPath.current = readingPath;
    if (previous !== outline && location.hash) {
      const index = previous.findIndex(h => '#' + encodeURIComponent(h.id) === location.hash);
      if (index >= 0 && !document.getElementById(previous[index].id)) {
        // Some translations divide the manuscript into a different number of sections.
        const role = (['undergrad', 'research'] as const).find(key => priorPath?.[key] === previous[index].id);
        const next = role && readingPath ? readingPath[role] : previous.length === outline.length ? outline[index].id : 'theory';
        location.replace('#' + encodeURIComponent(next));
      }
    }
    const links = Array.from(element.querySelectorAll<HTMLAnchorElement>('a[href^="#"]'));
    const ids = links.map(link => decodeURIComponent(link.hash.slice(1)));
    const body = element.closest('.ai-reader-layout')?.querySelector('.ai-reader-body');
    let frame = 0;
    function update() {
      frame = 0;
      const opening = document.getElementById('lesson-opening');
      if (!opening) return;
      const offset = parseFloat(getComputedStyle(opening).scrollMarginTop) + 2;
      let id = 'lesson-opening';
      for (const sectionId of ids) {
        const rect = document.getElementById(sectionId)?.getBoundingClientRect();
        if (rect && rect.height > 0 && rect.top <= offset) id = sectionId;
      }
      setCurrent(id);
    }
    function schedule() { if (!frame) frame = requestAnimationFrame(update); }
    const resize = new ResizeObserver(schedule);
    if (body) resize.observe(body);
    schedule();
    window.addEventListener('scroll', schedule, { passive: true });
    window.addEventListener('resize', schedule);
    return () => {
      window.removeEventListener('scroll', schedule);
      window.removeEventListener('resize', schedule);
      resize.disconnect();
      cancelAnimationFrame(frame);
    };
  }, [outline, openingLab, readingPath]);

  useEffect(() => {
    const nav = menu.current?.querySelector('nav');
    const item = nav?.querySelector('[aria-current="location"]');
    if (!nav || !item || !menu.current?.open || !window.matchMedia(wideLayout).matches || nav.matches(':hover, :focus-within')) return;
    const bounds = nav.getBoundingClientRect(), active = item.getBoundingClientRect();
    if (active.top < bounds.top) nav.scrollTop += active.top - bounds.top;
    else if (active.bottom > bounds.bottom) nav.scrollTop += active.bottom - bounds.bottom;
  }, [current]);

  function link(id: string, title: string) {
    return <a href={`#${encodeURIComponent(id)}`} aria-current={id === current ? 'location' : undefined}
      onClick={event => {
        if (menu.current && !window.matchMedia(wideLayout).matches &&
            !event.metaKey && !event.ctrlKey && !event.shiftKey && !event.altKey) menu.current.open = false;
      }}>{title}</a>;
  }
  const lab = <li>{link('experiment', ko ? '인터랙티브 실험' : 'Interactive lab')}</li>;
  return <details ref={menu} className="ai-lesson-contents">
    <summary title={ko ? '단원 목차' : 'Lesson contents'}><List size={18} aria-hidden="true" /><span>{ko ? '단원 목차' : 'Lesson contents'}</span><ChevronDown size={16} aria-hidden="true" /></summary>
    <nav aria-label={ko ? '단원 목차' : 'Lesson contents'}>
      <ol>
        <li>{link('lesson-opening', ko ? '단원 도입' : 'Introduction')}</li>
        <li>{link('visual-intuition', ko ? '개념도' : 'Concept diagram')}</li>
        {openingLab && lab}
        <li>{link('visual-example', ko ? '기초 예제 복습' : 'Domain warm-up')}</li>
        <li>{link('theory', ko ? '본문 읽기' : 'Read the chapter')}
          <ol>{outline.map(({ id, title }) => <li key={id}>{link(id, title)}</li>)}</ol>
        </li>
        {!openingLab && lab}
        <li>{link('check', ko ? '확인 문제' : 'Practice')}</li>
      </ol>
      <Link className="ai-contents-book-link" href={bookPath + '#course-contents'}>{ko ? '전체 과정 목차' : 'Full course contents'}</Link>
    </nav>
  </details>;
}
