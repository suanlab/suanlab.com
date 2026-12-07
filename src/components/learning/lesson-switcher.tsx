'use client';

import { useEffect, useId, useRef, useState } from 'react';
import Link from 'next/link';
import { ArrowRight, LibraryBig, X } from 'lucide-react';
import { bookPath, type LearningUnitId } from '@/data/interactive-book';
import { domainById, domainUnits, learningLocation, learningPaths, unitById } from '@/data/learning-paths';

export default function LessonSwitcher({ unitId, language }: { unitId: LearningUnitId; language: 'ko' | 'en' }) {
  const home = learningLocation(unitId);
  const homeDomain = home?.domain.id ?? learningPaths[0].domainIds[0];
  const [domainId, setDomainId] = useState(homeDomain);
  const [open, setOpen] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const course = useRef<HTMLSelectElement>(null);
  const lessons = useRef<HTMLUListElement>(null);
  const id = useId();
  const ko = language === 'ko';
  const title = ko ? '단원 이동' : 'Browse lessons';
  const path = learningPaths.find(item => item.domainIds.includes(domainId))!;

  useEffect(() => {
    if (!open) return;
    dialog.current?.showModal();
    course.current?.focus();
    const list = lessons.current;
    const current = list?.querySelector<HTMLAnchorElement>('[aria-current="page"]');
    if (list && current) list.scrollTop = current.offsetTop - (list.clientHeight - current.offsetHeight) / 2;
  }, [open]);

  return <>
    <button type="button" className="ai-switch-trigger" aria-haspopup="dialog" aria-controls={id}
      title={title} onClick={() => { setDomainId(homeDomain); setOpen(true); }}>
      <LibraryBig size={18} aria-hidden="true" /><span>{title}</span>
    </button>
    <dialog ref={dialog} id={id} className="ai-lesson-switcher" aria-labelledby={id + '-title'} onClose={() => setOpen(false)}>
      <header><h2 id={id + '-title'}>{ko ? '과정과 단원 선택' : 'Choose a path and lesson'}</h2>
        <button type="button" aria-label={ko ? '닫기' : 'Close'} onClick={() => dialog.current?.close()}><X size={20} aria-hidden="true" /></button>
      </header>
      {open && <>
        <div className="ai-switch-fields">
          <label>{ko ? '과정' : 'Path'}
            <select ref={course} value={path.id} onChange={event => setDomainId(learningPaths.find(item => item.id === event.target.value)!.domainIds[0])}>
              {learningPaths.map(item => <option key={item.id} value={item.id}>{item.title[language]}</option>)}
            </select>
          </label>
          <label>{ko ? '영역' : 'Domain'}
            <select value={domainId} onChange={event => setDomainId(event.target.value)}>
              {path.domainIds.map(id => <option key={id} value={id}>{domainById.get(id)!.title[language]}</option>)}
            </select>
          </label>
        </div>
        <ul key={domainId} ref={lessons} className="ai-switch-lessons" aria-label={ko ? '선택한 영역의 단원' : 'Lessons in the selected domain'}>
          {domainUnits(domainId).map(id => <li key={id}>
            <Link href={bookPath + id + '/'} prefetch={false} aria-current={id === unitId ? 'page' : undefined}
              onClick={event => {
                if (!event.ctrlKey && !event.metaKey && !event.shiftKey && !event.altKey) {
                  if (id === unitId) event.preventDefault();
                  dialog.current?.close();
                }
              }}>
              <span>{unitById.get(id)!.title[language]}</span>
              {id === unitId ? <small>{ko ? '읽는 중' : 'Reading'}</small> : <ArrowRight size={16} aria-hidden="true" />}
            </Link>
          </li>)}
        </ul>
        <footer><Link href={bookPath + '#course-contents'}>{ko ? '전체 과정 목차' : 'Full course contents'}<ArrowRight size={15} aria-hidden="true" /></Link></footer>
      </>}
    </dialog>
  </>;
}
