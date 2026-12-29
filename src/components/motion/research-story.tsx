'use client';

import { useEffect, useId, useRef, useState } from 'react';
import Link from 'next/link';
import { ArrowUpRight, Database, Network, ScanLine, Sparkles } from 'lucide-react';
import { useLanguage } from '@/components/language-provider';
import { useSceneActivity } from './use-scene-activity';

const stages = [
  { id: 'data', label: 'DATA', icon: Database, x: 95, y: 90, title: ['데이터에서 질문을 찾고', 'Start with data and questions'], description: ['텍스트·이미지·음성·시공간 데이터의 구조와 맥락을 살펴봅니다.', 'Explore the structure and context of text, images, audio and spatiotemporal data.'], detail: ['입력 · 데이터 품질 · 문제 정의', 'Inputs · Data quality · Problem definition'] },
  { id: 'models', label: 'MODELS', icon: Network, x: 325, y: 90, title: ['모델과 지식을 연결하고', 'Connect models and knowledge'], description: ['신경망, 언어 모델, 검색 증강 생성과 에이전트로 문제 해결 방법을 설계합니다.', 'Design approaches with neural networks, language models, retrieval and agents.'], detail: ['표현 · 검색 · 추론', 'Representations · Retrieval · Reasoning'] },
  { id: 'evidence', label: 'EVIDENCE', icon: ScanLine, x: 325, y: 280, title: ['실험과 근거로 검증하고', 'Evaluate against evidence'], description: ['벤치마크와 실험을 통해 성능, 한계와 재현 가능성을 확인합니다.', 'Use benchmarks and experiments to examine performance, limitations and reproducibility.'], detail: ['실험 · 평가 · 재현성', 'Experiments · Evaluation · Reproducibility'] },
  { id: 'impact', label: 'IMPACT', icon: Sparkles, x: 95, y: 280, title: ['실제 가치와 배움으로', 'Bring research into practice'], description: ['논문, 응용 프로젝트와 공개 교육 자료로 연구 결과를 나눕니다.', 'Share research through papers, applied projects and open educational resources.'], detail: ['논문 · 시스템 · 교육', 'Papers · Systems · Education'] },
];

function ProcessGraphic({ active }: { active: number }) {
  const gradient = `process-${useId().replace(/:/g, '')}`;
  return <svg aria-hidden="true" focusable="false" viewBox="0 0 420 360" className="mx-auto w-full max-w-md" fill="none">
    <defs><linearGradient id={gradient}><stop stopColor="#0891b2" /><stop offset="1" stopColor="#8b5cf6" /></linearGradient></defs>
    {[74, 112, 150].map(radius => <circle key={radius} cx="210" cy="180" r={radius} stroke="currentColor" className="text-border" strokeDasharray={radius === 150 ? '2 10' : undefined} />)}
    {stages.map((stage, index) => {
      const next = stages[(index + 1) % stages.length];
      const d = `M${stage.x} ${stage.y} Q210 180 ${next.x} ${next.y}`;
      return <g key={stage.id}>
        <path d={d} stroke="currentColor" className="text-border" strokeWidth="1.5" />
        <path d={d} className="story-edge" pathLength="1" stroke={`url(#${gradient})`} strokeWidth="2" strokeDasharray="1" strokeDashoffset={index < active ? 0 : 1} />
        {index === active && <path d={d} className="story-signal" pathLength="100" stroke={`url(#${gradient})`} strokeWidth="3" strokeLinecap="round" strokeDasharray="5 95" />}
      </g>;
    })}
    <circle cx="210" cy="180" r="45" className="fill-background" stroke={`url(#${gradient})`} />
    <text x="210" y="177" textAnchor="middle" fill="currentColor" className="text-foreground" fontSize="13" fontWeight="600">SUANLAB</text>
    <text x="210" y="194" textAnchor="middle" fill="currentColor" className="text-muted-foreground" fontSize="8" letterSpacing="2">RESEARCH FLOW</text>
    {stages.map((stage, index) => <g key={stage.id} className="story-node" opacity={active === index ? 1 : .65}>
      <circle cx={stage.x} cy={stage.y} r={active === index ? 30 : 25} className="fill-background" stroke={active === index ? `url(#${gradient})` : 'currentColor'} strokeWidth={active === index ? 2 : 1} />
      <text x={stage.x} y={stage.y + 4} textAnchor="middle" fill="currentColor" fontSize="12" className="text-primary" fontWeight="600">0{index + 1}</text>
      <text x={stage.x} y={stage.y + 48} textAnchor="middle" fill="currentColor" className="text-foreground" fontSize="10" letterSpacing="1.5">{stage.label}</text>
    </g>)}
  </svg>;
}

export function ResearchStory({ compact = false }: { compact?: boolean }) {
  const { language } = useLanguage();
  const lang = language === 'ko' ? 0 : 1;
  const [active, setActive] = useState(0);
  const ref = useRef<HTMLElement>(null);
  const running = useSceneActivity(ref);
  useEffect(() => {
    if (compact || !ref.current || !('IntersectionObserver' in window)) return;
    // Several steps fit on screen together. Only highlight the step crossing the middle.
    const observer = new IntersectionObserver(entries => {
      const visible = entries.find(entry => entry.isIntersecting);
      if (visible) setActive(Number((visible.target as HTMLElement).dataset.storyStep));
    }, { rootMargin: '-49.75% 0px -49.75%' });
    ref.current.querySelectorAll('[data-story-step]').forEach(step => observer.observe(step));
    return () => observer.disconnect();
  }, [compact]);

  if (!compact) {
    return (
      <section ref={ref} id="research-process" aria-labelledby="research-process-title" data-research-story="full"
        data-motion={running ? 'running' : 'paused'} className="research-story scroll-mt-[max(4rem,50vh-13rem)] border-y py-7 md:py-9 lg:scroll-mt-[max(4rem,50vh-9rem)]">
        <div className="container max-sm:px-5">
          <div className="mb-5 flex flex-wrap items-center justify-between gap-x-5 gap-y-2">
            <h2 id="research-process-title" className="text-2xl font-bold tracking-tight md:text-3xl">
              {language === 'ko' ? '연구 과정' : 'Research process'}
            </h2>
            <div className="flex gap-4 text-sm font-medium text-primary sm:gap-6">
              <Link href="/project/" className="inline-flex items-center gap-1 py-2 hover:underline">
                {language === 'ko' ? '프로젝트' : 'Projects'}<ArrowUpRight aria-hidden="true" className="h-4 w-4" />
              </Link>
              <Link href="/publication/" className="inline-flex items-center gap-1 py-2 hover:underline">
                {language === 'ko' ? '논문' : 'Publications'}<ArrowUpRight aria-hidden="true" className="h-4 w-4" />
              </Link>
            </div>
          </div>
          <div className="grid items-center gap-4 lg:grid-cols-[2fr_3fr] lg:gap-8">
            <div>
              <div className="mx-auto hidden max-w-sm lg:block">
                <ProcessGraphic active={active} />
              </div>
              <nav aria-label={language === 'ko' ? '연구 단계' : 'Research stages'}
                className="mx-auto flex max-w-sm items-center justify-between border-b">
                {stages.map((stage, index) => (
                  <a key={stage.id} href={`#research-process-${stage.id}`}
                    onClick={() => setActive(index)} aria-current={active === index ? 'step' : undefined}
                    className="-mb-px border-b-2 border-transparent px-1 py-3 font-mono text-xs font-medium tracking-wide text-muted-foreground hover:text-primary aria-[current=step]:border-primary aria-[current=step]:text-primary sm:px-3">
                    {stage.label}
                  </a>
                ))}
              </nav>
            </div>
            <div className="space-y-2.5">
              {stages.map((stage, index) => (
                <article key={stage.id} id={`research-process-${stage.id}`} data-story-step={index}
                  data-active={active === index} data-motion-reveal
                  className="story-step flex gap-3 rounded-xl border bg-card p-4 md:gap-5 md:px-5">
                  <span className="pt-0.5 font-mono text-sm font-semibold text-primary">0{index + 1}</span>
                  <div className="min-w-0 flex-1 break-keep [overflow-wrap:anywhere]">
                    <div className="flex flex-col gap-x-4 gap-y-1 sm:flex-row sm:flex-wrap sm:items-baseline sm:justify-between">
                      <h3 className="font-semibold sm:text-lg">{stage.title[lang]}</h3>
                      <p className="text-xs text-primary">{stage.detail[lang]}</p>
                    </div>
                    <p className="mt-1 text-sm leading-6 text-muted-foreground">{stage.description[lang]}</p>
                  </div>
                </article>
              ))}
            </div>
          </div>
        </div>
      </section>
    );
  }

  return <section ref={ref} data-motion={running ? 'running' : 'paused'} data-research-story="compact" aria-labelledby="home-process-title" className="research-story border-b py-16 md:py-20">
    <div className="container">
      <div data-motion-reveal className="mb-10 max-w-2xl">
        <p className="mb-3 font-mono text-xs uppercase tracking-[.22em] text-primary">From data to intelligence</p>
        <h2 id="home-process-title" className="text-3xl font-semibold tracking-tight md:text-4xl">{lang === 0 ? '데이터에서 시작해, 실제 가치로.' : 'From data to real-world value.'}</h2>
        <p className="mt-4 leading-7 text-muted-foreground">{lang === 0 ? '질문을 세우고, 연결하고, 검증하고, 나누는 연구의 흐름입니다.' : 'A research process of asking, connecting, evaluating and sharing.'}</p>
      </div>
      <div className="grid items-center gap-8 lg:grid-cols-[.8fr_1.2fr]">
        <div className="hidden lg:block">
          <ProcessGraphic active={active} />
        </div>
        <div className="grid gap-4 sm:grid-cols-2">
          {stages.map((stage, index) => <article key={stage.id} id={`home-process-${stage.id}`} data-story-step={index} data-active={active === index} data-motion-reveal
            onMouseEnter={() => setActive(index)} className="story-step rounded-2xl border bg-card p-6">
            <div className="mb-5 flex items-center justify-between text-primary"><stage.icon aria-hidden="true" className="h-5 w-5" /><span className="font-mono text-xs tracking-wider">0{index + 1} / {stage.label}</span></div>
            <h3 className="text-lg font-semibold md:text-xl">{stage.title[lang]}</h3>
            <p className="mt-3 text-sm leading-7 text-muted-foreground">{stage.description[lang]}</p>
          </article>)}
        </div>
      </div>
      <a href="/research/#research-process" className="mt-8 inline-flex items-center gap-2 text-sm font-medium text-primary hover:underline">
        {lang === 0 ? '연구의 흐름 살펴보기' : 'Explore the research process'}<ArrowUpRight aria-hidden="true" className="h-4 w-4" />
      </a>
    </div>
  </section>;
}
