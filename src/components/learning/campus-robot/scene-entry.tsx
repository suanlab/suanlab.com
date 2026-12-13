import Image from 'next/image';
import Link from 'next/link';
import { ArrowUpRight } from 'lucide-react';
import type { BookLocale } from '@/data/interactive-book';
import { campusScenePath } from './model';

export function SceneEntry({ language }: { language: BookLocale }) {
  const ko = language === 'ko';
  return <section id="scenes" className="ai-scene-entry" aria-labelledby="scene-entry-title">
    <h2 id="scene-entry-title">{ko ? '장면으로 배우기' : 'Learn through scenes'}</h2>
    <Link href={campusScenePath}>
      <div className="ai-scene-cover"><Image src="/assets/learning/campus-robot.webp" alt="" width={800} height={480}/></div>
      <div className="ai-scene-copy">
        <p>{ko ? 'Three.js 체험 · 약 5분' : 'Three.js exploration · About 5 min'}</p>
        <h3>{ko ? '캠퍼스 배달 로봇' : 'Campus delivery robot'}</h3>
        <p>{ko ? '로봇이 모퉁이를 돌아 표지판을 놓쳤습니다. 지도에는 어디라고 표시될까요?' : 'A delivery robot loses sight of a landmark around the library. Where will it place itself on the map?'}</p>
        <span>{ko ? '장면 열기' : 'Enter the scene'}<ArrowUpRight size={17} aria-hidden="true"/></span>
      </div>
    </Link>
  </section>;
}
