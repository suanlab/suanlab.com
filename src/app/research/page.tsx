import LocalizedContent from '@/components/localized-content';
import { researchEnglish } from '@/data/i18n/research';
import { ResearchStory } from '@/components/motion/research-story';
import { site } from '@/config/site';
import { Metadata } from 'next';
import Image from 'next/image';
import Link from 'next/link';
import { ArrowDown, ArrowUpRight } from 'lucide-react';
import PageHeader from '@/components/layout/PageHeader';
import { researchAreas } from '@/data/research';
import styles from './research.module.css';

const BASE_URL = site.url;

export const metadata: Metadata = {
  title: 'Research',
  description: 'SuanLab 연구 분야 - 데이터 사이언스, 딥러닝, 자연어처리, 컴퓨터 비전, 그래프, 시공간 분석, 오디오 음성 처리',
  openGraph: {
    title: 'Research | SuanLab',
    description: 'SuanLab 연구 분야 - 데이터 사이언스, 딥러닝, 자연어처리, 컴퓨터 비전, 그래프, 시공간 분석, 오디오 음성 처리',
    url: `${BASE_URL}/research`,
    siteName: 'SuanLab',
    type: 'website',
    locale: 'ko_KR',
  },
  twitter: {
    card: 'summary_large_image',
    title: 'Research | SuanLab',
    description: 'SuanLab 연구 분야 - 데이터 사이언스, 딥러닝, 자연어처리, 컴퓨터 비전, 그래프, 시공간 분석, 오디오 음성 처리',
  },
  alternates: {
    canonical: `${BASE_URL}/research/`,
  },
};

export default function ResearchPage() {
  return (
    <LocalizedContent translations={researchEnglish}>
      <PageHeader
        compact
        title="Research"
        subtitleKey="pageheader.research.subtitle"
        breadcrumbs={[{ label: 'Research' }]}
      />

      <section aria-labelledby="research-areas" className="container pb-7 pt-5 max-sm:px-5 sm:py-8 lg:pb-10">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-x-4 sm:mb-5">
          <h2 id="research-areas" className="text-2xl font-bold tracking-tight md:text-3xl">연구 분야</h2>
          <a href="#research-process" className="inline-flex items-center gap-1.5 py-2 text-sm font-medium text-primary hover:underline">
            연구 과정<ArrowDown aria-hidden="true" className="h-4 w-4" />
          </a>
        </div>

        <div className={styles.areas}>
          {researchAreas.map((area, index) => (
            <Link
              key={area.slug}
              href={`/research/${area.slug}/`}
              data-motion-reveal
              className="group relative flex items-center gap-3 max-sm:py-2.5 max-sm:first:pt-0 max-sm:last:pb-0 sm:isolate sm:items-end sm:overflow-hidden sm:rounded-xl sm:bg-slate-950 sm:px-4 sm:pb-4 sm:pt-12 sm:text-white xl:px-6 xl:pb-6"
            >
              <div className="relative h-[60px] w-[72px] shrink-0 overflow-hidden rounded-lg sm:absolute sm:inset-0 sm:-z-10 sm:h-full sm:w-full sm:rounded-none">
                <Image
                  src={area.image}
                  alt=""
                  fill
                  priority={index < 3}
                  className="object-cover transition-transform duration-500 motion-safe:group-hover:scale-105"
                />
                <div className="absolute inset-0 hidden bg-gradient-to-t from-slate-950 via-slate-950/50 to-transparent sm:block" />
              </div>
              <div className="min-w-0 break-keep [overflow-wrap:anywhere]">
                <h3 className="font-semibold leading-snug tracking-tight sm:text-lg xl:text-xl">{area.titleKo}</h3>
                <p className="mt-1 text-sm leading-5 text-muted-foreground sm:text-slate-200">{area.highlights}</p>
              </div>
              <ArrowUpRight aria-hidden="true" className="ml-auto h-5 w-5 shrink-0 text-muted-foreground sm:absolute sm:right-3 sm:top-3 sm:h-7 sm:w-7 sm:rounded-full sm:bg-slate-950/60 sm:p-1 sm:text-white" />
            </Link>
          ))}
        </div>
      </section>

      <ResearchStory />
    </LocalizedContent>
  );
}
