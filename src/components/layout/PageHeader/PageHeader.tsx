'use client';

import Link from 'next/link';
import { ChevronRight, Home } from 'lucide-react';
import { useDisplayText } from '@/components/localized-content';
import { useLanguage } from '@/components/language-provider';
import { cn } from '@/lib/utils';
import MenuDotField from './MenuDotField';

interface PageHeaderProps {
  title: string;
  compact?: boolean;
  originalText?: boolean;
  titleKey?: string;
  subtitle?: string;
  subtitleKey?: string;
  backgroundImage?: string;
  breadcrumbs?: { label: string; labelKey?: string; href?: string }[];
}

export default function PageHeader({ title, titleKey, subtitle, subtitleKey, compact = false, originalText = false, backgroundImage = '/assets/images/slider/blue.jpg', breadcrumbs = [] }: PageHeaderProps) {
  const { t, language } = useLanguage();
  const displayText = useDisplayText();
  const displaySubtitle = subtitleKey ? (t(subtitleKey) as string) : subtitle ? displayText(subtitle) : undefined;
  return (
    <section className={cn('menu-page-header relative overflow-hidden text-white', compact ? 'py-4 md:py-7' : 'py-14 md:py-16 lg:py-20')} style={{ backgroundImage: `url(${backgroundImage})`, backgroundSize: 'cover', backgroundPosition: 'center' }}>
      <div aria-hidden="true" className="absolute inset-0 bg-gradient-to-br from-slate-950/95 via-slate-900/90 to-blue-950/80" />
      <MenuDotField />
      <div className={cn('container relative z-10', compact && 'max-sm:px-5')}>
        <div data-motion-reveal="heading" className="min-w-0 max-w-3xl">
          {breadcrumbs.length > 0 && (
            <nav aria-label={language === 'ko' ? '현재 위치' : 'Breadcrumbs'} className={cn('inline-flex max-w-full flex-wrap items-center gap-y-2 text-sm', compact ? 'mb-2 py-1' : 'mb-6 rounded-lg border border-white/15 bg-slate-950/65 px-4 py-2')}>
              <Link href="/" className="flex items-center text-cyan-200 hover:text-white"><Home aria-hidden="true" className="h-4 w-4" /><span className="sr-only">{language === 'ko' ? '홈' : 'Home'}</span></Link>
              {breadcrumbs.map((crumb, index) => (
                <span key={index} lang={originalText && /[가-힣]/.test(displayText(crumb.label)) ? 'ko' : undefined} className="flex min-w-0 items-center">
                  <ChevronRight aria-hidden="true" className="mx-2 h-4 w-4 shrink-0 text-slate-300" />
                  {crumb.href ? <Link href={crumb.href} className="break-words text-slate-200 hover:text-cyan-100">{crumb.labelKey ? t(crumb.labelKey) as string : displayText(crumb.label)}</Link> : <span aria-current="page" className="break-words font-medium text-cyan-100">{crumb.labelKey ? t(crumb.labelKey) as string : displayText(crumb.label)}</span>}
                </span>
              ))}
            </nav>
          )}
          <h1 lang={originalText && /[가-힣]/.test(displayText(title)) ? 'ko' : undefined} className={cn('break-words text-3xl font-bold tracking-tight [overflow-wrap:anywhere] sm:text-4xl md:text-5xl', !compact && 'lg:text-6xl')}>{titleKey ? t(titleKey) as string : displayText(title)}</h1>
          {displaySubtitle && <p lang={originalText && /[가-힣]/.test(displaySubtitle) ? 'ko' : undefined} className={cn('max-w-2xl leading-relaxed text-slate-200', compact ? 'mt-2 text-base md:text-lg' : 'mt-4 text-lg md:text-xl')}>{displaySubtitle}</p>}
          {!compact && <div aria-hidden="true" className="mt-6 flex gap-2">{[0, 1, 2, 3, 4].map(i => <span key={i} className="h-1 w-1 rounded-full bg-cyan-200" style={{ opacity: 1 - i * .15 }} />)}</div>}
        </div>
      </div>
    </section>
  );
}
