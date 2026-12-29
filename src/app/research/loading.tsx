import { researchAreas } from '@/data/research';
import styles from './research.module.css';

export default function ResearchLoading() {
  return (
    <div aria-hidden="true" className="motion-safe:animate-pulse">
      <div className="h-[136px] bg-slate-900 md:h-44" />
      <div className="container py-5 max-sm:px-5 sm:py-8">
        <div className="mb-5 h-8 w-36 rounded bg-muted" />
        <div className={styles.areas}>
          {researchAreas.map(area => (
            <div key={area.slug} className="my-2.5 h-[60px] rounded-xl bg-muted sm:my-0" />
          ))}
        </div>
      </div>
    </div>
  );
}
