import type { Metadata } from 'next';
import { bookPath } from '@/data/interactive-book';
import { site } from '@/config/site';
import CampusRobotLesson from '@/components/learning/campus-robot/lesson';
import { campusScenePath } from '@/components/learning/campus-robot/model';
import 'katex/dist/katex.min.css';
import '@/styles/interactive-book.css';
import '@/styles/campus-robot.css';

const title = 'Campus Delivery Robot | Interactive Book';
const description = 'Follow a campus robot in a bilingual Three.js lesson on displacement, sensor estimates and learning from past runs.';
export const metadata: Metadata = {
  title, description, alternates: { canonical: site.url + campusScenePath },
  openGraph: { title, description, url: site.url + campusScenePath, images: ['/assets/learning/campus-robot.webp'] },
};
export default function CampusRobotPage() { return <CampusRobotLesson bookPath={bookPath} />; }
