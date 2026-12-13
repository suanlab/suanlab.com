import { interactiveBook, learningUnits } from '@/data/interactive-book';
import { getLectureContentSlugs } from '@/lib/lecture-content';
import { MetadataRoute } from 'next';
import { site } from '@/config/site';
import { researchAreas } from '@/data/research';
import { lectures } from '@/data/lectures';
import { playlists } from '@/data/youtube';
import { getAllPosts } from '@/lib/blog';
import { getAllQTEntries } from '@/lib/qt';
import { getAllBookPosts } from '@/lib/books';

export default function sitemap(): MetadataRoute.Sitemap {
  const staticRoutes = ['', 'suan', 'research', 'publication', 'project', 'lecture', 'youtube', 'blog', 'qt', 'book', 'book/published', 'book/online', 'book/interactive', 'book/interactive/scenes/campus-robot', 'course', 'deadlines', 'prompts', 'contact', 'privacy', 'terms'];
  const entries = [
    { route: `book/online/${interactiveBook.slug}`, date: undefined },
    ...learningUnits.map(unit => ({ route: `book/online/${interactiveBook.slug}/${unit.id}`, date: undefined })),
    ...staticRoutes.map((route) => ({ route, date: undefined as string | undefined })),
    ...researchAreas.map((item) => ({ route: `research/${item.slug}`, date: undefined })),
    ...lectures.flatMap((item) => [
      { route: `lecture/${item.slug}`, date: undefined },
      { route: `lecture/${item.slug}/present`, date: undefined },
    ]),
    ...getLectureContentSlugs().map(slug => ({ route: `lecture/${slug}/notes`, date: undefined })),
    ...playlists.map((item) => ({ route: `youtube/${item.slug}`, date: undefined })),
    ...getAllPosts().map((item) => ({ route: `blog/${item.slug}`, date: item.date })),
    ...getAllQTEntries().map((item) => ({ route: `qt/${item.slug}`, date: item.date })),
    ...getAllBookPosts().map((item) => ({ route: `book/online/${item.slug}`, date: item.date })),
  ];
  return entries.map(({ route, date }) => ({
    url: `${site.url}/${route ? `${route}/` : ''}`,
    ...(date && !Number.isNaN(Date.parse(date)) ? { lastModified: new Date(date) } : {}),
    changeFrequency: route === '' ? 'weekly' : 'monthly',
    priority: route === '' ? 1 : route.includes('/') ? 0.6 : 0.8,
  }));
}
