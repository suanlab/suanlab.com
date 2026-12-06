import { parseFragment } from 'parse5';

export interface OpeningIllustration { src: string; alt: string }

// The markdown renderer has already escaped literal markup and normalized attributes.
export function openingIllustration(html: string): OpeningIllustration | undefined {
  const tag = html.match(/<img\b(?:[^"'<>]|"[^"]*"|'[^']*')*>/)?.[0];
  if (!tag) return;
  const image = parseFragment(tag).childNodes[0];
  if (!image || !('attrs' in image)) return;
  const src = image.attrs.find(a => a.name === 'src')?.value;
  const alt = image.attrs.find(a => a.name === 'alt')?.value;
  if (src && alt) return { src, alt };
}
