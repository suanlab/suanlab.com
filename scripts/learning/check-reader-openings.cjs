// Run after the static build. Ignore navigation icons and glyphs inside KaTeX.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { parse } = require('parse5');
const readings = require('../../src/data/chapter-lab-readings.json');
const beginnerScenes = require('../../src/data/first-reading-scenes.json');
const root = 'out/book/online/physics-math-for-ai';

const attr = (n, key) => n.attrs?.find(a => a.name === key)?.value;
const hasClass = (n, name) => (attr(n, 'class') || '').split(/\s+/).includes(name);
function* elements(n) {
  if (n.tagName) yield n;
  for (const child of n.childNodes || []) if (child.tagName) yield* elements(child);
}
function isPicture(n) {
  if (n.tagName === 'img' || n.tagName === 'canvas') return true;
  if (n.tagName !== 'svg' || hasClass(n, 'lucide')) return false;
  for (let parent = n.parentNode; parent; parent = parent.parentNode) {
    if (hasClass(parent, 'katex')) return false;
  }
  return Boolean(attr(n, 'viewBox'));
}

const totals = { units: 0, inlineLabs: 0, illustratedWhileLoading: 0 };
const stories = new Set();
const primerLinks = [];
for (const entry of fs.readdirSync(root, { withFileTypes: true })) {
  if (!entry.isDirectory()) continue;
  const id = entry.name;
  const html = fs.readFileSync(path.join(root, id, 'index.html'), 'utf8');
  const nodes = Array.from(elements(parse(html.split('<script>self.__next_f')[0])));
  const opening = nodes.find(n => attr(n, 'data-opening-unit') === id);
  assert(opening, id + ': no lesson opening');
  assert(nodes.some(n => hasClass(n, 'ai-graph-motion-option')), id + ': missing motion control');
  const worked = nodes.find(n => hasClass(n, 'ai-worked-figure'));
  if (worked) {
    assert([...elements(worked)].some(n => hasClass(n, 'ai-sample-play')), id + ': missing sample playback');
  } else {
    assert(nodes.some(n => hasClass(n, 'ai-table-figure')), id + ': missing table graph');
  }
  const domain = nodes.find(n => hasClass(n, 'ai-domain-review'));
  assert(domain && nodes.indexOf(opening) < nodes.indexOf(domain), id + ': shared example comes first');
  const contents = [...elements(opening)];
  const sections = nodes.filter(n => hasClass(n, 'ai-reading-section'));
  assert(sections.length && attr(sections[0], 'open') !== undefined, id + ': missing first reading section');
  assert(sections.every(n => attr(n, 'open') !== undefined), id + ': a manuscript section is hidden on load');
  const toc = nodes.find(n => hasClass(n, 'ai-lesson-contents'));
  assert(toc, id + ': missing lesson contents');
  const fragments = [...elements(toc)].filter(n => n.tagName === 'a' && attr(n, 'href').startsWith('#'))
    .map(n => decodeURIComponent(attr(n, 'href').slice(1)));
  const headings = sections.map(section => attr([...elements(section)].find(n => n.tagName === 'h2'), 'id'));
  const targets = new Set(nodes.map(n => attr(n, 'id')));
  assert(fragments.every(fragment => targets.has(fragment)), id + ': dead contents link');
  assert.deepEqual(fragments.slice(fragments.indexOf('theory') + 1, fragments.indexOf('theory') + 1 + headings.length), headings, id + ': manuscript contents order');
  if (contents.some(n => hasClass(n, 'ai-opening-story'))) {
    stories.add(id);
  } else {
    const link = nodes.find(n => hasClass(n, 'ai-primer-link'));
    const href = link && attr(link, 'href');
    assert(href?.endsWith('/#lesson-opening'), id + ': missing link to a simpler example');
    primerLinks.push([id, href.split('/').at(-2)]);
  }
  const preview = nodes.find(n => hasClass(n, 'ai-chapter-plate'));
  if (preview) {
    const href = attr([...elements(preview)].find(n => n.tagName === 'a'), 'href');
    const target = href?.startsWith('#') && decodeURIComponent(href.slice(1));
    assert(headings.includes(target) || (target === 'worked-example' && worked && attr(worked, 'id') === target), id + ': invalid chapter preview link');
  }
  const levels = nodes.find(n => hasClass(n, 'ai-chapter-links'));
  const levelTargets = [...elements(levels)].filter(n => n.tagName === 'a')
    .map(n => decodeURIComponent(attr(n, 'href').slice(1)));
  assert.equal(levelTargets[0], 'lesson-opening', id);
  assert.equal(new Set(levelTargets).size, 3, id);
  assert(levelTargets.every(target => targets.has(target)), id + ': broken reading level');
  assert(contents.some(n => hasClass(n, 'ai-first-application')), id + ': missing AI application');
  const comparison = contents.find(n => hasClass(n, 'ai-first-comparison'));
  assert.equal(Boolean(comparison), Object.hasOwn(beginnerScenes, id), id);
  if (comparison) {
    const figure = [...elements(comparison)].find(n => hasClass(n, 'ai-compare-plot'));
    assert(['count', 'share', 'position'].includes(attr(figure, 'data-view')), id);
    const solution = [...elements(comparison)].filter(n => n.tagName === 'details').at(-1);
    assert([...elements(solution)].some(n => n.tagName === 'annotation'), id + ': missing hand calculation');
    const href = attr([...elements(solution)].find(n => n.tagName === 'a'), 'href');
    assert(targets.has(decodeURIComponent(href.slice(1))), id + ': broken example source');
  }
  const concept = contents.find(n => attr(n, 'id') === 'visual-intuition');
  assert(concept, id);
  const hasConceptPicture = [...elements(concept)].some(isPicture);
  if (!hasConceptPicture) {
    const image = preview && [...elements(preview)].find(n => n.tagName === 'img');
    assert(image && attr(image, 'alt')?.trim() && fs.existsSync(path.join('out', attr(image, 'src'))), id + ': missing opening illustration');
    totals.illustratedWhileLoading++;
  }
  assert(contents.some(n => ['button', 'select', 'input'].includes(n.tagName)), id + ': missing control');
  const experiments = nodes.filter(n => attr(n, 'id') === 'experiment');
  assert.equal(experiments.length, 1, id + ': experiment anchor');
  const flow = nodes.find(n => hasClass(n, 'ai-reader-flow'));
  const blocks = flow?.childNodes.filter(n => n.tagName).map(n => attr(n, 'class'));
  const inline = Object.hasOwn(readings, id);
  assert.deepEqual(blocks, inline ? ['ai-theory', 'ai-quiz'] : ['ai-theory', 'ai-experiment-column', 'ai-quiz'], id + ': chapter reading order');
  if (inline) {
    assert([...elements(concept)].includes(experiments[0]), id + ': live lab outside the opening');
    assert(contents.some(n => hasClass(n, 'ai-opening-calculation')), id + ': no worked calculation');
    totals.inlineLabs++;
  }
  totals.units++;
}
assert.equal(totals.inlineLabs, Object.keys(readings).length);
assert.equal(totals.units, fs.readFileSync('docs/online-learning/physics-math-for-ai/visual-content-audit.csv', 'utf8').trim().split('\n').length - 1);
for (const [unit, primer] of primerLinks) assert(stories.has(primer), unit + ': primer has no opening story');
const overview = parse(fs.readFileSync(path.join(root, 'index.html'), 'utf8').split('<script>self.__next_f')[0]);
const trails = [...elements(overview)].find(n => hasClass(n, 'ai-reading-trails'));
assert(trails, 'Missing interest-based routes');
assert.equal([...elements(trails)].filter(n => n.tagName === 'article').length, 3);
const stops = [...elements(trails)].filter(n => n.tagName === 'a');
assert.equal(stops.length, 11);
for (const stop of stops) {
  const href = attr(stop, 'href');
  const [, unit] = href.match(/^\/book\/online\/physics-math-for-ai\/([a-z0-9-]+)\/#lesson-opening$/) ?? [];
  assert(stories.has(unit), 'Broken interest-based route: ' + href);
}
console.log({ ...totals, stories: stories.size, primerLinks: primerLinks.length });
