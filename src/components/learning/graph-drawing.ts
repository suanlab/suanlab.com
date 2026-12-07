// Only the plotted marks move. Axes, labels, legends and mathematical glyphs stay readable.
const shapes = 'path, polyline, polygon, circle, ellipse, rect, line, use';
const excluded = 'defs, marker, clipPath, mask, pattern, symbol, text, [class*="-axis"], [class*="-grid-line"], [class*="-legend"]';
const neutralPaint = /^(?:none|transparent|currentcolor|white|black|gr[ae]y)$|neutral|grid|muted|foreground|background|border|axis/i;

function hasDataColor(paint: string) {
  if (!paint || neutralPaint.test(paint)) return false;
  const hex = /^#([\da-f]{3}|[\da-f]{6})$/i.exec(paint)?.[1];
  const rgb = hex ? (hex.length === 3 ? Array.from(hex, d => d + d) : hex.match(/../g)!).map(d => parseInt(d, 16))
    : paint.startsWith('rgb') ? paint.match(/[\d.]+/g)?.slice(0, 3).map(Number) : undefined;
  return rgb ? Math.max(...rgb) - Math.min(...rgb) > 20 : true;
}

function coloredMarks(svg: SVGSVGElement, useStyles = false) {
  return Array.from(svg.querySelectorAll<SVGGraphicsElement>(shapes)).filter(mark => {
    if (mark.closest(excluded)) return false;
    let style: CSSStyleDeclaration | undefined;
    return ['stroke', 'fill'].some(attr => {
      const paint = mark.style.getPropertyValue(attr) || mark.closest('[' + attr + ']')?.getAttribute(attr);
      if (paint || !useStyles) return hasDataColor(paint ?? '');
      style ??= getComputedStyle(mark);
      return hasDataColor(style.getPropertyValue(attr));
    });
  });
}

function solidLine(mark: SVGGraphicsElement, computedFill?: string) {
  if (!mark.matches('path, polyline, line')) return false;
  const fill = mark.style.fill || mark.closest('[fill]')?.getAttribute('fill') || computedFill;
  return (mark.localName === 'line' || fill === 'none') &&
    !mark.closest('[stroke-dasharray], [style*="stroke-dasharray"]');
}

const drawingMs = 770;
const delayFor = (i: number, count: number) => Math.round(330 * i / Math.max(1, count - 1));

// Keep dense point clouds visible and bound the number of simultaneous effects.
export async function drawInlineGraph(svg: SVGSVGElement, signal: AbortSignal) {
  const marks = coloredMarks(svg, true);
  if (!marks.length) return false;
  if (marks.length > 96) {
    const step = Math.ceil(marks.length / 96);
    // Large scientific plots may contain thousands of individual observations.
    // Draw the series paths, leaving the entire sample cloud visible for scale.
    const curves = marks.filter(mark => mark.matches('polyline, path') && solidLine(mark));
    marks.splice(0, marks.length, ...(curves.length ? curves.slice(0, 96) : marks.filter((_, i) => i % step === 0)));
  }
  const effects = marks.map((mark, i) => {
    const style = getComputedStyle(mark);
    if (solidLine(mark, style.fill) && style.stroke !== 'none' && style.strokeDasharray === 'none' && !mark.hasAttribute('pathLength') && (!mark.matches('path') || mark.getAttribute('d')?.trim())) {
      const length = (mark as SVGGeometryElement).getTotalLength();
      if (length > 0 && Number.isFinite(length)) {
        return mark.animate([
          { strokeDasharray: String(length), strokeDashoffset: String(length) },
          { strokeDasharray: String(length), strokeDashoffset: '0' },
        ], { duration: drawingMs, delay: delayFor(i, marks.length), fill: 'backwards', easing: 'ease-out' });
      }
    }
    return mark.animate([{ opacity: 0 }, { opacity: style.opacity }], {
      duration: 500, delay: delayFor(i, marks.length), fill: 'backwards', easing: 'ease-out',
    });
  });
  const cancel = () => effects.forEach(effect => effect.cancel());
  signal.addEventListener('abort', cancel, { once: true });
  try {
    await Promise.allSettled(effects.map(effect => effect.finished));
  } finally {
    signal.removeEventListener('abort', cancel);
  }
  return true;
}

// Keep the publisher's SVG in an image context. No markup from an illustration enters the page DOM.
export function animatedIllustration(source: string): string | null {
  const doc = new DOMParser().parseFromString(source, 'image/svg+xml');
  const svg = doc.documentElement as unknown as SVGSVGElement;
  if (svg.localName !== 'svg') return null;
  const axes = Array.from(svg.querySelectorAll('g[id^="axes_"]'));
  const marks: SVGGraphicsElement[] = [];
  if (axes.length) {
    for (const axis of axes) {
      for (const group of Array.from(axis.children)) {
        if (/^line2d_/.test(group.id)) {
          // Matplotlib stores ticks under matplotlib.axis groups and legend keys under legend groups.
          for (const child of Array.from(group.children)) {
            if (child.matches('path, polyline, g')) marks.push(child as SVGGraphicsElement);
          }
        } else if (/Collection_|^image/.test(group.id)) {
          marks.push(group as SVGGraphicsElement);
        } else if (group.id.startsWith('patch_') && group !== axis.firstElementChild) {
          const patch = group.querySelector<SVGPathElement>('path');
          if (patch && hasDataColor(patch.style.fill)) marks.push(patch);
        }
      }
    }
  } else {
    marks.push(...coloredMarks(svg));
  }
  if (!marks.length) return null;
  const ns = 'http://www.w3.org/2000/svg';
  const sheet = doc.createElementNS(ns, 'style');
  sheet.textContent = '@keyframes lesson-trace{from{stroke-dashoffset:1}to{stroke-dashoffset:0}}' +
    '@keyframes lesson-mark{from{opacity:0}}';
  svg.appendChild(sheet);
  marks.forEach((mark, i) => {
    const draw = solidLine(mark) && !mark.hasAttribute('pathLength');
    if (draw) {
      mark.setAttribute('pathLength', '1');
      mark.style.strokeDasharray = '1 1';
    }
    mark.style.animation = (draw ? 'lesson-trace ' + drawingMs : 'lesson-mark 500') +
      'ms ease-out ' + delayFor(i, marks.length) + 'ms backwards';
  });
  return new XMLSerializer().serializeToString(svg);
}

export async function drawIllustration(img: HTMLImageElement, signal: AbortSignal) {
  const src = new URL(img.src);
  if (src.origin !== location.origin || !/^\/assets\/learning\/[\w.-]+\.svg$/.test(src.pathname) || img.srcset) return;
  const response = await fetch(src, { signal });
  if (!response.ok) return;
  const source = animatedIllustration(await response.text());
  if (!source || signal.aborted) return;
  const url = URL.createObjectURL(new Blob([source], { type: 'image/svg+xml' }));
  // A time-limited CSS image replacement keeps src, alt, sizing and manuscript links intact.
  const effect = img.animate([{ content: 'url("' + url + '")' }, { content: 'url("' + url + '")' }], 1550);
  const cancel = () => effect.cancel();
  signal.addEventListener('abort', cancel, { once: true });
  try {
    await effect.finished;
  } finally {
    signal.removeEventListener('abort', cancel);
    URL.revokeObjectURL(url);
  }
}
