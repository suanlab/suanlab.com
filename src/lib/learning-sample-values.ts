// Manuscript charts admit finite decimal literals and ratios with integer denominators.
export function sampleValue(raw: string) {
  const [n, d = '1'] = raw.split('/');
  return Number(n) / Number(d);
}

export function sampleTex(raw: string) {
  const [n, d] = raw.split('/');
  return d ? `\\frac{${n}}{${d}}` : n;
}

function ratio(raw: string) {
  const [n, d = '1'] = raw.split('/');
  const scale = (n.split('.')[1] ?? '').length;
  return [BigInt(n.replace('.', '')), BigInt(d) * BigInt('1' + '0'.repeat(scale))];
}

export function sameSampleValue(first: string, second: string) {
  const [a,b]=ratio(first), [c,d]=ratio(second);
  return a*d===b*c;
}

export function differenceTex(current: string, reference: string) {
  const [a, b] = ratio(current);
  const [c, d] = ratio(reference);
  const numerator = a * d - c * b;
  const denominator = b * d;
  let divisor = denominator;
  let remainder = numerator < 0 ? -numerator : numerator;
  while (remainder) [divisor, remainder] = [remainder, divisor % remainder];
  const n = numerator / divisor;
  const den = denominator / divisor;
  return sampleTex(den === BigInt(1) ? String(n) : `${n}/${den}`);
}
