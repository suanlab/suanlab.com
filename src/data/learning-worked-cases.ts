import cases from './learning-worked-cases.json';

interface Caption {
  story: string;
  input: string;
  output: string;
}

export interface WorkedCase {
  ko: Caption;
  en: Caption;
  tex: string;
  points: string[][];
}

const byUnit: Readonly<Record<string, WorkedCase>> = cases;

export function workedCaseFor(unit: string): WorkedCase | undefined {
  return Object.prototype.hasOwnProperty.call(byUnit, unit) ? byUnit[unit] : undefined;
}
