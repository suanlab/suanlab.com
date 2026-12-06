import readings from './chapter-lab-readings.json';
import type { BookText } from './interactive-book';

export interface LabReading { question: BookText; explanation: BookText; tex: string }

const byUnit: Readonly<Record<string, LabReading>> = readings;
export function labReadingFor(unit: string): LabReading | undefined {
  return Object.prototype.hasOwnProperty.call(byUnit, unit) ? byUnit[unit] : undefined;
}
