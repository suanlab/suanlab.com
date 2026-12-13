// All campus coordinates are metres east and north of the departure point.
export type Point = { east: number; north: number };
export type Stop = 'corner' | 'signal' | 'calibration';
export type View = 'campus' | 'camera' | 'map';
export const campusScenePath = '/book/interactive/scenes/campus-robot/';
export const library = { west: 0.32, east: 2.4, south: 0.72, north: 3.55 };
export const sign: Point = { east: -1.35, north: -0.38 };
export const turnEast = 3;
export const wetStride = 0.8;
export const trainingRuns = [{ turns: 2, metres: 1.6 }, { turns: 4, metres: 3.2 }, { turns: 6, metres: 4.8 }];
export const testTurns = 3;
export const northLeg = (stop: Stop) => stop === 'calibration' ? testTurns * wetStride : 4;
export const routeLength = (stop: Stop) => turnEast + northLeg(stop);
export const measured = (n: number) => Number(n.toFixed(3)).toString();

// Intersect the finite sightline (not an infinite ray) with the library footprint.
// The sign and camera both sit below the roof.
export function seesSign(point: Point) {
  let enter = 0, leave = 1;
  for (const [start, end, lo, hi] of [
    [point.east, sign.east, library.west, library.east],
    [point.north, sign.north, library.south, library.north],
  ]) {
    const delta = end - start;
    if (delta === 0) {
      if (start < lo || start > hi) return true;
    } else {
      const a = (lo - start) / delta, b = (hi - start) / delta;
      enter = Math.max(enter, Math.min(a, b));
      leave = Math.min(leave, Math.max(a, b));
    }
  }
  return enter > leave;
}

export function campusFrame(stop: Stop, distance: number, slippery: boolean, stride: number, scanned: boolean) {
  const travelled = Math.max(0, Math.min(distance, routeLength(stop)));
  const actual = { east: Math.min(turnEast, travelled), north: Math.max(0, travelled - turnEast) };
  const turns = actual.north / (stop === 'calibration' || (stop === 'signal' && slippery) ? wetStride : 1);
  const complete = travelled >= routeLength(stop);
  const wheelNorth = turns * (stop === 'calibration' ? stride : 1);
  const estimatedNorth = scanned && complete && stop === 'signal' ? actual.north : wheelNorth;
  return { stop, actual, estimated: { east: actual.east, north: estimatedNorth }, wheelNorth, turns, complete,
    seesSign: seesSign(actual), northbound: travelled >= turnEast, travelled, goal: northLeg(stop) };
}
export type CampusFrame = ReturnType<typeof campusFrame>;
