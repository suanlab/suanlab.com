import assert from 'node:assert/strict';
import test from 'node:test';
import { campusFrame, measured, northLeg, routeLength, seesSign, testTurns, trainingRuns, wetStride } from '../src/components/learning/campus-robot/model';

test('the elbow is seven metres long with a five-metre displacement', () => {
  const arrived = campusFrame('corner',7,false,1,false);
  assert.deepEqual(arrived.actual,{east:3,north:4});
  assert.equal(Math.hypot(arrived.actual.east,arrived.actual.north),5);
  assert.equal(arrived.travelled,7);
  assert.deepEqual(campusFrame('corner',-2,false,1,false).actual,{east:0,north:0});
  assert.equal(campusFrame('corner',20,false,1,false).travelled,7);
});
test('the path to the beacon clears the approach and crosses the library after the bend', () => {
  for (const east of [0,1,2,3]) assert(seesSign({east,north:0}));
  for (const north of [1,2,3,4]) assert(!seesSign({east:3,north}));
});
test('slip and the delivery-marker fix change the estimate without moving the robot', () => {
  const wet = campusFrame('signal',7,true,1,false), dry = campusFrame('signal',7,false,1,false);
  assert.deepEqual(wet.actual,dry.actual);
  assert.equal(wet.turns,5); assert.equal(dry.turns,4);
  assert.equal(wet.estimated.north,5);
  const fix = campusFrame('signal',7,true,1,true);
  assert.equal(fix.wheelNorth,wet.wheelNorth); assert.deepEqual(fix.actual,wet.actual); assert.equal(fix.estimated.north,4);
});
test('the calibration uses a different wheel count on the held-out route', () => {
  assert(trainingRuns.every(r=>r.turns !== testTurns));
  const ratio = trainingRuns.reduce((s,r)=>s+r.metres,0)/trainingRuns.reduce((s,r)=>s+r.turns,0);
  assert.equal(measured(ratio),measured(wetStride));
  const end = routeLength('calibration');
  const fitted = campusFrame('calibration',end,true,ratio,false);
  assert.equal(measured(fitted.actual.north),measured(northLeg('calibration')));
  assert.equal(measured(fitted.turns),'3');
  assert.equal(measured(fitted.estimated.north),'2.4');
  assert.equal(measured(campusFrame('calibration',end,true,1,false).estimated.north),'3');
});
