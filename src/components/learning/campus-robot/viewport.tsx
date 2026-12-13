'use client';

import { useEffect, useRef, useState, type CSSProperties } from 'react';
import { library, sign, type CampusFrame, type Point, type View } from './model';
import type { mountCampus } from './engine';

const position = (east: number, north: number): CSSProperties => ({
  left: ((east + 2) / 7 * 100) + '%', top: ((6 - north) / 7 * 100) + '%',
});
function stroke(a: Point, b: Point): CSSProperties {
  const dx = b.east - a.east, dy = a.north - b.north;
  return { ...position(a.east,a.north), width: Math.hypot(dx,dy) / 7 * 100 + '%',
    transform: 'rotate(' + Math.atan2(dy,dx) + 'rad)' };
}

export function CampusViewport({ frame, view, ko, onFailure, guess, choose }: {
  frame: CampusFrame; view: View; ko: boolean; onFailure: () => void;
  guess: number | null; choose: (value: number) => void;
}) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<ReturnType<typeof mountCampus> | null>(null);
  const latest = useRef({frame,view});
  const [ready, setReady] = useState(false);
  const use3d = view !== 'map';
  useEffect(() => {
    latest.current = {frame,view};
    scene.current?.update(frame,view);
  }, [frame,view]);
  useEffect(() => {
    if (!host.current || !use3d) return;
    const element = host.current;
    let cancelled = false;
    import('./engine').then(({mountCampus}) => {
      if (cancelled) return;
      scene.current = mountCampus(element,onFailure);
      scene.current.update(latest.current.frame,latest.current.view);
      setReady(true);
    }).catch(() => { if (!cancelled) onFailure(); });
    return () => { cancelled = true; scene.current?.dispose(); scene.current = null; setReady(false); };
  }, [use3d,onFailure]);

  const start = { east:0,north:0 }, bend = {east:3,north:0};
  const showEstimate = frame.stop !== 'corner' && frame.actual.north > 0;
  return <div className="campus-viewport" data-renderer={use3d && ready ? 'three' : 'map'} data-view={view}>
    <div className="campus-map" hidden={use3d && ready}>
      <div className="campus-map-grid">
        <span className="campus-map-north">↑ {ko ? '북' : 'N'}</span>
        <div className="campus-map-road east" style={position(-2,0)} />
        <div className="campus-map-road north" style={position(3,6)} />
        <div className="campus-map-library" style={{...position(library.west,library.north),
          width:(library.east-library.west)/7*100+'%',height:(library.north-library.south)/7*100+'%'}}>{ko ? '도서관' : 'Library'}</div>
        <span className="campus-map-beacon" style={position(sign.east,sign.north)}>{ko ? '표지판' : 'Beacon'}</span>
        <span className="campus-map-line" style={stroke(start,{east:frame.actual.east,north:0})} />
        <span className="campus-map-line" style={stroke(bend,frame.actual)} hidden={!frame.northbound} />
        {frame.stop === 'corner' && frame.complete && <span className="campus-map-line direct" style={stroke(start,frame.actual)} />}
        <span className="campus-map-goal" role="img" style={position(3,frame.goal)} aria-label={ko ? '도착점' : 'Destination'} />
        {showEstimate && <><span className="campus-map-line estimate" style={stroke({east:3.16,north:0},{east:3.16,north:frame.wheelNorth})} />
          <span className="campus-map-ghost" style={position(3,frame.estimated.north)} /></>}
        <span className="campus-map-robot" role="img" style={position(frame.actual.east,frame.actual.north)} aria-label={ko ? '로봇' : 'Robot'} />
        {frame.stop === 'signal' && frame.travelled === 0 && [3,4,5].map(n => <button key={n} type="button"
          className="campus-map-pin" style={position(3,n)} aria-pressed={guess === n} onClick={() => choose(n)}
          aria-label={ko ? '바퀴의 예상 위치 북쪽 ' + n + ' m' : 'Predict a wheel estimate of ' + n + ' m north'}>{n}</button>)}
      </div>
    </div>
    <div className="campus-three" ref={host} hidden={!use3d} role="img"
      aria-label={view === 'camera' ? (ko ? '표지판을 향한 로봇 카메라' : 'Robot camera aimed at the beacon') : (ko ? '도서관과 배달 경로의 입체 모형' : 'Three-dimensional library and delivery route')} />
  </div>;
}
