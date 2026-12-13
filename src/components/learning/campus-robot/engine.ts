import * as THREE from 'three';
import { library, sign, turnEast, type CampusFrame, type View } from './model';

export function mountCampus(host: HTMLDivElement, onLoss: () => void) {
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.domElement.setAttribute('aria-hidden', 'true');
  host.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  const sky = new THREE.Color(0xe1ebe9);
  const overhead = new THREE.OrthographicCamera(-5, 5, 4, -4, 0.05, 70);
  const lens = new THREE.PerspectiveCamera(63, 1, 0.035, 45);
  scene.add(new THREE.HemisphereLight(0xfffcf0, 0xa2abac, 2.25));
  const sun = new THREE.DirectionalLight(0xffedcf, 2.5);
  sun.position.set(-4, 10, 6);
  sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024);
  Object.assign(sun.shadow.camera, { left: -8, right: 8, top: 8, bottom: -8, far: 30 });
  sun.shadow.bias = -0.0006;
  sun.shadow.normalBias = 0.015;
  scene.add(sun);
  const materials = new Map<number, THREE.MeshStandardMaterial>();
  const geometries = new Set<THREE.BufferGeometry>();
  const cube = new THREE.BoxGeometry(1, 1, 1);
  const cylinder = new THREE.CylinderGeometry(1, 1, 1, 24);
  const foliage = new THREE.IcosahedronGeometry(1, 1);
  function mesh(shape: THREE.BufferGeometry, color: number, x: number, y: number, z: number,
    sx: number, sy: number, sz: number, parent: THREE.Object3D = scene) {
    geometries.add(shape);
    let material = materials.get(color);
    if (!material) { material = new THREE.MeshStandardMaterial({ color, roughness: .83 }); materials.set(color, material); }
    const item = new THREE.Mesh(shape, material);
    item.position.set(x, y, z); item.scale.set(sx, sy, sz);
    item.castShadow = true; item.receiveShadow = true;
    parent.add(item);
    return item;
  }
  const box = (x: number, y: number, z: number, w: number, h: number, d: number, color: number, parent?: THREE.Object3D) =>
    mesh(cube, color, x, y, z, w, h, d, parent);
  const post = (x: number, y: number, z: number, radius: number, height: number, color: number, parent?: THREE.Object3D) =>
    mesh(cylinder, color, x, y, z, radius, height, radius, parent);
  const grass = 0xaabd94, concrete = 0xe3d9c6, brick = 0xbb795c, stone = 0xf2e7d4;
  const glazing = 0x476a75, frame = 0xf6debc, blue = 0x1859c0, orange = 0xb84618;
  // Raised campus block with two paved paths that meet at the library.
  box(1.25, -.22, -2, 7.8, .38, 8.7, 0xa29f91);
  box(1.25, -.045, -2, 7.8, .09, 8.7, grass);
  box(1.25, .013, 0, 7.8, .035, .94, concrete);
  box(3, .015, -2.55, .94, .04, 7.55, concrete);
  for (let x = -2.4; x < 5; x += .55) box(x, .034, 0, .012, .008, .9, 0xc4bbad);
  for (let n = .55; n < 6.2; n += .55) box(3, .038, -n, .91, .008, .012, 0xc4bbad);

  const width = library.east - library.west, depth = library.north - library.south;
  const cx = (library.west + library.east) / 2, cz = -(library.south + library.north) / 2;
  box(cx, .73, cz, width, 1.46, depth, brick);
  box(cx, .13, cz, width + .04, .18, depth + .04, stone);
  box(cx, 1.49, cz, width + .16, .11, depth + .17, stone);
  box(cx, 1.57, cz, width - .04, .11, depth - .04, 0x596d69);
  box(cx - .26, 1.73, cz - .46, .99, .26, .83, 0x88a5a0);
  for (let i = 0; i < 5; i++) {
    const z = -library.south - .32 - i * .55;
    box(library.east + .012, .82, z, .035, .87, .39, frame);
    box(library.east + .035, .82, z, .023, .75, .32, glazing);
    box(library.east + .055, .82, z, .016, .03, .33, frame);
  }
  for (const x of [cx - .7, cx - .22, cx + .7]) {
    box(x, .85, -library.south + .014, .36, .74, .055, frame);
    box(x, .85, -library.south + .05, .29, .64, .023, glazing);
  }
  box(cx + .25, .5, -library.south + .03, .42, .93, .065, glazing);
  box(cx + .25, 1.03, -library.south + .18, .65, .07, .44, stone);
  box(cx + .25, .07, -library.south + .15, .53, .14, .4, stone);
  function tree(x: number, n: number, size: number) {
    post(x, .36 * size, -n, .07 * size, .73 * size, 0x83634a);
    mesh(foliage, 0x558675, x, .97 * size, -n, .43 * size, .69 * size, .47 * size);
    mesh(foliage, 0x79a184, x - .18 * size, 1.09 * size, -n + .05, .28 * size, .41 * size, .29 * size);
  }
  for (const [x,n,k] of [[-1.8,2.3,1.15],[-1.75,4,1.45],[-.55,5.4,1.2],[1.3,5.45,1.4],[4.4,4.6,1],[4.4,-1.38,.85],[-1.95,-1.45,.82]]) tree(x,n,k);
  for (const n of [1.65, 3.3]) {
    box(4.02,.22,-n,.35,.09,.75,0xa67350); box(4.18,.35,-n,.06,.27,.75,0xa67350);
    for (const offset of [-.23,.23]) box(4.02,.1,-n+offset,.26,.2,.07,0x53696c);
  }
  // A turquoise beacon with a white central band reads the same from either side.
  post(sign.east,.45,-sign.north,.043,.9,0x384b56);
  post(sign.east,.88,-sign.north,.15,.3,0x00887b);
  post(sign.east,.89,-sign.north,.154,.06,0xf4f6df);
  const vehicle = new THREE.Group(); scene.add(vehicle);
  for (const x of [-.17,.17]) for (const z of [-.14,.14]) {
    const wheel = mesh(cylinder,0x263b44,x,.102,z,.1,.07,.1,vehicle); wheel.rotation.z = Math.PI / 2;
  }
  box(0,.21,0,.34,.19,.47,0xf4efda,vehicle);
  box(0,.26,0,.35,.045,.48,blue,vehicle);
  box(0,.35,.035,.25,.14,.25,0xe7a454,vehicle);
  box(0,.425,.035,.045,.013,.25,0xffdfa2,vehicle);
  box(0,.255,-.241,.24,.085,.024,0x263b44,vehicle);
  for (const x of [-.083,.083]) box(x,.26,-.258,.037,.026,.012,0xa7f1ed,vehicle);

  const radius = .23;
  const ringShape = new THREE.TorusGeometry(radius, .025, 8, 32);
  function ring(color: number) {
    const r = mesh(ringShape,color,0,.07,0,1,1,1); r.rotation.x = -Math.PI/2; return r;
  }
  const goal = ring(0x007969), estimate = ring(orange);
  const pathEast = box(0,.052,0,1,.018,.055,blue);
  const pathNorth = box(3,.053,0,.055,.018,1,blue);
  const chord = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0,.06,0),new THREE.Vector3(3,.06,-4)]);
  const ink = new THREE.LineDashedMaterial({ color: 0x14685e, dashSize: .12, gapSize: .09, depthTest: false, depthWrite: false });
  const diagonal = new THREE.Line(chord, ink);
  diagonal.computeLineDistances(); diagonal.renderOrder = 2; scene.add(diagonal);
  const dots: THREE.Mesh[] = [];
  for (let n = .16; n <= 6.01; n += .2) dots.push(box(3.13,.056,-n,.046,.014,.1,orange));
  for (const item of [goal, pathEast, pathNorth, diagonal, estimate, ...dots]) {
    item.layers.set(1);
    item.castShadow = false;
  }
  overhead.layers.enable(1); // Route annotations are visible only to the observer.
  let current: CampusFrame | undefined, view: View = 'campus';
  let widthPx = 1, heightPx = 1;
  function draw() {
    if (!current) return;
    const firstPerson = view === 'camera';
    scene.background = firstPerson ? sky : null;
    vehicle.visible = !firstPerson;
    if (firstPerson) {
      lens.position.set(current.actual.east, .34, -current.actual.north);
      lens.lookAt(sign.east,.82,-sign.north);
    }
    renderer.render(scene, firstPerson ? lens : overhead);
  }
  function resize() {
    widthPx = host.clientWidth; heightPx = host.clientHeight;
    if (!(widthPx && heightPx)) return;
    const aspect = widthPx / heightPx;
    const half = Math.max(4.35, 5.85 / aspect);
    Object.assign(overhead,{left:-half*aspect,right:half*aspect,top:half,bottom:-half});
    overhead.position.set(9.3,8.3,7.7); overhead.lookAt(1.25,.32,-1.9);
    overhead.updateProjectionMatrix();
    lens.aspect = aspect; lens.updateProjectionMatrix();
    renderer.setSize(widthPx,heightPx,false); draw();
  }
  function update(f: CampusFrame, camera: View) {
    current = f; view = camera;
    vehicle.position.set(f.actual.east,.045,-f.actual.north);
    vehicle.rotation.y = f.northbound ? 0 : -Math.PI/2;
    goal.position.set(turnEast,.071,-f.goal);
    estimate.visible = f.stop !== 'corner' && f.actual.north > 0;
    estimate.position.set(turnEast,.078,-f.estimated.north);
    for (const d of dots) d.visible = estimate.visible && -d.position.z <= f.wheelNorth;
    pathEast.scale.x = Math.max(.001,f.actual.east); pathEast.position.x = f.actual.east / 2;
    pathNorth.scale.z = Math.max(.001,f.actual.north); pathNorth.position.z = -f.actual.north / 2;
    diagonal.visible = f.stop === 'corner' && f.complete;
    draw();
  }
  const observer = new ResizeObserver(resize); observer.observe(host); resize();
  const lost = (event: Event) => { event.preventDefault(); onLoss(); };
  renderer.domElement.addEventListener('webglcontextlost',lost);
  return { update, dispose() {
    observer.disconnect(); renderer.domElement.removeEventListener('webglcontextlost',lost);
    geometries.forEach(g => g.dispose()); materials.forEach(m => m.dispose());
    chord.dispose(); ink.dispose(); sun.shadow.dispose(); renderer.dispose();
    if (!renderer.getContext().isContextLost()) renderer.forceContextLoss();
    renderer.domElement.remove();
  }};
}
