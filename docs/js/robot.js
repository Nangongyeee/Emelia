// G1 + box playback in the browser: meshes from assets/g1.{json,bin} (experiments/web_demo/build_assets.py), episodes from
// bank/<task>/<n>.bin (build_bank.py: int16 frames at 25 Hz), forward kinematics of the MuJoCo tree, one InstancedMesh
// per geom so a crowd of robots costs one draw call per geom.
import * as THREE from 'three';

export const FPS = 25, WIDTH = 43;
const SCALE = new Float32Array(WIDTH).map((_, i) => i < 3 || (i >= 36 && i < 39) ? 1e-3 : i < 7 || i >= 39 ? 1 / 32767 : 1e-4);
const ONE = new THREE.Vector3(1, 1, 1);
const v3 = a => new THREE.Vector3(a[0], a[1], a[2]);
const wxyz = a => new THREE.Quaternion(a[1], a[2], a[3], a[0]);
const pose = p => new THREE.Matrix4().compose(v3(p), wxyz(p.slice(3)), ONE);

export const TASKS = {
  '01_largebox_carry': { label: 'Carry · large box', color: '#f5a524' },
  '10_plasticbox_carry': { label: 'Carry · crate', color: '#4cc9f0' },
  '02_smallbox_carry': { label: 'Carry · small box', color: '#f472b6' },
  '09_largebox_push': { label: 'Push · large box', color: '#a3e635' },
  '03_plasticbox_push': { label: 'Push · crate', color: '#a78bfa' },
};

export async function loadModel(base) {
  const [model, bin] = await Promise.all([
    fetch(base + 'g1.json').then(r => r.json()), fetch(base + 'g1.bin').then(r => r.arrayBuffer())]);
  model.geometries = model.meshes.map(m => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(bin, m.offset, m.vertices * 3), 3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(bin, m.offset + m.vertices * 12, m.faces * 3), 1));
    g.computeVertexNormals();
    return g;
  });
  for (const b of model.bodies) { b.local = new THREE.Matrix4().compose(v3(b.pos), wxyz(b.quat), ONE); b.axisV = v3(b.axis); }
  for (const g of model.geoms) g.local = pose(g.pose);
  for (const o of Object.values(model.objects)) o.local = pose(o.pose);
  return model;
}

export async function loadEpisode(url) {
  const raw = new Int16Array(await (await fetch(url)).arrayBuffer());
  const f = new Float32Array(raw.length);
  for (let i = 0; i < raw.length; i++) f[i] = raw[i] * SCALE[i % WIDTH];
  return { n: raw.length / WIDTH, f };
}

// State at time t [s] (held at the last frame), into out (Float32Array(43)).
export function sample(ep, t, out) {
  const k = Math.min(Math.max(t * FPS, 0), ep.n - 1), i = Math.floor(k), j = Math.min(i + 1, ep.n - 1), u = k - i;
  for (let c = 0; c < WIDTH; c++) out[c] = ep.f[i * WIDTH + c] * (1 - u) + ep.f[j * WIDTH + c] * u;
  for (const q of [3, 39]) {
    const n = Math.hypot(out[q], out[q + 1], out[q + 2], out[q + 3]);
    for (let c = 0; c < 4; c++) out[q + c] /= n;
  }
  return out;
}

const _r = new THREE.Matrix4(), _p = new THREE.Vector3(), _q = new THREE.Quaternion();

export function fk(model, s, world) {
  model.bodies.forEach((b, i) => {
    if (b.parent < 0) { world[i].compose(_p.set(s[0], s[1], s[2]), _q.set(s[3], s[4], s[5], s[6]), ONE); return; }
    world[i].multiplyMatrices(world[b.parent], b.local);
    if (b.joint >= 0) world[i].multiply(_r.makeRotationAxis(b.axisV, s[7 + b.joint]));
  });
}

export function boxMatrix(model, object, s, out) {
  return out.compose(_p.set(s[36], s[37], s[38]), _q.set(s[39], s[40], s[41], s[42]), ONE).multiply(model.objects[object].local);
}

// count robots (and their boxes) drawn with shared materials; set(i, state, object) places robot i.
export class Crowd {
  constructor(model, count, { light, dark, boxes }) {
    this.model = model; this.group = new THREE.Group();
    this.world = model.bodies.map(() => new THREE.Matrix4());
    this.robot = model.geoms.map(g => {
      const m = new THREE.InstancedMesh(model.geometries[g.mesh], g.dark ? dark : light, count);
      m.frustumCulled = false; m.userData.crowd = this; this.group.add(m);
      m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3).fill(1), 3); return m;
    });
    boxes.flatShading = true; boxes.side = THREE.DoubleSide;   // thin-walled training meshes: no smoothed normals
    this.boxes = Object.fromEntries(Object.entries(model.objects).map(([name, o]) => {
      const m = new THREE.InstancedMesh(model.geometries[o.mesh], boxes, count);
      m.frustumCulled = false; m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3).fill(1), 3);
      this.group.add(m); return [name, m];
    }));
    this.hide = new THREE.Matrix4().makeScale(0, 0, 0); this.tmp = new THREE.Matrix4();
    for (let i = 0; i < count; i++) for (const m of [...this.robot, ...Object.values(this.boxes)]) m.setMatrixAt(i, this.hide);
  }
  set(i, s, object, color) {
    fk(this.model, s, this.world);
    this.model.geoms.forEach((g, k) => this.robot[k].setMatrixAt(i, this.tmp.multiplyMatrices(this.world[g.body], g.local)));
    for (const [name, m] of Object.entries(this.boxes)) {
      m.setMatrixAt(i, name === object ? boxMatrix(this.model, object, s, this.tmp) : this.hide);
      if (name === object && color) m.setColorAt(i, color);
    }
  }
  tint(i, color) { for (const m of this.robot) m.setColorAt(i, color); }
  hideAt(i) { for (const m of [...this.robot, ...Object.values(this.boxes)]) m.setMatrixAt(i, this.hide); }
  commit() {
    for (const m of [...this.robot, ...Object.values(this.boxes)]) {
      m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true;
    }
  }
}

// MuJoCo is z-up; three.js y-up. Everything in MuJoCo coordinates goes under this group.
export function zUp() { const g = new THREE.Group(); g.rotation.x = -Math.PI / 2; return g; }

// Dark floor with optional range rings (1, 2, 3 m) and a faint grid, in MuJoCo coordinates.
export function floor(radius = 9, defaultRings = true) {
  const g = new THREE.Group();
  const disk = new THREE.Mesh(new THREE.CircleGeometry(radius, 96),
    new THREE.MeshStandardMaterial({ color: 0x0d1117, roughness: 0.95, metalness: 0 }));
  disk.receiveShadow = true; g.add(disk);
  const grid = new THREE.GridHelper(radius * 2, radius * 4, 0x1b2430, 0x141b24);
  grid.rotation.x = Math.PI / 2; grid.position.z = 0.001; g.add(grid);
  if (defaultRings) {
    for (const r of [1, 2, 3]) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(r - 0.006, r + 0.006, 128),
        new THREE.MeshBasicMaterial({ color: 0x2b3a4d, transparent: true, opacity: 0.8 }));
      ring.position.z = 0.002; g.add(ring);
    }
  }
  return g;
}

export function goalRing(color) {
  const m = new THREE.Mesh(new THREE.RingGeometry(0.17, 0.2, 48),
    new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.35, side: THREE.DoubleSide, depthWrite: false }));
  m.position.z = 0.004; return m;
}

export function lights(scene, shadows = false) {
  scene.add(new THREE.HemisphereLight(0xbfd4ff, 0x0b0f14, 0.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(4, 8, 3);
  if (shadows) {
    sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
    Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 1, far: 20 });
  }
  scene.add(sun);
  return sun;
}
