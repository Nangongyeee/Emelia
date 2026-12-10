// "Point anywhere": click the floor, the nearest verified goal of the chosen task plays.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Crowd, FPS, TASKS, floor, goalRing, lights, loadEpisode, sample, zUp } from './robot.js';

export async function pointAnywhere(canvas, model, index, ui) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d); scene.fog = new THREE.Fog(0x07090d, 7, 14);
  const camera = new THREE.PerspectiveCamera(36, 1, 0.05, 50);
  camera.position.set(-3.0, 4.4, 3.4);
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, enablePan: false, enableZoom: false, maxPolarAngle: Math.PI * 0.45 });
  controls.target.set(0.3, 0.3, 0);
  lights(scene, true);
  const world = zUp(); scene.add(world);
  const ground = floor(7, false); world.add(ground);

  const light = new THREE.MeshStandardMaterial({ color: 0xe8eef7, roughness: 0.45, metalness: 0.1 });
  const dark = new THREE.MeshStandardMaterial({ color: 0x2a3140, roughness: 0.5, metalness: 0.2 });
  const boxes = new THREE.MeshStandardMaterial({ roughness: 0.55 });
  const robot = new Crowd(model, 1, { light, dark, boxes });
  robot.group.traverse(o => { o.castShadow = true; });
  world.add(robot.group);

  const start = new THREE.Mesh(new THREE.CircleGeometry(0.12, 32), new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.25 }));
  start.position.z = 0.003;
  const cursor = goalRing(0xffffff); cursor.scale.setScalar(0.5);
  const target = goalRing(0xffffff), trailGeo = new THREE.BufferGeometry();
  const trail = new THREE.Line(trailGeo, new THREE.LineBasicMaterial({ transparent: true, opacity: 0.9 }));
  const area = new THREE.Group();
  world.add(area, start, cursor, target, trail);

  let task = '01_largebox_carry', ep = null, entry = null, t = 0, arrive = 0, rMin = 0.4, rMax = 2.5;
  const s = new Float32Array(43);

  // Two rings per task: inner = 5th percentile of goal distances; outer = the shortest of the 16 sectors' 95th
  // percentiles, so every direction inside the outer ring has verified goals.
  function computeAnnulus(episodes) {
    const q = (v, p) => { v.sort((a, b) => a - b); return v[Math.min(v.length - 1, Math.floor(v.length * p))]; };
    const dists = episodes.map(e => Math.hypot(e.goal[0], e.goal[1]));
    const sectors = Array.from({ length: 16 }, () => []);
    for (const e of episodes) sectors[Math.floor((Math.atan2(e.goal[1], e.goal[0]) + Math.PI) / (2 * Math.PI) * 16) % 16].push(Math.hypot(...e.goal));
    const hi = Math.min(...sectors.filter(s => s.length > 3).map(s => q(s, 0.95)));
    return [Math.max(0.25, q(dists, 0.05)), hi];
  }
  const inside = (x, y) => { const r = Math.hypot(x, y); return r >= rMin && r <= rMax; };

  function drawArea(color) {
    area.clear();
    // Subtle translucent ring fill between rMin and rMax
    const band = new THREE.Mesh(
      new THREE.RingGeometry(rMin, rMax, 128),
      new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.07, depthWrite: false, side: THREE.DoubleSide })
    );
    band.position.z = 0.002;
    area.add(band);
    // Crisp inner (min radius) and outer (max radius) boundary circles only
    for (const r of [rMin, rMax]) {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(r - 0.012, r + 0.012, 128),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.72, depthWrite: false, side: THREE.DoubleSide })
      );
      ring.position.z = 0.003;
      area.add(ring);
    }
  }

  function nearest(x, y) {
    let best = -1, d = Infinity;
    index[task].episodes.forEach((e, i) => { const k = Math.hypot(e.goal[0] - x, e.goal[1] - y); if (k < d) { d = k; best = i; } });
    return best;
  }

  function setTask(name) {
    task = name; [rMin, rMax] = computeAnnulus(index[task].episodes);
    drawArea(new THREE.Color(TASKS[task].color));
    ui.chips.querySelectorAll('button').forEach(b => b.classList.toggle('on', b.dataset.task === task));
    ui.count.textContent = `Click inside the ring (${rMin.toFixed(2)}–${rMax.toFixed(2)} m) to send the robot there`;
    pickRandom();
  }

  async function play(i) {
    entry = index[task].episodes[i];
    ep = await loadEpisode(`bank/${task}/${i}.bin`);
    const color = new THREE.Color(TASKS[task].color);
    target.material.color.copy(color); target.position.set(entry.goal[0], entry.goal[1], 0.004);
    const pts = new Float32Array(ep.n * 3);
    for (let k = 0; k < ep.n; k++) { pts[3 * k] = ep.f[k * 43 + 36]; pts[3 * k + 1] = ep.f[k * 43 + 37]; pts[3 * k + 2] = 0.006; }
    trailGeo.setAttribute('position', new THREE.BufferAttribute(pts, 3)); trail.material.color.copy(color);
    arrive = Array.from({ length: ep.n }, (_, k) => k).find(k =>
      Math.hypot(ep.f[k * 43 + 36] - entry.goal[0], ep.f[k * 43 + 37] - entry.goal[1]) < 0.2) ?? ep.n;
    ui.info.innerHTML = `<b>${TASKS[task].label}</b><span>goal (${entry.goal[0].toFixed(2)}, ${entry.goal[1].toFixed(2)}) m` +
      ` · ${Math.hypot(...entry.goal).toFixed(2)} m from the start</span>`;
    t = 0;
  }

  function pickRandom() { play(Math.floor(Math.random() * index[task].episodes.length)); }

  for (const [name, meta] of Object.entries(TASKS)) {
    const b = document.createElement('button'); b.textContent = meta.label; b.dataset.task = name;
    b.style.setProperty('--c', meta.color); b.onclick = () => setTask(name); ui.chips.append(b);
  }
  ui.random.onclick = pickRandom;

  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2(), local = new THREE.Vector3();
  function onFloor(e) {
    const r = canvas.getBoundingClientRect();
    mouse.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObject(ground.children[0], false)[0];
    return hit && world.worldToLocal(local.copy(hit.point));
  }
  canvas.addEventListener('pointermove', e => {
    const p = onFloor(e); cursor.visible = !!p;
    if (!p) return;
    const ok = inside(p.x, p.y);
    cursor.position.set(p.x, p.y, 0.005); cursor.material.opacity = ok ? 0.95 : 0.0;
    canvas.style.cursor = ok ? 'crosshair' : 'not-allowed';
    ui.count.textContent = ok
      ? `Click to send the robot here (${Math.hypot(p.x, p.y).toFixed(2)} m)`
      : `Outside reachable ring (${rMin.toFixed(2)}–${rMax.toFixed(2)} m)`;
  });
  let down = null;
  canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const p = onFloor(e); if (p && inside(p.x, p.y)) play(nearest(p.x, p.y));
  });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize); resize();
  setTask(task);

  const clock = new THREE.Clock(), follow = new THREE.Vector3();
  let inView = true;
  new IntersectionObserver(seen => { inView = seen[0].isIntersecting; }, { rootMargin: '80px' }).observe(canvas);
  renderer.setAnimationLoop(() => {
    if (!inView || document.hidden) { clock.getDelta(); return; }
    t += Math.min(clock.getDelta(), 0.05);
    if (ep) {
      sample(ep, t, s); robot.set(0, s, index[task].object, new THREE.Color(TASKS[task].color)); robot.commit();
      follow.set(s[0] / 2, 0.4, -s[1] / 2).sub(controls.target).multiplyScalar(0.04);   // MuJoCo (x, y) -> three (x, -z)
      controls.target.add(follow); camera.position.add(follow);
      const frame = Math.min(Math.floor(t * FPS), ep.n - 1);
      trail.geometry.setDrawRange(0, frame + 1);
      target.material.opacity = frame >= arrive ? 0.95 : 0.35;
      if (t > ep.n / FPS + 2) t = 0;
    }
    controls.update();
    renderer.render(scene, camera);
  });
}
