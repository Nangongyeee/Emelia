// Hero: a crowd of ghost rollouts leaves one start pose and fans out to goals all around.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { Crowd, FPS, TASKS, floor, goalRing, lights, loadEpisode, sample, zUp } from './robot.js';

const GHOSTS = 40, HOLD = 2.5, FADE = 0.8;

// One gait-ok episode per angular sector so the goals span the circle; carry tasks weighted up (they read best).
function pick(index, n) {
  const all = [];
  for (const [task, t] of Object.entries(index))
    t.episodes.forEach((e, i) => { if (!e.gait_ok) return; const w = task.includes('carry') ? 3 : 1; for (let k = 0; k < w; k++) all.push({ task, i, e }); });
  const sectors = Array.from({ length: n }, () => []);
  for (const c of all) {
    const a = (Math.atan2(c.e.goal[1], c.e.goal[0]) + 2 * Math.PI) % (2 * Math.PI);
    sectors[Math.floor(a / (2 * Math.PI) * n)].push(c);
  }
  const chosen = new Set(), out = [];
  for (let round = 0; round < 3 && out.length < n; round++)
    for (const s of sectors) {
      const free = s.filter(c => !chosen.has(c.task + c.i));
      if (free.length && out.length < n) { const c = free[Math.floor(Math.random() * free.length)]; chosen.add(c.task + c.i); out.push(c); }
    }
  return out;
}

export async function bloom(canvas, model, index, hud) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d); scene.fog = new THREE.Fog(0x07090d, 11, 22);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 60);
  camera.position.set(-5.4, 7.6, 6.2);
  const controls = new OrbitControls(camera, canvas);
  Object.assign(controls, { enableDamping: true, autoRotate: true, autoRotateSpeed: 0.35, enablePan: false,
    minDistance: 4, maxDistance: 14, maxPolarAngle: Math.PI * 0.47 });
  controls.target.set(0, 0.4, 0); controls.enableZoom = false;
  lights(scene);
  const world = zUp(); scene.add(world); world.add(floor(12));

  const ghost = new THREE.MeshStandardMaterial({ color: 0xdbe7ff, roughness: 0.5, metalness: 0.05, transparent: true,
    opacity: 0.26, depthWrite: false, emissive: 0x1d3a66, emissiveIntensity: 0.6 });
  const ghostDark = ghost.clone(); ghostDark.color.set(0x8aa0c0);
  const boxes = new THREE.MeshStandardMaterial({ roughness: 0.55, metalness: 0, transparent: true, opacity: 0.6,
    depthWrite: false, emissive: 0x111111 });
  const crowd = new Crowd(model, GHOSTS, { light: ghost, dark: ghostDark, boxes });
  world.add(crowd.group);
  const soloMat = new THREE.MeshStandardMaterial({ color: 0xe8eef7, roughness: 0.45, metalness: 0.1 });
  const soloDark = new THREE.MeshStandardMaterial({ color: 0x2a3140, roughness: 0.5, metalness: 0.2 });
  const solo = new Crowd(model, 1, { light: soloMat, dark: soloDark, boxes: new THREE.MeshStandardMaterial({ roughness: 0.55 }) }); solo.group.visible = false; world.add(solo.group);

  let cast = [], t = 0, length = 0, soloIndex = -1;
  const s = new Float32Array(43);
  const trails = new THREE.Group(), goals = new THREE.Group(); world.add(trails, goals);

  async function deal() {
    const picks = pick(index, GHOSTS);
    const eps = await Promise.all(picks.map(c => loadEpisode(`bank/${c.task}/${c.i}.bin`)));
    trails.clear(); goals.clear();
    cast = picks.map((c, k) => {
      const ep = eps[k], color = new THREE.Color(TASKS[c.task].color);
      const pts = new Float32Array(ep.n * 3);
      for (let i = 0; i < ep.n; i++) { pts[3 * i] = ep.f[i * 43 + 36]; pts[3 * i + 1] = ep.f[i * 43 + 37]; pts[3 * i + 2] = 0.006; }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pts, 3));
      const trail = new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 }));
      trails.add(trail);
      const ring = goalRing(color); ring.position.x = c.e.goal[0]; ring.position.y = c.e.goal[1]; goals.add(ring);
      const arrive = Array.from({ length: ep.n }, (_, i) => i).find(i =>
        Math.hypot(ep.f[i * 43 + 36] - c.e.goal[0], ep.f[i * 43 + 37] - c.e.goal[1]) < 0.2) ?? ep.n;
      return { ...c, ep, color, trail, ring, arrive, object: index[c.task].object };
    });
    length = Math.max(...cast.map(c => c.ep.n)) / FPS;
    t = 0; setSolo(-1);
    hud.count.textContent = `${cast.length} rollouts`;
  }

  function setSolo(i) {
    soloIndex = i; solo.group.visible = i >= 0;
    ghost.opacity = ghostDark.opacity = i >= 0 ? 0.07 : 0.26;
    cast.forEach((c, k) => { c.trail.material.opacity = i < 0 || k === i ? 0.85 : 0.12; });
    hud.solo.textContent = i < 0 ? 'Drag to orbit · click a ghost to follow it' :
      `${TASKS[cast[i].task].label} · goal (${cast[i].e.goal[0].toFixed(2)}, ${cast[i].e.goal[1].toFixed(2)}) m · click empty floor to release`;
  }

  const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
  let down = null;
  canvas.addEventListener('pointerdown', e => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', e => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 5) return;
    const r = canvas.getBoundingClientRect();
    mouse.set((e.clientX - r.left) / r.width * 2 - 1, -(e.clientY - r.top) / r.height * 2 + 1);
    ray.setFromCamera(mouse, camera);
    const hit = ray.intersectObjects(crowd.robot, false)[0];
    setSolo(hit && hit.instanceId !== soloIndex ? hit.instanceId : -1);
  });

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize); resize();

  await deal();
  const clock = new THREE.Clock();
  let dealing = false, inView = true;
  new IntersectionObserver(seen => { inView = seen[0].isIntersecting; }, { rootMargin: '80px' }).observe(canvas);
  renderer.setAnimationLoop(() => {
    if (!inView || document.hidden) { clock.getDelta(); return; }
    const dt = Math.min(clock.getDelta(), 0.05);
    controls.update();
    if (!dealing) t += dt;
    let placed = 0;
    cast.forEach((c, k) => {
      const frame = Math.min(Math.floor(t * FPS), c.ep.n - 1);
      sample(c.ep, t, s); crowd.set(k, s, c.object, c.color);
      if (k === soloIndex) solo.set(0, s, c.object, c.color);
      c.trail.geometry.setDrawRange(0, frame + 1);
      const done = frame >= c.arrive;
      placed += done;
      c.ring.material.opacity = done ? 0.95 : 0.3;
      c.ring.scale.setScalar(done ? 1 + 0.25 * Math.exp(-6 * (t - c.arrive / FPS)) : 1);
    });
    crowd.commit(); solo.commit();
    hud.placed.textContent = `${placed} / ${cast.length} placed`;
    const fade = Math.max(0, Math.min(1, (t - length - HOLD) / FADE));
    renderer.domElement.style.opacity = String(1 - 0.85 * fade);
    if (fade >= 1 && !dealing && soloIndex < 0) { dealing = true; deal().then(() => { dealing = false; }); }
    if (soloIndex >= 0 && t > length + HOLD) t = length + HOLD;
    renderer.render(scene, camera);
  });
}
