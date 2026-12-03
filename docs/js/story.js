// Hero: one R³ round at one hard goal (roll out, retain the rare success, rehearse it, roll out again), then a burst of
// the deployed policy's carries to every direction; then the round again.
// PLACEHOLDER until experiments/web_demo/record_goal_story.py's IsaacGym recordings land: crate-carry successes from
// the MuJoCo bank stand in for every role, rotated and scaled about the start so their goal lands on the story goal;
// failures are such rollouts cut short that then tip over.
import * as THREE from 'three';
import { Crowd, FPS, TASKS, floor, goalRing, lights, loadEpisode, sample, zUp } from './robot.js';

const TASK = '10_plasticbox_carry', N = 32, CYAN = 16, SNAPS = 7, SPEED = 1.5, BURST = 48, BURST_SPEED = 1.2;
const GOLD = new THREE.Color(0xffc24d), RED = new THREE.Color(0xff4d4d), WHITE = new THREE.Color(1, 1, 1),
  GONE = new THREE.Color(0x07090d), TEAL = new THREE.Color(0x4cc9f0);
const PHASES = [
  ['Explore', 'π<sub>E</sub> attempts a sparsely covered goal without a reference. Most rollouts fail.', 0],
  ['Filter', 'Executions passing both outcome (S) and process checks (Q<sub>k</sub>) become new references.', 1],
  ['Master & Distill', 'π<sub>M</sub> rehearses the reference in closed loop with PPO, and DAgger distills it back into π<sub>E</sub>.', 2],
  ['Explore', 'Same goal in the next round of π<sub>E</sub>: rare successes turn into reliable skills.', 0],
  ['Omnidirectional', 'After three rounds of Emelia, one policy reaches goals in every direction.', 3],
];

const rand = (a, b) => a + Math.random() * (b - a);

// Rotate an episode about the start and scale it so that a box placed at `from` lands at `to`.
function fit(ep, from, to) {
  const a = Math.atan2(to[1], to[0]) - Math.atan2(from[1], from[0]), k = Math.hypot(to[0], to[1]) / Math.hypot(from[0], from[1]);
  const c = Math.cos(a), s = Math.sin(a), qz = Math.sin(a / 2), qw = Math.cos(a / 2), f = ep.f.slice();
  for (let i = 0; i < ep.n; i++) for (const o of [i * 43, i * 43 + 36]) {
    const x = f[o], y = f[o + 1]; f[o] = k * (c * x - s * y); f[o + 1] = k * (s * x + c * y);
    const [bx, by, bz, bw] = f.subarray(o + 3, o + 7);   // xyzw, rotated by the yaw quaternion from the left
    f.set([qw * bx - qz * by, qw * by + qz * bx, qw * bz + qz * bw, qw * bw - qz * bz], o + 3);
  }
  return { n: ep.n, f };
}

// Seconds until the box first comes within 20 cm of the goal.
function arrival(ep, g) {
  for (let i = 0; i < ep.n; i++) if (Math.hypot(ep.f[i * 43 + 36] - g[0], ep.f[i * 43 + 37] - g[1]) < 0.2) return i / FPS;
  return (ep.n - 1) / FPS;
}

// Frozen pose tipped by u (0..1) of 80 degrees about the point under the pelvis; the box drops.
const _tilt = new THREE.Quaternion(), _q = new THREE.Quaternion(), _v = new THREE.Vector3();
function tip(s, u, axis) {
  _tilt.setFromAxisAngle(axis, 1.4 * u * u);
  _v.set(0, 0, s[2]).applyQuaternion(_tilt); s[0] += _v.x; s[1] += _v.y; s[2] = _v.z;
  _q.set(s[3], s[4], s[5], s[6]).premultiply(_tilt); s.set([_q.x, _q.y, _q.z, _q.w], 3);
  s[38] += (0.15 - s[38]) * Math.min(1, 2 * u);
}

function loopRing(el) {
  const c = [100, 78], R = 46, span = 2 * Math.PI / 3, gap = 0.14;
  const at = (a, r = R) => [c[0] + r * Math.cos(a), c[1] + r * Math.sin(a)];
  const a0 = k => -Math.PI / 2 + k * span + gap;
  const arcs = [0, 1, 2].map(k => { const p = at(a0(k)), q = at(a0(k) + span - 2 * gap);
    return `<path d="M${p} A${R} ${R} 0 0 1 ${q}"/>`; }).join('');
  const labels = ['Explore', 'Master', 'Distill'].map((name, k) => {
    const m = a0(k) + span / 2 - gap, [x, y] = at(m, R + 14), anchor = Math.abs(Math.cos(m)) < 0.3 ? 'middle' : Math.cos(m) > 0 ? 'start' : 'end';
    return `<text class="label" x="${x}" y="${y + (Math.sin(m) > 0.5 ? 10 : 4)}" text-anchor="${anchor}">${name}</text>`; }).join('');
  el.innerHTML = `<svg viewBox="0 0 200 160">${arcs}${labels}<circle class="ping" cx="${c[0]}" cy="${c[1]}" r="${R}"/>` +
    `<circle class="dot" r="5"/><text class="phase" x="${c[0]}" y="${c[1] + 3}" text-anchor="middle"></text>` +
    `<text class="round" x="${c[0]}" y="${c[1] + 19}" text-anchor="middle"></text></svg>`;
  const paths = el.querySelectorAll('path'), texts = el.querySelectorAll('.label'), dot = el.querySelector('.dot');
  let shown = null;
  return (k, u, round, name) => {
    if (name !== shown) {   // restart the switch animation
      shown = name; el.querySelector('.phase').textContent = name;
      el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
    }
    paths.forEach((p, j) => { p.classList.toggle('on', j === k || k === 3); p.classList.toggle('done', j < k && k < 3); });
    texts.forEach((t, j) => t.classList.toggle('on', j === k || k === 3));
    const [x, y] = at(k < 0 || k === 3 ? -Math.PI / 2 : a0(k) + (span - 2 * gap) * u);
    dot.setAttribute('cx', x); dot.setAttribute('cy', y); dot.style.opacity = k === 3 ? 0 : 1;
    el.querySelector('.round').textContent = round ? `round ${round}` : '';
  };
}

export async function story(canvas, model, index, hud) {
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x07090d); scene.fog = new THREE.Fog(0x07090d, 9, 20);
  const camera = new THREE.PerspectiveCamera(38, 1, 0.05, 60);
  lights(scene);
  const world = zUp(); scene.add(world); world.add(floor(12));
  const object = index[TASK].object;

  const ghost = (color, opacity, emissive) => new THREE.MeshStandardMaterial({ color, roughness: 0.5, metalness: 0.05,
    transparent: true, opacity, depthWrite: false, emissive, emissiveIntensity: 0.6 });
  const boxMat = () => new THREE.MeshStandardMaterial({ roughness: 0.55, transparent: true, opacity: 0.6, depthWrite: false });
  const white = new Crowd(model, N, { light: ghost(0xffffff, 0.3, 0x0b1626), dark: ghost(0x9aa6b8, 0.3, 0x0b1626), boxes: boxMat() });
  const teal = new Crowd(model, CYAN, { light: ghost(TEAL, 0.3, 0x0a2a3a), dark: ghost(0x2f6f86, 0.3, 0x0a2a3a), boxes: boxMat() });
  const snapLight = ghost(GOLD, 0, 0x3a2600), snapDark = ghost(0x8a6a2a, 0, 0x3a2600), snapBox = boxMat();
  const snaps = new Crowd(model, SNAPS, { light: snapLight, dark: snapDark, boxes: snapBox });
  const ring = goalRing(GOLD), trails = new THREE.Group();
  world.add(white.group, teal.group, snaps.group, ring, trails);

  const dot = document.createElement('canvas'); dot.width = dot.height = 32;
  const g2 = dot.getContext('2d'), grad = g2.createRadialGradient(16, 16, 0, 16, 16, 16);
  grad.addColorStop(0, '#fff'); grad.addColorStop(1, 'rgba(255,255,255,0)'); g2.fillStyle = grad; g2.fillRect(0, 0, 32, 32);
  const P = 600, pPos = new Float32Array(P * 3).fill(-100), pFrom = new Float32Array(P * 3), pLife = new Float32Array(P).fill(1);
  const pGeo = new THREE.BufferGeometry(); pGeo.setAttribute('position', new THREE.BufferAttribute(pPos, 3));
  const particles = new THREE.Points(pGeo, new THREE.PointsMaterial({ size: 0.07, color: 0x9fe3ff, map: new THREE.CanvasTexture(dot),
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
  particles.frustumCulled = false; world.add(particles);

  // finale: gait-ok carry rollouts of the deployed policy, one per direction, all leaving the start at once
  const burst = new Crowd(model, BURST, { light: ghost(0xffffff, 0.28, 0x0b1626), dark: ghost(0x9aa6b8, 0.28, 0x0b1626), boxes: boxMat() });
  const burstTrails = new THREE.Group();
  const wave = new THREE.Mesh(new THREE.RingGeometry(0.96, 1, 128), new THREE.MeshBasicMaterial({ color: GOLD, transparent: true,
    opacity: 0, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending }));
  wave.position.z = 0.01; burst.group.visible = false; world.add(burst.group, burstTrails, wave);
  async function loadBurst() {
    const sectors = Array.from({ length: BURST }, () => []);
    for (const [task, t] of Object.entries(index)) if (task.includes('carry')) t.episodes.forEach((e, i) => {
      if (!e.gait_ok || Math.hypot(e.goal[0], e.goal[1]) < 1.2) return;
      sectors[Math.floor((Math.atan2(e.goal[1], e.goal[0]) / (2 * Math.PI) + 1) % 1 * BURST)].push({ task, i, e });
    });
    const picks = sectors.filter(s => s.length).map(s => s[Math.floor(Math.random() * s.length)]);
    const eps = await Promise.all(picks.map(c => loadEpisode(`bank/${c.task}/${c.i}.bin`)));
    return picks.map((c, k) => ({ ep: eps[k], arrive: arrival(eps[k], c.e.goal), object: index[c.task].object,
      color: new THREE.Color(TASKS[c.task].color) }));
  }
  let burstRuns, bursting;

  const setLoop = loopRing(hud.loop);
  const all = index[TASK].episodes.map((e, i) => ({ e, i, r: Math.hypot(e.goal[0], e.goal[1]), a: Math.atan2(e.goal[1], e.goal[0]) }));
  const far = [...all].sort((p, q) => q.r - p.r).slice(0, Math.ceil(all.length * 0.3));
  const goals = [];
  for (const c of far) if (goals.length < 3 && goals.every(g => Math.abs(Math.atan2(Math.sin(g.a - c.a), Math.cos(g.a - c.a))) > 1.6)) goals.push(c);
  const goal = goals.reduce((p, q) => q.r < p.r ? q : p);   // the nearest of the far, well-separated goals

  async function prepare(g) {
    const G = g.e.goal.slice(0, 2);
    const others = all.filter(c => c !== g).sort((p, q) => Math.abs(Math.log(p.r / g.r)) - Math.abs(Math.log(q.r / g.r))).slice(0, N - 1);
    const eps = await Promise.all([g, ...others].map(c => loadEpisode(`bank/${TASK}/${c.i}.bin`)));
    const runs = eps.map((ep, k) => k ? fit(ep, others[k - 1].e.goal, G) : ep);
    const plan = cut => runs.map((ep, k) => { const arrive = arrival(ep, G), b = rand(0, 2 * Math.PI);
      return { ep, arrive, cut: cut(k, arrive), axis: new THREE.Vector3(Math.cos(b), Math.sin(b), 0) }; });
    const late = new Set([...Array(N - 1).keys()].map(k => k + 1).sort(() => Math.random() - 0.5).slice(0, 3));
    const gold = { ep: runs[0], arrive: arrival(runs[0], G) };
    const rehearse = Array.from({ length: CYAN }, () => {
      const a = Math.atan2(G[1], G[0]) + rand(-0.04, 0.04), r = Math.hypot(G[0], G[1]) * rand(0.97, 1.03);
      return { ep: fit(gold.ep, G, [r * Math.cos(a), r * Math.sin(a)]), off: rand(0, 0.6) };
    });
    return { G, gold, rehearse,
      first: plan((k, t) => k ? t * rand(0.2, 0.95) : null),
      again: plan((k, t) => late.has(k) ? t * rand(0.45, 0.95) : null) };
  }

  let cyc, next, phase = 0, tau = 0, glow = 0, tube = null;
  const s = new Float32Array(43), col = new THREE.Color(), pelvis = Array.from({ length: CYAN }, () => [0, 0, 0]);

  function begin(c) {
    cyc = c;
    ring.position.set(c.G[0], c.G[1], 0.004); ring.material.opacity = 0.9;
    trails.clear();
    for (const run of c.first) {
      const pts = new Float32Array(run.ep.n * 3);
      for (let i = 0; i < run.ep.n; i++) pts.set([run.ep.f[i * 43 + 36], run.ep.f[i * 43 + 37], 0.006], 3 * i);
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pts, 3));
      trails.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ transparent: true, depthWrite: false })));
    }
    if (tube) { world.remove(tube); tube.geometry.dispose(); }
    const path = [];
    for (let i = 0; i <= Math.min(c.gold.arrive * FPS + 10, c.gold.ep.n - 1); i += 2)
      path.push(new THREE.Vector3(c.gold.ep.f[i * 43 + 36], c.gold.ep.f[i * 43 + 37], c.gold.ep.f[i * 43 + 38]));
    tube = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(path), 400, 0.035, 10),
      new THREE.MeshBasicMaterial({ color: GOLD, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    tube.geometry.setDrawRange(0, 0); world.add(tube);
    for (let j = 0; j < SNAPS; j++) { sample(c.gold.ep, j / (SNAPS - 1) * c.gold.arrive, s); snaps.set(j, s, object, GOLD); }
    snaps.commit(); snaps.group.visible = false; teal.group.visible = false;
    pPos.fill(-100); pLife.fill(1); glow = 0;
    white.group.visible = trails.visible = ring.visible = true; burst.group.visible = burstTrails.visible = false;
    phase = 0; tau = 0; setPhase(0);
    next = prepare(goal);   // fresh failures and rehearsals for the next pass
  }

  function startBurst(runs) {
    bursting = runs; burstTrails.clear();
    for (const r of runs) {
      const pts = new Float32Array(r.ep.n * 3);
      for (let i = 0; i < r.ep.n; i++) pts.set([r.ep.f[i * 43 + 36], r.ep.f[i * 43 + 37], 0.006], 3 * i);
      const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pts, 3));
      burstTrails.add(new THREE.Line(geo, new THREE.LineBasicMaterial({ color: r.color, transparent: true, opacity: 0.55, depthWrite: false })));
    }
    white.group.visible = trails.visible = ring.visible = tube.visible = false;
    burst.group.visible = burstTrails.visible = true;
    setPhase(4); overview(); camera.position.copy(aimPos); target.copy(aimTarget);
  }

  function setPhase(p) {
    phase = p; tau = 0;
    hud.caption.innerHTML = `<b>${PHASES[p][0]}</b>${PHASES[p][1]}`;
    hud.caption.classList.remove('rise'); void hud.caption.offsetWidth; hud.caption.classList.add('rise');
    snaps.group.visible = p >= 1 && p < 4; teal.group.visible = p === 2;
    if (p === 2 || p === 3) for (let k = 1; k < N; k++) white.hideAt(k);
  }

  const duration = p => p === 0 ? cyc.gold.arrive / SPEED + 2.2 : p === 1 ? 3.6 : p === 2 ? (cyc.gold.arrive + 0.6) / SPEED + 1.2 :
    p === 3 ? Math.max(...cyc.again.map(r => r.cut === null ? r.arrive : r.cut + 3)) / SPEED + 2.2 :
    Math.min(Math.max(...bursting.map(r => r.arrive)) / BURST_SPEED + 4, 16);

  function runWhite(plan, te) {
    let placed = 0;
    plan.forEach((run, k) => {
      const trail = trails.children[k], tc = run.cut ?? Infinity, gone = te - tc;
      if (gone > 3) { white.hideAt(k); trail.visible = false; return; }
      sample(run.ep, Math.min(te, tc), s);
      const done = run.cut === null && te >= run.arrive;
      placed += done;
      if (gone > 0) { tip(s, Math.min(gone / 1.4, 1), run.axis); col.copy(RED).lerp(GONE, Math.min(Math.max((gone - 1.2) / 1.8, 0), 1)); }
      else col.copy(done ? GOLD : WHITE);
      white.set(k, s, object, col); white.tint(k, col);
      trail.visible = true; trail.geometry.setDrawRange(0, Math.floor(Math.min(te, tc, run.ep.n / FPS) * FPS) + 1);
      trail.material.color.copy(col); trail.material.opacity = done ? 0.9 : gone > 0 ? 0.6 : 0.3;
    });
    return placed;
  }

  function rehearse(te, dt) {
    cyc.rehearse.forEach((r, k) => {
      sample(r.ep, Math.max(te - r.off, 0), s); teal.set(k, s, object, TEAL); pelvis[k] = [s[0], s[1], s[2]];
    });
    sample(cyc.gold.ep, 0, s); white.set(0, s, object, WHITE); white.tint(0, col.copy(WHITE).multiplyScalar(1 + 1.5 * glow));
    const spawn = te > 0.25 * cyc.gold.arrive ? Math.round(260 * dt) : 0;
    for (let i = 0, made = 0; i < P && made < spawn; i++) if (pLife[i] >= 1) {
      pFrom.set(pelvis[Math.floor(Math.random() * CYAN)], 3 * i); pLife[i] = rand(0, 0.1); made++;
    }
  }

  function particlesStep(dt) {
    let arrived = 0;
    for (let i = 0; i < P; i++) {
      if (pLife[i] >= 1) { pPos[3 * i + 2] = -100; continue; }
      pLife[i] += dt / 1.3; const u = Math.min(pLife[i], 1), w = 1 - u;
      const fx = pFrom[3 * i], fy = pFrom[3 * i + 1], fz = pFrom[3 * i + 2], to = [0, 0, 0.8];
      const cx = fx / 2, cy = fy / 2, cz = Math.max(fz, to[2]) + 1.2;
      pPos[3 * i] = w * w * fx + 2 * w * u * cx + u * u * to[0];
      pPos[3 * i + 1] = w * w * fy + 2 * w * u * cy + u * u * to[1];
      pPos[3 * i + 2] = w * w * fz + 2 * w * u * cz + u * u * to[2];
      if (pLife[i] >= 1) arrived++;
    }
    pGeo.attributes.position.needsUpdate = true;
    glow = Math.min(1, glow * Math.exp(-dt) + arrived * 0.01);
  }

  const aimTarget = new THREE.Vector3(), aimPos = new THREE.Vector3();
  function aim(G, pull) {
    const gx = G[0], gz = -G[1], L = Math.hypot(gx, gz), dx = gx / L, dz = gz / L, d = (2.6 + 1.3 * L) * pull;
    aimTarget.set(gx / 2, 0.45, gz / 2);
    aimPos.set(gx / 2 - dz * d * 0.8 - dx * d * 0.35, 0.45 + d * 0.75, gz / 2 + dx * d * 0.8 - dz * d * 0.35);
  }
  function overview() {   // high above the start, slowly circling
    const a = 0.7 + 0.05 * tau;
    aimTarget.set(0, 0.3, 0); aimPos.set(8.8 * Math.sin(a), 8.2, 8.8 * Math.cos(a));
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    if (w > 900) camera.setViewOffset(w, h, -0.17 * w, 0, w, h); else camera.clearViewOffset();   // clear of the title
    camera.updateProjectionMatrix();
  }
  addEventListener('resize', resize); resize();

  begin(await prepare(goal));
  burstRuns = loadBurst();
  aim(cyc.G, 1); camera.position.copy(aimPos);
  const target = aimTarget.clone(), clock = new THREE.Clock();
  let switching = false;
  renderer.setAnimationLoop(() => {
    const dt = Math.min(clock.getDelta(), 0.05);
    if (!switching) tau += dt;
    const te = tau * SPEED, dur = duration(phase), u = Math.min(tau / dur, 1);
    if (phase === 0 || phase === 3) {
      const placed = runWhite(phase === 0 ? cyc.first : cyc.again, te);
      hud.tally.textContent = `${placed} / ${N} placed`;
      if (phase === 3) { tube.material.opacity = 0.35; snapLight.opacity = snapDark.opacity = 0.05; }
    } else if (phase === 1) {
      sample(cyc.gold.ep, cyc.gold.ep.n, s); white.set(0, s, object, GOLD);
      white.tint(0, col.copy(GOLD).lerp(GONE, Math.min(Math.max((tau - 1.6) / 1.4, 0), 1)));
      for (let k = 1; k < N; k++) white.hideAt(k);
      for (const t of trails.children) t.visible = t === trails.children[0];
      tube.geometry.setDrawRange(0, Math.floor(Math.min(tau / 1.6, 1) * tube.geometry.index.count / 6) * 6);
      tube.material.opacity = 0.9;
      snapLight.opacity = snapDark.opacity = 0.32 * Math.min(Math.max((tau - 0.6) / 1.2, 0), 1); snapBox.opacity = snapLight.opacity * 0.5;
      hud.tally.textContent = 'reference retained';
    } else if (phase === 2) {
      rehearse(te, dt);
      for (const t of trails.children) t.visible = false;
      tube.material.opacity = 0.6; snapLight.opacity = snapDark.opacity = 0.12; snapBox.opacity = 0.06;
      hud.tally.textContent = `${CYAN} closed-loop PPO rehearsals`;
    } else {
      const tb = tau * BURST_SPEED, reach = [];
      bursting.forEach((r, k) => {
        sample(r.ep, tb, s); reach.push(Math.hypot(s[36], s[37]));
        col.copy(tb >= r.arrive ? r.color : WHITE); burst.set(k, s, r.object, col); burst.tint(k, col);
        burstTrails.children[k].geometry.setDrawRange(0, Math.floor(Math.min(tb, r.ep.n / FPS) * FPS) + 1);
      });
      burst.commit();
      reach.sort((p, q) => p - q);   // the frontier: a ring at the boxes' 80th-percentile distance from the start
      wave.scale.setScalar(reach[Math.floor(0.8 * reach.length)] + 0.35);
      wave.material.opacity = 0.7 * Math.min(1, tau / 0.5) * Math.min(1, (dur - tau) / 1.5);
      hud.tally.textContent = '';
    }
    particlesStep(dt);
    white.commit(); teal.commit();

    if (phase === 4) overview(); else aim(cyc.G, 1);
    const k = 1 - Math.exp(-1.6 * dt);
    camera.position.lerp(aimPos, k); target.lerp(aimTarget, k); camera.lookAt(target);
    setLoop(PHASES[phase][2], u, null, PHASES[phase][0]);
    // the second roll-out and the burst fade out at their ends; the burst fades in
    const fadeOut = 1 - 0.85 * Math.max(0, (tau - dur + 0.8) / 0.8);
    renderer.domElement.style.opacity = String(phase === 3 ? fadeOut : phase === 4 ? Math.min(fadeOut, 0.15 + tau / 0.5) : 1);

    if (tau >= dur && !switching) {
      if (phase < 3) setPhase(phase + 1);
      else {
        switching = true;
        (phase === 3 ? burstRuns.then(startBurst) : next.then(begin)).then(() => { switching = false; });
      }
    }
    renderer.render(scene, camera);
  });
}
