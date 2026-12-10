// Section 04: short clips on counter-rotating 3D rings. Drag spins a ring (with inertia), a click opens the clip;
// only the clips facing the viewer play.
const W = 260, H = 217, GAP = 28, FRONT = 34;

export function reel(root, lightbox, rows) {
  let dragged = false;
  const rings = rows.map(({ title, clips }, r) => {
    const n = clips.length, R = Math.max(560, n * (W + GAP) / (2 * Math.PI));
    const lane = document.createElement('div');
    lane.className = 'lane';
    lane.innerHTML = `<p class="lane-title"><span>${String(r + 1).padStart(2, '0')}</span>${title}</p><div class="ring"></div>`;
    const ring = lane.querySelector('.ring');
    const cards = clips.map((c, i) => {
      const card = document.createElement('figure');
      card.className = 'card';
      card.style.transform = `rotateY(${i * 360 / n}deg) translateZ(${R}px)`;
      card.innerHTML = `<video src="${c.src}" poster="${c.poster}" muted loop playsinline preload="none"></video>` +
        `<figcaption><b>${c.verb}</b>${c.what}</figcaption>`;
      card.addEventListener('click', () => { if (!dragged) open(c); });
      ring.append(card);
      return { card, video: card.querySelector('video'), at: i * 360 / n };
    });
    root.append(lane);
    const state = { lane, ring, cards, R, angle: -90 * r, spin: r % 2 ? 5 : -5, vel: 0 };
    let last = null, start = 0;
    lane.addEventListener('pointerdown', e => { last = start = e.clientX; dragged = false; state.vel = 0; });
    lane.addEventListener('pointermove', e => {
      if (last === null) return;
      if (!dragged && Math.abs(e.clientX - start) > 4) { dragged = true; lane.setPointerCapture(e.pointerId); }
      if (!dragged) return;
      const d = (e.clientX - last) * 0.12; last = e.clientX;
      state.angle += d; state.vel = d * 60;
    });
    lane.addEventListener('pointerup', () => { last = null; });
    return state;
  });

  function open(c) {
    const v = lightbox.querySelector('video');
    v.src = c.src; v.poster = c.poster;
    lightbox.querySelector('p').innerHTML = `<b>${c.verb}</b> ${c.what}<span>${c.note}</span>`;
    lightbox.hidden = false; v.play();
  }
  const close = () => { lightbox.hidden = true; lightbox.querySelector('video').pause(); };
  lightbox.addEventListener('click', e => { if (e.target === lightbox) close(); });
  addEventListener('keydown', e => { if (e.key === 'Escape') close(); });

  let visible = false, rafId = 0, t0 = performance.now();
  function frame(t) {
    rafId = 0;
    if (!visible || document.hidden) return;
    const dt = Math.min((t - t0) / 1000, 0.05); t0 = t;
    for (const s of rings) {
      s.vel *= Math.exp(-2.5 * dt);
      s.angle += (s.spin + s.vel) * dt;
      s.ring.style.transform = `translateZ(${-s.R}px) rotateY(${s.angle}deg)`;
      for (const c of s.cards) {
        const rel = Math.abs(((c.at + s.angle) % 360 + 540) % 360 - 180);
        c.card.style.opacity = String(Math.max(0, Math.cos(rel * Math.PI / 180)) ** 0.6);
        const front = rel < FRONT;
        c.card.classList.toggle('front', front);
        if (front && c.video.paused) c.video.play().catch(() => {});
        else if (!front && !c.video.paused) c.video.pause();
      }
    }
    rafId = requestAnimationFrame(frame);
  }
  const syncVisibility = () => {
    if (visible && !document.hidden) {
      if (!rafId) { t0 = performance.now(); rafId = requestAnimationFrame(frame); }
    } else {
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
      for (const s of rings) for (const c of s.cards) if (!c.video.paused) c.video.pause();
    }
  };
  new IntersectionObserver(seen => { visible = seen[0].isIntersecting; syncVisibility(); }).observe(root);
  document.addEventListener('visibilitychange', syncVisibility);
}
