import { loadModel } from './robot.js';
import { story } from './story.js';
import { bloom } from './bloom.js';
import { pointAnywhere } from './point.js';
import { reel } from './reel.js';

const $ = id => document.getElementById(id);

// OOD bars grow when the chart scrolls into view
document.querySelectorAll('.ood-chart').forEach(el => new IntersectionObserver((seen, obs) => {
  if (seen[0].isIntersecting) { el.classList.add('shown'); obs.disconnect(); }
}, { threshold: 0.3 }).observe(el));

// --- Featured Real-Robot Video Tabs (One-Take vs Marker-Specified Goal Pose) ---
function setupRealShowcase() {
  const tabs = document.querySelectorAll('.real-tab');
  const panels = document.querySelectorAll('.real-panel');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const target = tab.dataset.panel;
      tabs.forEach(t => {
        const active = t === tab;
        t.classList.toggle('active', active);
        t.setAttribute('aria-selected', String(active));
      });
      panels.forEach(p => {
        const active = p.id === target;
        p.hidden = !active;
        const vid = p.querySelector('video');
        if (vid) {
          if (active) vid.play().catch(() => {});
          else vid.pause();
        }
        const yt = p.querySelector('iframe[data-yt]');
        if (yt && !active && yt.contentWindow) {
          yt.contentWindow.postMessage('{"event":"command","func":"pauseVideo","args":""}', '*');
        }
      });
    });
  });

  // Check whether optional marker video exists; if not, display helpful fallback notice cleanly
  const markerVid = $('marker-video');
  const markerFallback = $('marker-fallback');
  if (markerVid && markerFallback) {
    const showFallback = () => { markerVid.hidden = true; markerFallback.hidden = false; };
    markerVid.addEventListener('error', showFallback);
    fetch(markerVid.getAttribute('src'), { method: 'HEAD' }).then(r => { if (!r.ok) showFallback(); }).catch(showFallback);
  }

  // Single-task real gallery cards -> open in shared video lightbox
  const box = $('lightbox');
  const boxVid = box.querySelector('video');
  const boxText = box.querySelector('p');
  document.querySelectorAll('.trial-card').forEach(card => {
    const preview = card.querySelector('video');
    card.addEventListener('mouseenter', () => preview?.play().catch(() => {}));
    card.addEventListener('mouseleave', () => preview?.pause());
    card.addEventListener('click', () => {
      boxVid.src = card.dataset.src;
      boxVid.poster = '';
      boxText.innerHTML = `<b>${card.dataset.tag}</b> ${card.dataset.title}<span>${card.dataset.note}</span>`;
      box.hidden = false;
      boxVid.play().catch(() => {});
    });
  });
}

// --- Image Lightbox for Paper Figures (Method Loop, WAM, Coverage, etc.) ---
function setupFigureLightbox() {
  const figBox = $('fig-lightbox');
  if (!figBox) return;
  const img = figBox.querySelector('img');
  const cap = figBox.querySelector('p');
  document.querySelectorAll('.zoomable').forEach(el => {
    el.addEventListener('click', () => {
      img.src = el.src;
      img.alt = el.alt;
      cap.textContent = el.dataset.caption || el.alt || '';
      figBox.hidden = false;
    });
  });
  figBox.addEventListener('click', e => {
    if (e.target === figBox || e.target.classList.contains('close-btn')) figBox.hidden = true;
  });
  window.addEventListener('keydown', e => {
    if (e.key === 'Escape' && !figBox.hidden) figBox.hidden = true;
  });
}

// --- Copy BibTeX ---
function setupBibtex() {
  const btn = $('copy-bib');
  const code = $('bib-code');
  if (!btn || !code) return;
  btn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(code.textContent.trim());
      const orig = btn.textContent;
      btn.textContent = 'Copied!';
      btn.classList.add('copied');
      setTimeout(() => { btn.textContent = orig; btn.classList.remove('copied'); }, 1800);
    } catch {
      btn.textContent = 'Select & copy';
    }
  });
}

// --- Sticky Nav Scroll Spy ---
function setupNav() {
  const nav = $('topnav');
  const links = [...document.querySelectorAll('.nav-links a[href^="#"]')];
  const sections = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const onScroll = () => {
    nav?.classList.toggle('scrolled', window.scrollY > 40);
    const y = window.scrollY + window.innerHeight * 0.35;
    let activeId = '';
    for (const s of sections) if (s.offsetTop <= y) activeId = s.id;
    links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === `#${activeId}`));
  };
  window.addEventListener('scroll', onScroll, { passive: true });
  onScroll();
}

setupRealShowcase();
setupFigureLightbox();
setupBibtex();
setupNav();

// Pause off-screen autoplay simulation videos so they don't burn GPU/decoder while scrolled away
const simVidObs = new IntersectionObserver(entries => {
  for (const e of entries) {
    if (e.isIntersecting) e.target.play().catch(() => {});
    else e.target.pause();
  }
}, { rootMargin: '100px' });
document.querySelectorAll('.sim-card video').forEach(v => simVidObs.observe(v));

// --- Three.js Interactive Demos & 3D Video Rings ---
const [model, index] = await Promise.all([
  loadModel('assets/'),
  fetch('bank/index.json').then(r => r.json())
]);
const total = Object.values(index).reduce((n, t) => n + t.episodes.length, 0);
const bankSizeEl = $('bank-size');
if (bankSizeEl) bankSizeEl.textContent = total.toLocaleString();

story($('story'), model, index, {
  loop: $('loop'),
  caption: $('story-caption'),
  tally: $('story-tally')
});

const later = (el, start) => {
  if (!el) return;
  new IntersectionObserver((seen, obs) => {
    if (!seen[0].isIntersecting) return;
    obs.disconnect();
    start();
  }, { rootMargin: '220px' }).observe(el);
};

later($('bloom'), () => bloom($('bloom'), model, index, {
  count: $('hud-count'),
  placed: $('hud-placed'),
  solo: $('hud-solo')
}));

later($('point'), () => pointAnywhere($('point'), model, index, {
  chips: $('chips'),
  info: $('point-info'),
  random: $('random'),
  count: $('point-count')
}));

const VERB = { carry: 'Carry', push: 'Push', pull: 'Pull', kick: 'Kick' };
const OBJECT = { largebox: 'large box', smallbox: 'small box', plasticbox: 'crate', suitcase: 'suitcase' };
const [ten, grail] = await Promise.all(['demo10/clips.json', 'grail/clips.json'].map(u => fetch(u).then(r => r.json())));
reel($('reel'), $('lightbox'), [
  {
    title: '10-Task Multi-Skill Physics Simulation (Carry · Push · Pull · Kick)',
    clips: ten.map(c => {
      const [obj, verb] = c.task.split('_');
      return {
        src: `demo10/${c.name}.mp4`,
        poster: `demo10/${c.name}.jpg`,
        verb: VERB[verb],
        what: OBJECT[obj],
        note: 'Closed-loop Isaac Gym physics-simulation rollout (not kinematic-only) · Emelia 10-task destination-only policy'
      };
    })
  },
  {
    title: 'Pick-up & Sitting Physics Simulation (Seeded from GRAIL Trajectories)',
    clips: grail.map(c => ({
      src: `grail/${c.name}.mp4`,
      poster: `grail/${c.name}.jpg`,
      verb: c.task === 'grasp' ? 'Pick up' : 'Sit',
      what: c.object,
      note: `Closed-loop Isaac Gym physics-simulation rollout (not kinematic-only) · Round ${c.generation}, OOD start where seed policy failed` +
        (c.task === 'grasp' ? '' : `; chair rotated ${c.heading_error_deg}° from robot heading`)
    }))
  }
]);

document.body.classList.add('ready');

// --- Hidden Emilia Easter Egg ---
(function setupEmiliaEgg() {
  const spots = [
    { sel: '.real-showcase', left: false },
    { sel: '.score-grid', left: false },
    { sel: '#point-section .sec-head', left: false },
    { sel: '#results-section .sec-head', left: true },
    { sel: '.bib-wrap', left: false },
  ].filter(s => document.querySelector(s.sel));
  if (!spots.length) return;

  const prev = Number(sessionStorage.getItem('emilia_spot') ?? -1);
  let idx = Math.floor(Math.random() * spots.length);
  if (spots.length > 1 && idx === prev) idx = (idx + 1) % spots.length;
  sessionStorage.setItem('emilia_spot', String(idx));

  const spot = spots[idx];
  const host = document.querySelector(spot.sel);
  host.classList.add('emilia-host');

  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'emilia-egg' + (spot.left ? ' left-side' : '');
  btn.setAttribute('aria-label', 'Emilia easter egg');
  btn.title = 'Click me!';

  const img = document.createElement('img');
  img.src = 'assets/emilia_peek.png';
  img.alt = 'Emilia peeking';
  btn.appendChild(img);
  host.appendChild(btn);

  let playing = false;
  btn.addEventListener('click', () => {
    playing = !playing;
    btn.classList.toggle('playing', playing);
    img.src = playing ? `assets/emilia.gif?t=${Date.now()}` : 'assets/emilia_peek.png';
  });
})();
