/* Visual effects: confetti, card tilt + spotlight, ripples, count-ups, falling-notes rain. */
window.FX = (function () {
  const reduced = () => document.body.classList.contains('reduced') || document.body.classList.contains('shot') ||
    window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------------------------------------------------------- confetti */
  const COLORS = ['#7c5cff', '#22d3ee', '#e879f9', '#f5a524', '#34d399', '#ffffff', '#a78bfa'];
  const GLYPHS = ['♪', '♫', '♩', '♬'];
  let parts = [], raf = 0;
  function confetti(opts) {
    if (reduced() && !document.body.classList.contains('shot')) return;
    const cv = document.getElementById('confetti');
    const ctx = cv.getContext('2d');
    const dpr = window.devicePixelRatio || 1;
    cv.width = innerWidth * dpr; cv.height = innerHeight * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const n = (opts && opts.count) || 220;
    const origins = [[0.12, 0.95, -55], [0.88, 0.95, -125], [0.5, 0.4, -90]];
    for (let i = 0; i < n; i++) {
      const o = origins[i % origins.length];
      const spread = o[2] === -90 ? 360 : 50;
      const ang = (o[2] + (Math.random() - 0.5) * spread) * Math.PI / 180;
      const sp = (o[2] === -90 ? 4 + Math.random() * 9 : 14 + Math.random() * 13);
      parts.push({
        x: o[0] * innerWidth, y: o[1] * innerHeight,
        vx: Math.cos(ang) * sp, vy: Math.sin(ang) * sp,
        w: 6 + Math.random() * 8, h: 4 + Math.random() * 6,
        rot: Math.random() * 6, vr: (Math.random() - 0.5) * 0.4,
        c: COLORS[(Math.random() * COLORS.length) | 0],
        g: Math.random() < 0.12 ? GLYPHS[(Math.random() * GLYPHS.length) | 0] : null,
        life: 0, max: 140 + Math.random() * 80, wob: Math.random() * 10
      });
    }
    for (let k = 0; k < ((opts && opts.prewarm) || 0); k++) update();
    if (!raf) raf = requestAnimationFrame(step);
    function update() {
      parts = parts.filter(p => p.life < p.max && p.y < innerHeight + 40);
      for (const p of parts) {
        p.life++; p.vy += 0.32; p.vx *= 0.985; p.vy *= 0.985;
        p.x += p.vx + Math.sin((p.life + p.wob) / 8) * 0.8; p.y += p.vy; p.rot += p.vr;
      }
    }
    function step() {
      ctx.clearRect(0, 0, innerWidth, innerHeight);
      update();
      for (const p of parts) {
        const a = Math.min(1, (p.max - p.life) / 40);
        ctx.save(); ctx.globalAlpha = a; ctx.translate(p.x, p.y); ctx.rotate(p.rot);
        if (p.g) {
          ctx.fillStyle = p.c; ctx.font = '600 22px "Segoe UI Symbol", "Segoe UI", sans-serif';
          ctx.fillText(p.g, -6, 6);
        } else {
          ctx.fillStyle = p.c;
          ctx.scale(1, Math.cos(p.life / 6 + p.wob));
          ctx.fillRect(-p.w / 2, -p.h / 2, p.w, p.h);
        }
        ctx.restore();
      }
      raf = parts.length ? requestAnimationFrame(step) : 0;
      if (!raf) ctx.clearRect(0, 0, innerWidth, innerHeight);
    }
  }

  /* -------------------------------------------- tilt + spotlight cards */
  function tilt(el, max) {
    max = max || 7;
    el.addEventListener('pointermove', e => {
      const r = el.getBoundingClientRect();
      const x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
      el.style.setProperty('--mx', (x * 100) + '%');
      el.style.setProperty('--my', (y * 100) + '%');
      if (reduced()) return;
      el.style.setProperty('--ry', ((x - 0.5) * max) + 'deg');
      el.style.setProperty('--rx', ((0.5 - y) * max) + 'deg');
    });
    el.addEventListener('pointerleave', () => {
      el.style.setProperty('--rx', '0deg'); el.style.setProperty('--ry', '0deg');
    });
  }

  /* ------------------------------------------------------------ ripple */
  function ripples(root) {
    root.addEventListener('pointerdown', e => {
      const b = e.target.closest('.btn, .act, .play-fab');
      if (!b || reduced()) return;
      const r = b.getBoundingClientRect(), s = Math.max(r.width, r.height);
      const d = document.createElement('span');
      d.className = 'ripple';
      d.style.cssText = `width:${s}px;height:${s}px;left:${e.clientX - r.left - s / 2}px;top:${e.clientY - r.top - s / 2}px`;
      b.appendChild(d);
      setTimeout(() => d.remove(), 700);
    });
  }

  /* ----------------------------------------------------------- count up */
  const counters = new WeakMap();
  function countTo(el, to, fmt) {
    fmt = fmt || (v => String(Math.round(v)));
    const from = counters.get(el) ?? (parseFloat(el.textContent) || 0);
    counters.set(el, to);
    if (reduced() || Math.abs(to - from) < 0.5) { el.textContent = fmt(to); return; }
    const t0 = performance.now(), dur = 600;
    const tick = t => {
      const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = fmt(from + (to - from) * e);
      if (k < 1 && counters.get(el) === to) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  /* ------------------------------------------- falling-notes rain canvas */
  function rain(cv) {
    let on = true, notes = [], last = performance.now();
    const ctx = cv.getContext('2d');
    const cols = ['#f5a524', '#22d3ee', '#e879f9'];
    function resize() {
      const dpr = window.devicePixelRatio || 1;
      cv.width = cv.clientWidth * dpr; cv.height = cv.clientHeight * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }
    resize();
    const ro = new ResizeObserver(resize); ro.observe(cv);
    // seed so the first frame (and screenshots) already show notes
    const W = () => cv.clientWidth, H = () => cv.clientHeight;
    function spawn(y) {
      const keys = 52, k = (Math.random() * keys) | 0;
      const left = k < keys / 2 + (Math.random() - 0.5) * 8;
      notes.push({ x: (k / keys) * W(), w: W() / keys - 3, y: y, h: 30 + Math.random() * 120,
        c: left ? cols[1] : cols[0], v: 60 + Math.random() * 30 });
    }
    for (let i = 0; i < 70; i++) spawn(Math.random() * H() - 100);
    function frame(t) {
      if (!on) return;
      const dt = Math.min(0.05, (t - last) / 1000); last = t;
      ctx.clearRect(0, 0, W(), H());
      if (!reduced() && Math.random() < 0.35) spawn(-150);
      for (const n of notes) {
        if (!reduced()) n.y += n.v * dt;
        const g = ctx.createLinearGradient(0, n.y, 0, n.y + n.h);
        g.addColorStop(0, n.c + '10'); g.addColorStop(1, n.c + 'aa');
        ctx.fillStyle = g;
        const r = Math.min(6, n.w / 2);
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(n.x, n.y, n.w, n.h, r) : ctx.rect(n.x, n.y, n.w, n.h);
        ctx.fill();
      }
      notes = notes.filter(n => n.y < H());
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);
    return { stop() { on = false; ro.disconnect(); } };
  }

  /* --------------------------------------------- background spotlight */
  function spotlight() {
    let pending = false, x = 0, y = 0;
    addEventListener('pointermove', e => {
      x = e.clientX; y = e.clientY;
      if (pending) return; pending = true;
      requestAnimationFrame(() => {
        document.documentElement.style.setProperty('--mx', x + 'px');
        document.documentElement.style.setProperty('--my', y + 'px');
        pending = false;
      });
    });
  }

  return { confetti, tilt, ripples, countTo, rain, spotlight, reduced };
})();
