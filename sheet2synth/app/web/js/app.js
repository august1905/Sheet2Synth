/* Sheet2Synth desktop front end. Talks to Python through pywebview's js_api
   (sheet2synth/app/api.py) or, with ?mock=1 / file://, to js/mock.js.

   Speed rules this file follows: the UI answers a click in the same frame (tabs, menus and
   modals switch instantly, actions show their effect before the backend answers when that is
   safe); nothing animates unless it is changing; the library is a keyed list that only
   touches rows whose data changed; one bridge call to poll_job at a time. */
(function () {
  'use strict';
  const $ = (s, r) => (r || document).querySelector(s);
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const params = new URLSearchParams(location.search);
  const MOCK = params.has('mock') || location.protocol === 'file:';
  const esc = s => String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const icon = (n, cls) => `<svg${cls ? ` class="${cls}"` : ''}><use href="#i-${n}"/></svg>`;
  const store = {
    get(k, d) { try { const v = localStorage.getItem('s2s.' + k); return v == null ? d : JSON.parse(v); } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem('s2s.' + k, JSON.stringify(v)); } catch (e) { /* private mode */ } }
  };
  const setText = (el, v) => { v = String(v); if (el && el.textContent !== v) el.textContent = v; };
  const idle = f => (window.requestIdleCallback ? requestIdleCallback(f, { timeout: 2500 }) : setTimeout(f, 300));

  /* ================================================================ API */
  let backend = null, backendReady = null;
  const backendP = new Promise(r => { backendReady = r; });
  function whenPywebview() {
    return new Promise(res => {
      if (window.pywebview && window.pywebview.api) return res(window.pywebview.api);
      window.addEventListener('pywebviewready', () => res(window.pywebview.api), { once: true });
      setTimeout(() => res(null), 6000);
    });
  }
  async function api(name, ...args) {
    try {
      if (!backend) await backendP;
      const fn = backend && backend[name];
      if (!fn) throw new Error('API not available: ' + name);
      return await fn.apply(backend, args);
    } catch (e) {
      console.error(name, e);
      toast(String(e && e.message || e), 'bad');
      return null;
    }
  }
  // a pressed button stays visibly busy until its backend call answers
  async function busy(btn, p) {
    if (btn) btn.classList.add('is-busy');
    try { return await p; } finally { if (btn) btn.classList.remove('is-busy'); }
  }

  /* ============================================================ helpers */
  const MAJ = { '-7': 'C\u266D', '-6': 'G\u266D', '-5': 'D\u266D', '-4': 'A\u266D', '-3': 'E\u266D', '-2': 'B\u266D', '-1': 'F', 0: 'C', 1: 'G', 2: 'D', 3: 'A', 4: 'E', 5: 'B', 6: 'F\u266F', 7: 'C\u266F' };
  const keyName = f => (f === null || f === undefined || MAJ[f] === undefined) ? null : MAJ[f] + ' major';
  const fmtDur = s => { if (s == null || isNaN(s)) return null; s = Math.round(s); const h = (s / 3600) | 0, m = ((s % 3600) / 60) | 0, x = s % 60; return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(x).padStart(2, '0'); };
  const fmtLong = s => { s = Math.round(s || 0); const h = (s / 3600) | 0, m = Math.round((s % 3600) / 60); return h ? `${h} h ${m} min` : `${m} min`; };
  const rtf = new Intl.RelativeTimeFormat('en', { numeric: 'auto' });
  const dfThisYear = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short' });
  const dfOlder = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
  function relDate(iso) {
    if (!iso) return '';
    const d = new Date(iso), diff = (d - Date.now()) / 1000, a = Math.abs(diff);
    if (a < 60) return 'just now';
    if (a < 3600) return rtf.format(Math.round(diff / 60), 'minute');
    if (a < 86400) return rtf.format(Math.round(diff / 3600), 'hour');
    if (a < 86400 * 7) return rtf.format(Math.round(diff / 86400), 'day');
    return (d.getFullYear() === new Date().getFullYear() ? dfThisYear : dfOlder).format(d);
  }
  const ytId = u => { const m = /(?:youtube\.com\/(?:watch\?(?:.*&)?v=|shorts\/|embed\/|live\/)|youtu\.be\/)([A-Za-z0-9_-]{11})/.exec(u || ''); return m ? m[1] : null; };
  const KIND_RX = { video: /\.(mp4|mkv|webm|mov|avi|m4v|wmv|flv|mpg|mpeg)$/i, pdf: /\.pdf$/i, image: /\.(png|jpe?g|tiff?|bmp|webp)$/i,
    musicxml: /\.(musicxml|xml|mxl)$/i, midi: /\.midi?$/i, audio: /\.(mp3|wav|m4a|flac|ogg|opus|aac)$/i };
  const fileKind = p => Object.keys(KIND_RX).find(k => KIND_RX[k].test(String(p || '').trim())) || null;
  const SHEET_KINDS = ['pdf', 'image', 'musicxml', 'midi'];
  const KIND_LABEL = { video: 'Video file', pdf: 'PDF sheet music', image: 'Sheet music image', musicxml: 'MusicXML score', midi: 'MIDI file', audio: 'Audio file' };
  const KIND_ICON = { video: 'film', pdf: 'score', image: 'score', musicxml: 'score', midi: 'keys', audio: 'wave' };
  const isVideoPath = s => /^([a-zA-Z]:[\\/]|\\\\|\/)/.test(s) || !!fileKind(s);
  function parseTime(s) {
    s = String(s || '').trim(); if (!s) return '';
    if (/^\d+(\.\d+)?$/.test(s)) return s;
    const p = s.split(':').map(Number); if (p.some(isNaN)) return null;
    return String(p.reduce((a, b) => a * 60 + b, 0));
  }

  // after the next paint; a hidden or minimised window doesn't paint, so never wait long
  const afterPaint = () => new Promise(r => {
    let done = false;
    const go = () => { if (!done) { done = true; setTimeout(r, 0); } };
    requestAnimationFrame(go);
    setTimeout(go, 80);
  });

  /* ============================================================== state */
  const S = { tab: null, songs: [], fullscreen: false, defaultOut: '', job: null, jobCursor: 0,
    filter: 'all', sort: store.get('sort', 'new'), q: '', source: { kind: null }, current: null, player: null, prevJobState: null,
    skip: {}, alignOff: {} };

  /* ======================================================= colour scheme */
  const schemeMQ = window.matchMedia ? matchMedia('(prefers-color-scheme: light)') : null;
  function applyScheme(v) {
    document.documentElement.setAttribute('data-scheme', v);
    const b = $('#scheme-btn');
    $('use', b).setAttribute('href', v === 'light' ? '#i-moon' : '#i-sun');
    b.title = v === 'light' ? 'Evening colours (ebony)' : 'Daylight colours (paper)';
  }
  applyScheme(document.documentElement.getAttribute('data-scheme') === 'light' ? 'light' : 'dark');
  $('#scheme-btn').onclick = () => {
    const next = document.documentElement.getAttribute('data-scheme') === 'light' ? 'dark' : 'light';
    store.set('scheme', next); applyScheme(next);
  };
  if (schemeMQ && schemeMQ.addEventListener) schemeMQ.addEventListener('change', e => { if (!store.get('scheme', null)) applyScheme(e.matches ? 'light' : 'dark'); });

  /* ============================================================== toasts */
  function toast(msg, kind, action) {
    const box = $('#toasts');
    while (box.childElementCount >= 4) box.firstElementChild.remove();
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || '');
    t.innerHTML = `<span class="t-ico">${icon(kind === 'bad' ? 'alert' : kind === 'good' ? 'check' : 'music')}</span><span class="t-msg">${esc(msg)}</span>`;
    const close = () => { t.classList.add('out'); setTimeout(() => t.remove(), 130); };
    if (action) {
      const b = document.createElement('button'); b.textContent = action.label;
      b.onclick = () => { action.run(); close(); }; t.appendChild(b);
    }
    box.appendChild(t);
    setTimeout(close, action ? 6500 : 3800);
  }

  /* =============================================================== modal */
  function confirmModal({ title, body, path, ok, danger, iconName }) {
    return new Promise(res => {
      const root = $('#modal-root');
      root.innerHTML = `<div class="modal" role="dialog" aria-modal="true">
        <div class="m-ico">${icon(iconName || 'trash')}</div><h3>${esc(title)}</h3><p>${esc(body)}</p>
        ${path ? `<code>${esc(path)}</code>` : ''}
        <div class="m-actions"><button class="btn" data-r="0">Cancel</button>
        <button class="btn ${danger ? 'danger' : 'primary'}" data-r="1">${esc(ok || 'OK')}</button></div></div>`;
      root.hidden = false;
      const done = v => { root.hidden = true; root.innerHTML = ''; S.modal = null; res(v); };
      S.modal = () => done(false);
      root.onclick = e => { if (e.target === root) done(false); const b = e.target.closest('[data-r]'); if (b) done(b.dataset.r === '1'); };
      $('[data-r="1"]', root).focus({ preventScroll: true });
    });
  }

  /* ================================================================ menu */
  function openMenu(anchor, items) {
    const m = $('#menu');
    if (S.menu) { const same = S.menuAnchor === anchor; S.menu(); if (same) return; }
    S.menuAnchor = anchor;
    m.innerHTML = items.map((it, i) => it === '-' ? '<hr>' :
      `<button data-i="${i}" class="${it.danger ? 'danger' : ''}" ${it.disabled ? 'disabled' : ''}>${icon(it.icon)}${esc(it.label)}${it.hint ? `<small>${esc(it.hint)}</small>` : ''}</button>`).join('');
    m.hidden = false;
    const r = anchor.getBoundingClientRect(), mw = m.offsetWidth, mh = m.offsetHeight;
    let x = r.right - mw, y = r.bottom + 6;
    if (x < 12) x = 12;
    if (y + mh > innerHeight - 12) y = Math.max(12, r.top - mh - 6);
    m.style.left = x + 'px'; m.style.top = y + 'px';
    anchor.classList.add('open');
    S.menu = () => { m.hidden = true; anchor.classList.remove('open'); S.menu = null; S.menuAnchor = null; };
    m.onclick = e => { const b = e.target.closest('[data-i]'); if (!b) return; const it = items[+b.dataset.i]; S.menu && S.menu(); it.run(); };
  }
  document.addEventListener('pointerdown', e => { if (S.menu && !e.target.closest('#menu') && !e.target.closest('.more-btn')) S.menu(); }, true);

  /* ================================================================ tabs */
  const TABS = ['convert', 'library', 'player'];
  function setTab(tab) {
    if (!TABS.includes(tab)) tab = 'convert';
    const prev = S.tab;
    S.tab = tab;
    $$('.tab').forEach(b => { const on = b.dataset.tab === tab; b.classList.toggle('on', on); b.setAttribute('aria-selected', on); });
    $$('.view').forEach(v => v.classList.toggle('active', v.dataset.view === tab));
    if (prev === 'player' && tab !== 'player' && S.player && S.player.pause) { try { S.player.pause(); } catch (e) { /* ignore */ } }
    if (tab === 'library') renderLibrary();
    if (tab === 'player' && !S.current) renderPlayerEmpty();
    if (tab === 'player' && S.player && S.player.focus) requestAnimationFrame(() => S.player && S.tab === 'player' && S.player.focus());
    updateJobPill();
    kickProgress();
  }
  $('#tabs').addEventListener('click', e => { const b = e.target.closest('.tab'); if (b) setTab(b.dataset.tab); });

  /* ====================================================== window chrome */
  $('.win-ctrls').addEventListener('click', async e => {
    const b = e.target.closest('[data-win]'); if (!b) return;
    if (b.dataset.win === 'min') api('win_minimize');
    if (b.dataset.win === 'full') setFull(await api('win_toggle_fullscreen'));
    if (b.dataset.win === 'close') {
      if (S.job && S.job.state === 'running') {
        const ok = await confirmModal({ title: 'Quit while converting?', body: 'The conversion in progress will be cancelled.', ok: 'Quit', danger: true, iconName: 'alert' });
        if (!ok) return;
      }
      api('win_close');
    }
  });

  // the custom title bar drags the window only when it is not full screen
  function setFull(on) {
    S.fullscreen = !!on;
    document.body.classList.toggle('fullscreen', S.fullscreen);
    ['#chrome', '.brand'].forEach(sel => $(sel).classList.toggle('pywebview-drag-region', !S.fullscreen));
    $('[data-win="full"]').title = S.fullscreen ? 'Exit full screen (Esc)' : 'Full screen (F11)';
  }
  $('#chrome').addEventListener('dblclick', e => { if (e.target === $('#chrome') && !S.fullscreen) api('win_maximize'); });

  /* ============================================================ CONVERT */
  const KEYS = [['', 'Auto-detect'], ['C', 'C major \u00B7 A minor'], ['G', 'G major \u00B7 E minor (1\u266F)'], ['D', 'D major \u00B7 B minor (2\u266F)'], ['A', 'A major \u00B7 F\u266F minor (3\u266F)'],
    ['E', 'E major \u00B7 C\u266F minor (4\u266F)'], ['B', 'B major \u00B7 G\u266F minor (5\u266F)'], ['F#', 'F\u266F major \u00B7 D\u266F minor (6\u266F)'], ['C#', 'C\u266F major (7\u266F)'],
    ['F', 'F major \u00B7 D minor (1\u266D)'], ['Bb', 'B\u266D major \u00B7 G minor (2\u266D)'], ['Eb', 'E\u266D major \u00B7 C minor (3\u266D)'], ['Ab', 'A\u266D major \u00B7 F minor (4\u266D)'],
    ['Db', 'D\u266D major \u00B7 B\u266D minor (5\u266D)'], ['Gb', 'G\u266D major \u00B7 E\u266D minor (6\u266D)'], ['Cb', 'C\u266D major (7\u266D)']];
  $('#opt-key').innerHTML = KEYS.map(([v, l]) => `<option value="${v}">${l}</option>`).join('');

  const src = $('#source'), cmd = $('#command');
  let srcTimer = 0, srcSeq = 0;
  src.addEventListener('input', () => {
    // the cheap visual part right away, the lookups once typing pauses
    const v = src.value.trim();
    cmd.classList.toggle('has-source', !!v);
    $('#convert-compose').classList.toggle('compact', !!v);
    clearTimeout(srcTimer); srcTimer = setTimeout(detectSource, 200);
  });
  src.addEventListener('paste', () => setTimeout(detectSource, 0));

  function thumbHTML(kind, id) {
    if (kind === 'yt') return `${icon('youtube')}<img alt="" decoding="async" src="https://i.ytimg.com/vi/${id}/maxresdefault.jpg" onerror="if(!this.dataset.f){this.dataset.f=1;this.src='https://i.ytimg.com/vi/${id}/hqdefault.jpg'}else{this.remove()}">`;
    if (kind && KIND_ICON[kind]) return icon(KIND_ICON[kind]);
    return icon(kind === 'file' ? 'film' : 'link');
  }
  async function detectSource() {
    clearTimeout(srcTimer);
    const v = src.value.trim(), seq = ++srcSeq;
    const card = $('#source-card'), id = ytId(v);
    cmd.classList.toggle('has-source', !!v);
    cmd.classList.toggle('is-yt', !!id);
    const fk = !id && v && isVideoPath(v) ? (fileKind(v) || 'video') : null;
    cmd.classList.toggle('is-file', !!fk);
    const ic = id ? 'youtube' : fk ? (KIND_ICON[fk] || 'film') : 'link';
    if (S.cmdIcon !== ic) { S.cmdIcon = ic; $('#command-icon').innerHTML = icon(ic); }
    $('#convert-compose').classList.toggle('compact', !!v);
    if (S.moreFor !== v) { S.more = []; S.moreFor = null; }
    const sheet = SHEET_KINDS.includes(fk);
    $('#rec-card').hidden = !sheet;
    $('#tune').classList.toggle('sheet-src', sheet);
    $('#opt-title').placeholder = 'From the ' + (sheet ? 'file' : 'video');
    if (!v) { card.hidden = true; S.source = { kind: null }; return; }
    if (id) {
      if (S.source.id === id && !card.hidden) return;
      S.source = { kind: 'yt', id, title: null };
      showSourceCard('yt', id, null, 'YouTube');
      const info = await api('youtube_info', v);
      if (seq !== srcSeq) return;
      S.source.title = info && info.title;
      S.source.author = info && info.author;
      $('#source-title').textContent = S.source.title || 'YouTube video';
      $('#source-sub').textContent = S.source.author ? 'by ' + S.source.author : 'Title unavailable offline \u2014 it is read when the download starts';
      $('#opt-title').placeholder = S.source.title || 'From the video';
    } else if (fk) {
      S.source = { kind: 'file', fkind: fk, path: v };
      const name = v.split(/[\\/]/).pop(), more = S.more || [];
      const label = fk === 'image' && more.length ? `Sheet music \u00B7 ${more.length + 1} images` : KIND_LABEL[fk] || 'File';
      showSourceCard(fk, null, name + (more.length ? `  +${more.length} more` : ''), label);
      $('#opt-title').placeholder = name.replace(/\.[^.]+$/, '');
      if (fk === 'audio') { $('#source-sub').textContent = 'An audio file needs sheet music: choose the sheet first, then add this as the performance to follow.'; return; }
      const fi = await api('file_info', v);
      if (seq !== srcSeq) return;
      if (!fi || !fi.exists) { $('#source-sub').textContent = 'File not found'; return; }
      const bits = [];
      if (fi.duration) bits.push(fmtDur(fi.duration));
      if (fi.pages) bits.push(`${fi.pages + more.length} page${fi.pages + more.length === 1 ? '' : 's'}`);
      if (fi.measures) bits.push(`${fi.measures} bars`);
      if (fi.notes) bits.push(`${fi.notes} notes`);
      if (fi.title) bits.push(fi.title + (fi.composer ? ' \u2013 ' + fi.composer : ''));
      bits.push(`${(fi.size / 1048576).toFixed(1)} MB`);
      $('#source-sub').textContent = bits.join(' \u00B7 ') + ' \u00B7 ' + v;
      if (fi.title) $('#opt-title').placeholder = fi.title;
      if (fi.thumb && /^data:image\/jpeg;base64,/.test(fi.thumb)) {   // the video's frame / the first page
        $('#source-thumb').innerHTML = `${icon(KIND_ICON[fk] || 'film')}<img alt="" decoding="async" class="${SHEET_KINDS.includes(fk) ? 'page' : ''}" src="${fi.thumb}">`;
      }
    } else if (/^https?:\/\//i.test(v)) {
      S.source = { kind: 'url' };
      showSourceCard('url', null, v.replace(/^https?:\/\//, '').slice(0, 80), 'Web video');
      $('#source-sub').textContent = 'Any site yt-dlp supports';
    } else {
      card.hidden = true; S.source = { kind: null };
    }
  }
  function showSourceCard(kind, id, title, label) {
    $('#source-thumb').innerHTML = thumbHTML(kind, id);
    const k = $('#source-kind');
    k.className = 'source-kind' + (kind === 'yt' ? '' : ' file') + (SHEET_KINDS.includes(kind) ? ' sheet' : '');
    k.innerHTML = icon(kind === 'yt' ? 'youtube' : KIND_ICON[kind] || (kind === 'file' ? 'film' : 'link')) + esc(label);
    $('#source-title').innerHTML = title ? esc(title) : '<span class="skeleton"></span>';
    $('#source-sub').innerHTML = title ? '' : '<span class="skeleton" style="width:30%"></span>';
    $('#source-card').hidden = false;
  }
  $('#source-clear').onclick = () => { src.value = ''; $('#opt-recording').value = ''; detectSource(); recInfo(); src.focus(); };
  function setSourceFiles(paths) {
    paths = (paths || []).filter(Boolean);
    if (!paths.length) return;
    const sheetFirst = paths.find(p => SHEET_KINDS.includes(fileKind(p)));
    const main = sheetFirst || paths.find(p => fileKind(p) !== 'audio') || paths[0];
    const extraPages = fileKind(main) === 'image' ? paths.filter(p => p !== main && fileKind(p) === 'image') : [];
    const rec = sheetFirst && paths.find(p => p !== main && (fileKind(p) === 'audio' || fileKind(p) === 'video'));
    src.value = main; S.more = extraPages; S.moreFor = main;
    if (rec) { $('#opt-recording').value = rec; recInfo(); }
    detectSource();
  }
  $('#browse-video').onclick = async e => {
    const r = await busy(e.currentTarget, backend && backend.pick_source ? api('pick_source') : api('pick_video'));
    if (r) setSourceFiles(Array.isArray(r) ? r : [r]);
  };
  // the performance to follow (sheet-music sources): its tempo, dynamics and pedal
  const recIn = $('#opt-recording');
  const REC_NOTE = 'Optional. With one, the MIDI takes its tempo, dynamics and pedal from it; without one, it plays at the score\u2019s tempo.';
  let recTimer = 0, recSeq = 0;
  async function recInfo() {
    const v = recIn.value.trim(), seq = ++recSeq, note = $('#rec-note'), yid = ytId(v);
    $('#rec-card').classList.toggle('has-rec', !!v);
    if (!v) { note.textContent = REC_NOTE; return; }
    if (yid) {
      note.textContent = 'YouTube recording';
      const info = await api('youtube_info', v);
      if (seq === recSeq && info) note.textContent = 'YouTube: ' + (info.title || 'recording') + (info.author ? ' \u00B7 ' + info.author : '');
    } else if (/^https?:\/\//i.test(v)) note.textContent = 'Recording from the web';
    else {
      const fk = fileKind(v);
      if (fk !== 'audio' && fk !== 'video') { note.textContent = 'Choose an audio or video file, or paste a YouTube link.'; return; }
      const fi = await api('file_info', v);
      if (seq !== recSeq) return;
      note.textContent = fi && fi.exists ? `${fk === 'video' ? 'Video' : 'Audio'} file \u00B7 ${(fi.size / 1048576).toFixed(1)} MB` + (fi.duration ? ' \u00B7 ' + fmtDur(fi.duration) : '') : 'File not found';
    }
  }
  recIn.addEventListener('input', () => { $('#rec-card').classList.toggle('has-rec', !!recIn.value.trim()); clearTimeout(recTimer); recTimer = setTimeout(recInfo, 250); });
  recIn.addEventListener('paste', () => setTimeout(recInfo, 0));
  $('#pick-recording').onclick = async e => { const p = await busy(e.currentTarget, api('pick_recording')); if (p) { recIn.value = p; recInfo(); } };
  $('#rec-clear').onclick = () => { recIn.value = ''; recInfo(); };

  // fine-tune panel
  const tune = $('#tune');
  $('#tune-head').onclick = () => { tune.classList.toggle('open'); $('#tune-head').setAttribute('aria-expanded', tune.classList.contains('open')); };
  const swing = $('#opt-swing');
  function swingUI() {
    const v = +swing.value;
    $('#opt-swing-out').textContent = v <= 0.5 ? 'Off' : v.toFixed(2);
    swing.style.setProperty('--p', ((v - 0.5) / 0.25 * 100) + '%');
  }
  swing.addEventListener('input', () => { swingUI(); tuneSummary(); });
  ['#opt-key', '#opt-time', '#opt-bpm', '#opt-start', '#opt-end', '#opt-align', '#opt-guitar', '#opt-title'].forEach(s => $(s).addEventListener('input', tuneSummary));
  $('#opt-align').addEventListener('change', () => store.set('align', $('#opt-align').checked));
  // guitar tab is off unless chosen: a new key, so the old default stored under 'guitar' is ignored
  $('#opt-guitar').addEventListener('change', () => store.set('guitarTab', $('#opt-guitar').checked));
  $('#opt-out').addEventListener('change', () => store.set('out', $('#opt-out').value.trim()));
  $('#pick-out').onclick = async e => { const p = await busy(e.currentTarget, api('pick_folder', $('#opt-out').value)); if (p) { $('#opt-out').value = p; store.set('out', p); } };
  function tuneSummary() {
    const c = [];
    const k = $('#opt-key').value; if (k) c.push('Key ' + k.replace('b', '\u266D').replace('#', '\u266F'));
    if ($('#opt-time').value) c.push($('#opt-time').value);
    if ($('#opt-bpm').value) c.push($('#opt-bpm').value + ' BPM');
    if (+swing.value > 0.5) c.push('Swing ' + (+swing.value).toFixed(2));
    const st = $('#opt-start').value.trim(), en = $('#opt-end').value.trim();
    if (st || en) c.push((st || '0:00') + ' \u2192 ' + (en || 'end'));
    if (!$('#opt-align').checked) c.push('Score tempo, no recording');
    if ($('#opt-guitar').checked) c.push('Guitar tab');
    $('#tune-summary').innerHTML = (c.length ? c : ['Everything automatic']).map(x => `<span class="chip ${c.length ? 'accent' : ''}">${esc(x)}</span>`).join('');
  }

  cmd.addEventListener('submit', async e => {
    e.preventDefault();
    const v = src.value.trim();
    if (!v) { shake(); src.focus(); toast('Paste a YouTube link, or choose sheet music or a video first.'); return; }
    if (fileKind(v) === 'audio') { shake(); toast('An audio file needs sheet music: choose the sheet, then add the recording below it.', 'bad'); return; }
    const sheet = SHEET_KINDS.includes(fileKind(v));
    const start = parseTime($('#opt-start').value), end = parseTime($('#opt-end').value);
    if (start === null || end === null) { tune.classList.add('open'); toast('Start / end must look like 1:23 or 83.', 'bad'); return; }
    const opts = {
      source: v, title: $('#opt-title').value.trim() || (S.source.kind === 'yt' && S.source.title) || '',
      key: $('#opt-key').value, time: $('#opt-time').value, bpm: $('#opt-bpm').value.trim(),
      swing: +swing.value > 0.5 ? (+swing.value).toFixed(2) : '', start, end,
      guitar: $('#opt-guitar').checked, align: $('#opt-align').checked, out: $('#opt-out').value.trim(),
      more: sheet && S.moreFor === v ? (S.more || []) : [], recording: sheet ? recIn.value.trim() : ''
    };
    if (sheet) { opts.start = ''; opts.end = ''; }
    if (MOCK) opts._yt = S.source.kind === 'yt' ? { id: S.source.id, title: S.source.title } : null;
    // stages that cannot run: no recording to follow -> nothing to listen to or align
    const skip = [];
    if (!opts.align || (sheet && !opts.recording)) skip.push('transcribe', 'align');
    const btn = $('#convert-btn'); btn.disabled = true;
    // optimistic: the run screen appears at once; the backend fills it in when it answers
    const optimistic = !(S.job && S.job.state === 'running');
    const prevJob = S.job;
    S.runThumb = S.source.kind === 'yt' ? S.source.id : null;
    S.runSheet = sheet;
    if (optimistic) {
      S.skip.pending = skip;
      const name = opts.title || (sheet || S.source.kind === 'file' ? v.split(/[\\/]/).pop().replace(/\.[^.]+$/, '') : 'New song');
      beginJob({ id: 'pending', kind: 'convert', title: name, state: 'running', stage: 'download', frac: 0, detail: 'Starting\u2026',
        stages: {}, elapsed: 0, logs: [], cursor: 0 }, { pending: true });
    }
    const r = await api('start_convert', opts);
    btn.disabled = false;
    if (!r || !r.ok) {
      if (optimistic) { dropPending(prevJob); backToCompose(); }
      shake(); toast((r && r.error) || 'Could not start.', 'bad'); return;
    }
    if (r.queued) {   // a song is converting: this one waits in line
      if (optimistic) { dropPending(null); startPolling(); }   // follow the job the backend is running
      const q = r.queue[r.queue.length - 1];
      toast(`Queued: ${q.title}` + (r.queued > 1 ? ` (${r.queued} waiting)` : ' \u2014 starts after this one'), 'good');
      src.value = ''; recIn.value = ''; detectSource(); recInfo(); renderQueue(r.queue); showRun();
      return;
    }
    S.skip[r.job.id] = skip;
    if (opts.align === false) S.alignOff[r.job.id] = true;   // unaligned on purpose: no warning
    beginJob(r.job);
  });
  function dropPending(prevJob) {
    stopPolling(); clearInterval(clockTimer); clearTimeout(P.timer);
    S.job = prevJob; S.jobCursor = 0;
    if (!prevJob) { P.job = null; P.id = null; }
    updateJobPill();
  }
  function shake() { cmd.classList.add('shake'); setTimeout(() => cmd.classList.remove('shake'), 900); }

  /* ---------------------------------------------------------- job / run */
  // A programme of movements. w: share of the overall bar; secs: a first guess of how long
  // the stage takes (refined from the job's own pace once it has made some progress).
  const STAGES = [
    { k: 'download', n: 'I', label: 'Download', sub: 'the video and its recording', w: 8, secs: 25 },
    { k: 'frames', n: 'II', label: 'Frames', sub: 'find every system of the score', w: 14, secs: 40 },
    { k: 'omr', n: 'III', label: 'Read the score', sub: 'Audiveris reads it bar by bar', w: 30, secs: 150 },
    { k: 'transcribe', n: 'IV', label: 'Listen', sub: 'hear every note of the performance', w: 20, secs: 80 },
    { k: 'align', n: 'V', label: 'Align', sub: 'take the tempo from the recording', w: 18, secs: 50 },
    { k: 'write', n: 'VI', label: 'Write', sub: 'MIDI, score, tab and player', w: 10, secs: 15 },
    { k: 'done', n: '', label: 'Fine', sub: 'ready to play', w: 0, secs: 0 }
  ];
  const SHEET_LABELS = { download: ['Load', 'the sheet music'], frames: ['Pages', 'find every system on the pages'] };
  $('#timeline').innerHTML = STAGES.map(s => `<li class="stage" data-stage="${s.k}">
    <span class="mv-num">${s.n ? s.n + '.' : ''}</span>
    <span class="mv-name"><span class="stage-label">${s.label}${s.k === 'done' ? '<span class="smufl fine-bar" aria-hidden="true">\uE032</span>' : ''}</span><i class="mv-sub">${s.sub}</i></span>
    <span class="mv-lead"></span><span class="stage-val"></span><span class="mv-bar"></span></li>`).join('');
  const stageEls = {};
  STAGES.forEach(s => { const li = $(`.stage[data-stage="${s.k}"]`); stageEls[s.k] = { li, val: $('.stage-val', li), bar: $('.mv-bar', li), cls: '' }; });
  const stageIdx = k => STAGES.findIndex(s => s.k === k);
  const stageLabel = k => (STAGES.find(s => s.k === k) || { label: 'Working' }).label;
  const skipped = (job, k) => (S.skip[job.id] || []).includes(k) ||
    (job.kind === 'realign' && ['download', 'frames', 'omr'].includes(k)) ||
    (job.state === 'done' && k !== 'done' && !(job.stages[k] > 0));

  /* ----------------------------------------------------- smooth progress
     The backend reports each stage's fraction (some finely, some only at start and end).
     The display never goes backwards, eases towards new values, and inside a quiet stage creeps
     forward with time at the job's own pace, slowing as it nears the next report it can expect
     (never past it). It is computed 5 times a second while a job runs (nothing runs otherwise);
     between ticks the compositor glides the bars (short linear transform transitions), so the
     motion is continuous without any per-frame work on the main thread. */
  const TICK = 200;
  const P = { id: null, st: {}, disp: {}, tgt: {}, timer: 0, last: 0, shown: {}, eta: 0 };
  const clamp01 = x => Math.max(0, Math.min(1, +x || 0));
  function resetProgress(job) {
    P.id = job.id; P.st = {}; P.disp = {}; P.tgt = {}; P.shown = {}; P.eta = 0; P.job = job; P.o = 0; P.last = 0;
    STAGES.forEach(s => { P.disp[s.k] = 0; P.tgt[s.k] = 0; });
  }
  function ingest(job) {
    if (P.id !== job.id) resetProgress(job);
    const now = performance.now(), cur = Math.max(0, stageIdx(job.stage));
    P.job = job;
    STAGES.forEach((s, i) => {
      let f = clamp01(job.stages && job.stages[s.k]);
      if (job.state === 'done' || i < cur) f = 1;          // earlier stages are complete (or were skipped)
      let st = P.st[s.k];
      if (!st) st = P.st[s.k] = { r: f, t: now, r0: f, t0: now, n: 0, active: false };
      else if (f > st.r + 1e-6) { if (st.active) st.n++; st.r = f; st.t = now; }   // never lower
      if (i === cur && !st.active) { st.active = true; st.r0 = st.r; st.t0 = now; st.t = now; st.n = 0; }
    });
    P.cur = cur;
    P.elapsed = +job.elapsed || 0; P.elapsedAt = now;
    kickProgress();
  }
  // expected seconds for stage s: the job's own pace once it has some, else the first guess
  function stageSecs(s) {
    const w = totalWeight(P.job), done = overallFrac(P.tgt);
    const el = (P.elapsed || 0) + (performance.now() - (P.elapsedAt || performance.now())) / 1000;
    if (done > 0.08 && el > 5) return Math.max(8, Math.min(900, el / done * (s.w / w)));
    return s.secs;
  }
  function stageTarget(s, i, now) {
    const st = P.st[s.k], job = P.job;
    if (!st) return 0;
    let r = st.r;
    if (job.state !== 'running' || i !== P.cur || r >= 1 || skipped(job, s.k)) return Math.max(P.tgt[s.k] || 0, r);
    // creep: speed from this stage's own reports when it has given some, else from the pace
    const step = st.n ? (st.r - st.r0) / st.n : 0;
    const maxLead = step ? Math.min(0.9 * step, 0.92 * (1 - r)) : 0.9 * (1 - r);
    const speed = st.n && st.t > st.t0 ? (st.r - st.r0) / ((st.t - st.t0) / 1000) : 1 / stageSecs(s);
    const dt = (now - st.t) / 1000;
    const lead = maxLead > 0 ? maxLead * (1 - Math.exp(-speed * dt / maxLead)) : 0;
    return Math.max(P.tgt[s.k] || 0, r + lead);
  }
  function totalWeight(job) { let w = 0; for (const s of STAGES) if (s.w && !(job && skipped(job, s.k) && job.state !== 'done')) w += s.w; return w || 1; }
  function overallFrac(vals) {
    const job = P.job; if (!job) return 0;
    let got = 0;
    for (const s of STAGES) if (s.w && !(skipped(job, s.k) && job.state !== 'done')) got += s.w * (vals[s.k] || 0);
    return got / totalWeight(job);
  }
  function kickProgress() {
    if (P.timer || !P.job || document.hidden) return;
    P.timer = setTimeout(progressTick, 0);
  }
  function progressTick() {
    P.timer = 0;
    const job = P.job; if (!job || document.hidden) return;
    const now = performance.now(), dt = Math.min(0.5, P.last ? (now - P.last) / 1000 : TICK / 1000);
    P.last = now;
    const k = 1 - Math.exp(-dt / 0.3);
    let moving = false;
    STAGES.forEach((s, i) => {
      const t = P.tgt[s.k] = stageTarget(s, i, now);
      let d = P.disp[s.k];
      // ease in, but at least 1 % of the stage per tick so it lands instead of crawling the last pixels
      if (t > d) { d += Math.max((t - d) * k, Math.min(t - d, 0.01)); if (t - d < 0.001) d = t; else moving = true; }
      P.disp[s.k] = d;
    });
    let o = overallFrac(P.disp);
    if (job.state === 'running') o = Math.min(o, 0.99);
    P.o = Math.max(P.o || 0, o);
    renderProgress(P.o);
    if (moving || job.state === 'running') P.timer = setTimeout(progressTick, TICK);
  }
  // put a bar somewhere without gliding there (a new job starts empty, not by sliding back)
  function jumpBar(el, f) {
    el.style.transition = 'none'; el.style.transform = `scaleX(${f})`;
    void el.offsetWidth; el.style.transition = '';
  }
  const PEL = { run: $('#convert-run'), fill: $('#overall-fill'), pct: $('#overall-pct'), pill: $('#job-pill'),
    pillPct: $('#job-pill-pct'), ring: $('#job-pill .ring-fg') };
  function renderProgress(o) {
    const sh = P.shown, job = P.job;
    const pct = job.state === 'done' && o > 0.995 ? 100 : Math.floor(o * 100);
    if (S.tab === 'convert' && !PEL.run.hidden) {
      // only visible changes are written (half a pixel of a ~500 px bar), on composited layers
      if (Math.abs((sh.o ?? -1) - o) > 0.0005 || (o >= 0.999 && sh.o !== o)) { PEL.fill.style.transform = `scaleX(${o.toFixed(4)})`; sh.o = o; }
      if (sh.pct !== pct) { PEL.pct.textContent = pct; sh.pct = pct; }
      const s = STAGES[P.cur];
      if (s && job.state === 'running') {
        const d = P.disp[s.k], e = stageEls[s.k], v = Math.floor(d * 100);
        if (sh.barK !== s.k) { jumpBar(e.bar, 0); sh.barK = s.k; sh.bar = 0; }
        if (Math.abs(sh.bar - d) > 0.0005) { e.bar.style.transform = `scaleX(${d.toFixed(4)})`; sh.bar = d; }
        if (sh.val !== v || sh.valK !== s.k) { e.val.textContent = v + ' %'; sh.val = v; sh.valK = s.k; }
      }
    }
    if (!PEL.pill.hidden && sh.pill !== pct) {
      sh.pill = pct;
      PEL.pillPct.textContent = pct + '%';
      PEL.ring.style.strokeDashoffset = 100 - pct;
    }
  }
  // elapsed time and the estimate of what is left: once a second, not every frame
  let clockTimer = 0;
  function tickClock() {
    const job = P.job;
    if (!job) return;
    const el = job.state === 'running' ? (P.elapsed || 0) + (performance.now() - (P.elapsedAt || performance.now())) / 1000 : (job.elapsed || 0);
    setText($('#run-elapsed'), fmtDur(el));
    let eta;
    if (job.state !== 'running') eta = job.state === 'done' ? 'all movements complete' : 'stopped';
    else {
      const p = P.o || 0;
      if (p > 0.06 && el > 4) {
        const left = el * (1 - p) / p;
        P.eta = P.eta ? P.eta * 0.85 + left * 0.15 : left;
        eta = P.eta < 50 ? 'under a minute left' : 'about ' + Math.max(1, Math.round(P.eta / 60)) + ' min left';
      } else eta = 'estimating\u2026';
    }
    setText($('#run-eta'), eta);
  }
  function startClock() { clearInterval(clockTimer); tickClock(); clockTimer = setInterval(tickClock, 1000); }
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) return;
    if (pollOn) schedulePoll(0);   // back from another window: fresh numbers at once
    kickProgress(); tickClock();
  });

  function beginJob(job, opts) {
    opts = opts || {};
    if (job.id !== 'pending' && S.skip.pending && P.id === 'pending') { S.skip[job.id] = S.skip[job.id] || S.skip.pending; }
    if (job.id !== 'pending') delete S.skip.pending;
    S.job = job; S.jobCursor = 0; S.prevJobState = 'running'; S.ended = null; S.queueNext = null;
    $('#busy-note').hidden = true;
    if (!opts.pending) refreshQueue();
    $('#log').textContent = ''; setText($('#log-count'), '0 lines'); $('#console').open = false;
    $('#convert-compose').hidden = true;
    const run = $('#convert-run'); run.hidden = false; run.classList.remove('finished', 'failed');
    $('#done-card').hidden = true; $('#error-card').hidden = true;
    const cb = $('#cancel-btn'); cb.hidden = false; cb.disabled = !!opts.pending; cb.innerHTML = icon('stop') + 'Cancel';
    const rs = job.kind !== 'convert' && S.songs.find(x => x.id === job.song_id);
    const thumb = S.runThumb ? 'yt:' + S.runThumb : (rs && rs.thumb_url) || job._thumb || 'ico:' + job.kind;
    if (S.runThumbShown !== thumb) {
      S.runThumbShown = thumb;
      $('#run-thumb').innerHTML = S.runThumb ? thumbHTML('yt', S.runThumb)
        : (rs && rs.thumb_url) || job._thumb ? `<img class="sheet-inv" alt="" decoding="async" src="${esc((rs && rs.thumb_url) || job._thumb)}">` : '<span class="smufl plate-clef" aria-hidden="true"></span>';
    }
    STAGES.forEach(s => { const e = stageEls[s.k]; e.li.className = 'stage'; e.cls = ''; e.val.textContent = ''; jumpBar(e.bar, 0); });
    jumpBar(PEL.fill, 0);
    const sheetRun = job.kind === 'convert' && S.runSheet;   // sheet music: no video frames to read
    for (const k of ['download', 'frames']) {
      const li = stageEls[k].li, base = STAGES[stageIdx(k)];
      setText($('.stage-label', li), sheetRun ? SHEET_LABELS[k][0] : base.label);
      setText($('.mv-sub', li), sheetRun ? SHEET_LABELS[k][1] : base.sub);
    }
    if (S.tab !== 'convert' && job.kind !== 'realign' && !opts.stay) setTab('convert');   // a queued start never pulls you off another tab
    resetProgress(job);
    renderJob(job);
    startClock();
    if (!opts.pending) startPolling(); else stopPolling();
  }

  // one poll_job call at a time, scheduled after the previous one answered: a slow bridge
  // (the worker busy in Python) can delay the numbers but never piles calls up or reorders them
  let pollOn = false, pollBusy = false, pollTimer = 0, pollGen = 0;
  const POLL_MS = 250, POLL_HIDDEN_MS = 1500;
  const withTimeout = (p, ms) => Promise.race([p, new Promise(r => setTimeout(() => r(undefined), ms))]);
  function startPolling() { pollOn = true; pollGen++; schedulePoll(0); }
  function stopPolling() { pollOn = false; pollGen++; clearTimeout(pollTimer); }
  function schedulePoll(ms) { clearTimeout(pollTimer); if (pollOn) pollTimer = setTimeout(pollOnce, ms); }
  async function pollOnce() {
    if (pollBusy || !pollOn) return;
    pollBusy = true;
    const t0 = performance.now(), gen = pollGen;
    let j = null;
    try { j = await withTimeout(backend && backend.poll_job ? backend.poll_job(S.jobCursor, S.job && S.job.id) : null, 10000); } catch (e) { j = null; }
    // an answer about a job we no longer show (a new one started meanwhile) is dropped
    try { if (j && pollOn && gen === pollGen) await handlePoll(j); } catch (e) { console.error(e); }
    pollBusy = false;
    schedulePoll(document.hidden ? POLL_HIDDEN_MS : Math.max(60, POLL_MS - (performance.now() - t0)));
  }
  async function handlePoll(j) {
    if (S.ended === j.id) {   // finished and shown: follow the queue to the next song
      if (j.latest && j.latest !== j.id) {
        if (Date.now() < (S.nextAt || 0)) return;   // let the result show first
        const nj = await backend.poll_job(0);
        if (nj && nj.id !== j.id && nj.state === 'running') {
          S.runThumb = ytId(S.queueNext && S.queueNext.source || '');
          toast('Next up: ' + nj.title, '');
          beginJob(nj, { stay: true });
        }
      } else if (!S.queueNext) stopPolling();
      return;
    }
    appendLogs(j.logs || []); S.jobCursor = j.cursor;
    S.job = j; renderJob(j);
    if (j.state !== 'running') {
      S.ended = j.id; onJobEnd(j);
      const q = await api('queue') || [];
      S.queueNext = q[0] || (j.latest && j.latest !== j.id ? { source: '' } : null);
      S.nextAt = Date.now() + 2600;
      renderQueue(q);
    }
  }
  function appendLogs(lines) {
    if (!lines.length) return;
    const pre = $('#log'), open = $('#console').open;
    const atBottom = !open || pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
    const frag = document.createDocumentFragment();
    for (const ln of lines) {
      const sp = document.createElement('span'); sp.textContent = ln || ' ';
      if (/error|failed|traceback|exception/i.test(ln)) sp.className = 'err';
      else if (/^(done|matched|finished)|ready/i.test(ln)) sp.className = 'ok';
      else if (/^(output folder|sheet2synth )/i.test(ln)) sp.className = 'dim';
      frag.appendChild(sp);
    }
    pre.appendChild(frag);
    while (pre.childElementCount > 3000) pre.firstChild.remove();
    if (open && atBottom) pre.scrollTop = pre.scrollHeight;
    setText($('#log-count'), pre.childElementCount + ' lines');
  }
  const RUN_LABEL = { done: 'Finished', error: 'Failed', cancelled: 'Cancelled' };
  function renderJob(j) {
    ingest(j);
    const run = $('#convert-run');
    const label = j.state === 'running' ? ({ realign: 'Re-aligning', reconvert: 'Re-converting' }[j.kind] || (j.id === 'pending' ? 'Starting' : 'Now converting')) : RUN_LABEL[j.state] || j.state;
    const stateEl = $('#run-state');
    if (stateEl.dataset.s !== j.state) { stateEl.className = 'run-state ' + j.state; stateEl.dataset.s = j.state; }
    setText(stateEl, label);
    setText($('#run-name'), j.title || 'New song');
    setText($('#overall-detail'), j.state === 'error' ? (j.error || 'Something went wrong') : (j.detail || stageLabel(j.stage) + '\u2026'));
    run.classList.toggle('finished', j.state === 'done');
    run.classList.toggle('failed', j.state === 'error' || j.state === 'cancelled');
    const curIdx = stageIdx(j.stage);
    STAGES.forEach((s, i) => {
      const e = stageEls[s.k], f = Math.min(1, (j.stages && j.stages[s.k]) || 0);
      const skip = skipped(j, s.k) || (j.state !== 'done' && i < curIdx && f === 0);
      const done = !skip && (f >= 1 || j.state === 'done' || i < curIdx);
      const active = j.state === 'running' && i === curIdx && !done && !skip;
      const failed = (j.state === 'error' || j.state === 'cancelled') && i === curIdx;
      const cls = 'stage' + (done ? ' done' : '') + (active ? ' active' : '') + (failed ? ' failed' : '') + (skip ? ' skipped' : '');
      if (e.cls !== cls) { e.li.className = cls; e.cls = cls; }
      if (!active) setText(e.val, skip ? '\u2014' : done ? (s.k === 'done' ? '' : 'Done') : failed ? 'Stopped' : '');
    });
    if (j.state !== 'running') { P.shown.bar = -1; tickClock(); }
    updateJobPill();
  }

  async function onJobEnd(j) {
    $('#cancel-btn').hidden = true;
    midiCache.clear();   // a re-align / re-convert rewrote synthesia.mid
    clearInterval(clockTimer); tickClock();
    if (j.state === 'done') {
      if (j.kind !== 'realign') {
        $('#done-card').hidden = false;
        const s = j.result || {};
        $('#done-title').textContent = j.kind === 'reconvert' ? 'Re-converted' : 'Your MIDI is ready';
        $('#done-sub').textContent = (s.title || j.title) + ' is in your library.' + (s.aligned === false && !S.alignOff[j.id]
          ? ' It could not follow the recording (no usable audio track), so it plays at the score\u2019s tempo.' : '');
        $('#done-stats').innerHTML = songChips(s, true) + followChip(s);
        S.doneSong = s;
      } else {
        toast('Re-aligned: ' + (j.title || 'song'), 'good');
        backToCompose();   // a re-align has no done card: don't leave Convert on a dead end
      }
      await refreshLibrary(j.song_id);
      if (j.kind !== 'realign' && j.result && S.prevJobState === 'running') {
        setTimeout(() => { if (S.tab === 'convert' && S.job === j && !S.queueNext) openSong(j.result.id); }, 2400);
      }
    } else if (j.state === 'error' || j.state === 'cancelled') {
      $('#error-card').hidden = false;
      const what = { realign: 'Re-alignment', reconvert: 'Re-conversion' }[j.kind] || 'Conversion';
      $('#error-title').textContent = what + (j.state === 'cancelled' ? ' cancelled' : ' failed');
      $('#error-msg').textContent = j.state !== 'cancelled' ? (j.error || 'Unknown error')
        : j.kind !== 'convert' ? 'The song was not changed.' : 'Nothing was added to your library.';
      if (j.state === 'error') $('#console').open = true;
    }
    S.prevJobState = j.state;
    updateJobPill();
  }
  $('#cancel-btn').onclick = async () => {
    const b = $('#cancel-btn'); b.disabled = true;
    b.innerHTML = icon('stop') + 'Cancelling\u2026';   // shown at once; the job stops at its next checkpoint
    await api('cancel_job');
  };
  const backToCompose = () => {
    $('#convert-run').hidden = true; $('#convert-compose').hidden = false;
    $('#busy-note').hidden = !(S.job && S.job.state === 'running');
  };
  function showRun() { $('#convert-compose').hidden = true; $('#busy-note').hidden = true; $('#convert-run').hidden = false; P.shown = {}; kickProgress(); }
  $('#queue-add').onclick = () => { backToCompose(); src.focus(); };
  $('#busy-back').onclick = showRun;
  function renderQueue(list) {
    const q = list || [], box = $('#queue');
    box.hidden = !q.length;
    $('#queue-items').innerHTML = q.map((x, i) => `<span class="queue-item" data-q="${esc(x.id)}"><i>${i + 1}.</i><b title="${esc(x.source)}">${esc(x.title)}</b><button type="button" aria-label="Remove from queue">${icon('close')}</button></span>`).join('');
  }
  async function refreshQueue() { renderQueue(await api('queue') || []); }
  $('#queue-items').addEventListener('click', async e => {
    const b = e.target.closest('button'), it = e.target.closest('.queue-item');
    if (!b || !it) return;
    it.hidden = true;   // gone at once; back if the backend says no
    const r = await api('unqueue', it.dataset.q);
    if (r) { renderQueue(r.queue); toast('Removed from the queue'); } else it.hidden = false;
  });
  $('#error-back').onclick = backToCompose;
  $('#error-retry').onclick = () => {
    const s = S.job && S.job.kind !== 'convert' && S.songs.find(x => x.id === S.job.song_id);
    backToCompose();
    if (!s) cmd.requestSubmit();                   // retry what failed, not a conversion
    else if (S.job.kind === 'reconvert') reconvert(s, true); else realign(s);
  };
  $('#done-again').onclick = () => { src.value = ''; detectSource(); backToCompose(); src.focus(); };
  $('#done-play').onclick = () => S.doneSong && openSong(S.doneSong.id);
  $('#done-synthesia').onclick = e => S.doneSong && act('open_midi', S.doneSong.id, 'Opening in Synthesia', e.currentTarget);
  $('#done-folder').onclick = e => S.doneSong && act('open_folder', S.doneSong.id, null, e.currentTarget);
  $('#log-copy').onclick = e => { e.preventDefault(); e.stopPropagation(); navigator.clipboard && navigator.clipboard.writeText($('#log').innerText).then(() => toast('Log copied', 'good')); };

  function updateJobPill() {
    const j = S.job, pill = $('#job-pill');
    const show = !!(j && j.state === 'running' && S.tab !== 'convert');
    if (pill.hidden === show) { pill.hidden = !show; P.shown.pill = -1; }
    if (!show) return;
    setText($('#job-pill-stage'), j.id === 'pending' ? 'Starting' : stageLabel(j.stage));
    if (P.job) renderProgress(P.o || 0);
  }
  $('#job-pill').onclick = () => setTab('convert');

  /* ============================================================ LIBRARY */
  async function refreshLibrary(flashId) {
    const list = await api('list_songs');
    if (list) setSongs(list, flashId);
  }
  function setSongs(list, flashId) {
    S.songs = list; S.loaded = true;
    setText($('#lib-count'), list.length);
    if (flashId) S.flash = flashId;
    if (S.tab === 'library') renderLibrary(); else prewarmLibrary();
    if (S.tab === 'player' && !S.current) renderPlayerEmpty();   // its "recently transcribed" list
    if (S.current) { const cur = list.find(s => s.id === S.current.id); if (cur) S.current = cur; }
  }
  // printed like a programme line: 3:32 · ♩ = 177 · G major · 4/4
  function songChips(s, big) {
    const c = [];
    const d = fmtDur(s.duration); if (d) c.push(`<span class="chip">${d}</span>`);
    if (s.bpm) c.push(`<span class="chip" title="Tempo"><span class="smufl met" aria-hidden="true">\uECA5</span>\u2009= ${Math.round(s.bpm)}</span>`);
    const k = keyName(s.key_fifths); if (k) c.push(`<span class="chip">${k}</span>`);
    if (s.time) c.push(`<span class="chip">${s.time[0]}/${s.time[1]}</span>`);
    if (big && s.notes) c.push(`<span class="chip">${s.notes.toLocaleString()} notes</span>`);
    const SRC = { pdf: 'PDF', image: s.pages > 1 ? s.pages + ' pages' : 'Image', musicxml: 'MusicXML', midi: 'MIDI' };
    if (big && SRC[s.source_kind]) c.push(`<span class="chip">${SRC[s.source_kind]}${s.source_kind === 'pdf' && s.pages ? ', ' + s.pages + ' pp.' : ''}</span>`);
    return c.join('');
  }
  // what the timing comes from, in words (no match percentages: they mean nothing to a player)
  const followChip = s => s.aligned
    ? '<span class="chip label good" title="Tempo, dynamics and pedal follow the recording">Follows the recording</span>'
    : '<span class="chip label plain" title="Played at the score\u2019s own tempo">Score tempo</span>';
  function filtered() {
    const q = S.q.toLowerCase();
    const l = S.songs.filter(s => (S.filter === 'all' || (S.filter === 'aligned' && s.aligned) || (S.filter === 'attention' && s.missing)) &&
      (!q || (s.title || '').toLowerCase().includes(q) || (keyName(s.key_fifths) || '').toLowerCase().includes(q) || (s.path || '').toLowerCase().includes(q)));
    const by = {
      new: (a, b) => (b.created || b.added || '').localeCompare(a.created || a.added || ''),
      old: (a, b) => (a.created || a.added || '').localeCompare(b.created || b.added || ''),
      title: (a, b) => (a.title || '').localeCompare(b.title || '', undefined, { sensitivity: 'base' }),
      long: (a, b) => (b.duration || 0) - (a.duration || 0),
      bpm: (a, b) => (b.bpm || 0) - (a.bpm || 0)
    }[S.sort];
    return l.sort(by);
  }
  // keyed rows: a row is rebuilt only when what it shows changed; filtering, searching and
  // sorting just hide and move rows
  const rows = new Map();
  const tpl = document.createElement('template');
  function rowSig(s, rel) {
    return [s.title, s.missing, rel, s.measures, s.duration, s.bpm, s.key_fifths, s.time && s.time.join('/'),
      s.aligned, s.thumb_url, s.youtube_id, !!(s.isNew || S.flash === s.id)].join('\u0001');
  }
  // build the library while the user is elsewhere and nothing else is going on, and let the
  // browser lay it out then (reading a size inside the skipped view does that), so opening the
  // Library tab costs a repaint
  let prewarmTimer = 0;
  function prewarmLibrary() {
    clearTimeout(prewarmTimer);
    prewarmTimer = setTimeout(() => idle(() => { if (S.tab !== 'library') { renderLibrary(); void $('#lib-grid').offsetHeight; } }), 60);
  }
  function renderLibrary() {
    if (!S.loaded) { setText($('#lib-summary'), 'Opening the library…'); return; }
    const grid = $('#lib-grid'), list = filtered();
    grid.classList.toggle('big', S.songs.length > 150);
    const total = S.songs.reduce((a, s) => a + (s.duration || 0), 0), al = S.songs.filter(s => s.aligned).length, miss = S.songs.filter(s => s.missing).length;
    setText($('#lib-summary'), S.songs.length ? `${S.songs.length} song${S.songs.length === 1 ? '' : 's'} \u00B7 ${fmtLong(total)} of music \u00B7 ${al} follow${al === 1 ? 's' : ''} a recording${miss ? ` \u00B7 ${miss} missing` : ''}` : 'Nothing here yet');
    setText($('[data-filter="attention"]'), 'Missing' + (miss ? ` (${miss})` : ''));
    const empty = $('#lib-empty');
    empty.hidden = list.length > 0;
    if (!list.length) {
      setText($('#lib-empty-title'), S.songs.length ? 'No matches' : 'No songs yet');
      setText($('#lib-empty-sub'), S.songs.length ? 'Try a different search or filter.' : 'Everything you convert lands here, ready to play.');
      $('#lib-empty-go').hidden = !!S.songs.length;
    }
    // drop rows of songs that left the library
    const ids = new Set(S.songs.map(s => s.id));
    for (const [id, r] of rows) if (!ids.has(id)) { r.el.remove(); rows.delete(id); }
    // build or rebuild rows (all new ones parsed in one go)
    const build = [];
    for (const s of list) {
      const rel = s.missing ? '' : relDate(s.created || s.added), r = rows.get(s.id), sig = rowSig(s, rel);
      if (!r || r.sig !== sig) build.push([s, sig, rel]);
    }
    if (build.length) {
      tpl.innerHTML = build.map(([s, , rel]) => cardHTML(s, rel)).join('');
      const els = Array.from(tpl.content.children);
      build.forEach(([s, sig], i) => {
        const old = rows.get(s.id), el = els[i];
        if (old) old.el.replaceWith(el);
        rows.set(s.id, { el, sig });
      });
    }
    // order and visibility
    const want = new Set();
    let cur = grid.firstElementChild;
    for (const s of list) {
      const el = rows.get(s.id).el;
      want.add(el);
      if (el.hidden) el.hidden = false;
      if (el === cur) { cur = cur.nextElementSibling; continue; }
      grid.insertBefore(el, cur);
    }
    for (const r of rows.values()) if (!want.has(r.el) && !r.el.hidden) r.el.hidden = true;
    S.flash = null;
  }
  function cardHTML(s, rel) {
    const img = s.thumb_url ? `<img class="sheet" alt="" loading="lazy" decoding="async" src="${esc(s.thumb_url)}" onerror="this.remove()">`
      : s.youtube_id ? `<img class="photo" alt="" loading="lazy" decoding="async" src="https://i.ytimg.com/vi/${s.youtube_id}/mqdefault.jpg" onerror="this.remove()">` : '';
    const badges = [];
    if (s.missing) badges.push('<span class="badge missing">Missing</span>');
    else if (s.isNew || S.flash === s.id) badges.push('<span class="badge new">New</span>');
    const actions = s.missing
      ? `<button class="act primary" data-a="relink">${icon('relink')}<span>Relink\u2026</span></button><button class="act" data-a="remove">${icon('remove')}<span>Remove</span></button>`
      : `<button class="act primary" data-a="play">${icon('play')}<span>Play</span></button><button class="act" data-a="synthesia" title="Open synthesia.mid in its default app">${icon('keys')}<span>Synthesia</span></button><button class="act" data-a="folder" title="Open folder">${icon('folder')}<span>Folder</span></button>`;
    return `<article class="card${s.missing ? ' missing' : ''}${S.flash === s.id ? ' flash' : ''}" data-id="${esc(s.id)}" tabindex="0" role="listitem">
      <div class="thumb">${img}</div>
      <div class="card-body">
        <h3 class="card-title" title="${esc(s.title)}">${badges.join('')}${esc(s.title)}</h3>
        <p class="card-sub">${esc(s.missing ? 'Folder not found' : rel)}${s.measures && !s.missing ? `<span class="dotsep">\u00B7</span>${s.measures} bars` : ''}</p>
        <div class="chips">${songChips(s)}${s.missing ? '' : followChip(s)}</div>
      </div>
      <div class="card-actions">${actions}<button class="more-btn" data-a="more" title="More">${icon('more')}</button></div></article>`;
  }
  $('#lib-grid').addEventListener('click', e => {
    const card = e.target.closest('.card'); if (!card) return;
    const s = S.songs.find(x => x.id === card.dataset.id); if (!s) return;
    const b = e.target.closest('[data-a]'), a = b ? b.dataset.a : (s.missing ? null : 'play');
    if (!a) return;
    e.stopPropagation();
    ({
      play: () => openSong(s.id),
      synthesia: () => act('open_midi', s.id, 'Opening in Synthesia', b),
      folder: () => act('open_folder', s.id, null, b),
      relink: () => relink(s),
      remove: () => removeSong(s),
      more: () => openMenu(b, songMenu(s))
    })[a]();
  });
  $('#lib-grid').addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.classList.contains('card')) e.target.click(); });
  // hovering a row fetches its MIDI, so Play opens without waiting for the disk
  let hoverTimer = 0;
  $('#lib-grid').addEventListener('pointerover', e => {
    const card = e.target.closest('.card'); if (!card || card.dataset.pf) return;
    clearTimeout(hoverTimer);
    hoverTimer = setTimeout(() => { card.dataset.pf = 1; prefetchMidi(S.songs.find(x => x.id === card.dataset.id)); }, 120);
  });
  function songMenu(s) {
    const has = k => s.files && s.files[k];
    if (s.missing) return [
      { icon: 'relink', label: 'Relink folder\u2026', run: () => relink(s) },
      { icon: 'remove', label: 'Remove from library', run: () => removeSong(s) }];
    return [
      { icon: 'play', label: 'Play in app', run: () => openSong(s.id) },
      { icon: 'keys', label: 'Open in Synthesia', hint: '.mid', run: () => act('open_midi', s.id, 'Opening in Synthesia') },
      { icon: 'score', label: 'Open score', hint: 'MusicXML', disabled: !has('score'), run: () => act('open_score', s.id, 'Opening the score') },
      { icon: 'external', label: 'Open standalone player', disabled: !has('player'), run: () => act('open_player_html', s.id, 'Opening the player') },
      { icon: 'folder', label: 'Open folder', run: () => act('open_folder', s.id) },
      { icon: 'target', label: 'Re-align to the recording', hint: s.can_realign ? '' : 'needs audio', disabled: !s.can_realign, run: () => realign(s) },
      { icon: 'refresh', label: 'Re-convert from video\u2026', hint: s.can_reconvert ? '' : 'no source', disabled: !s.can_reconvert, run: () => reconvert(s) },
      '-',
      { icon: 'remove', label: 'Remove from library', run: () => removeSong(s) },
      { icon: 'trash', label: 'Move to Recycle Bin\u2026', danger: true, run: () => trashSong(s) }];
  }
  // feedback first (a toast, or the button marked busy), then the backend call
  async function act(name, id, msg, btn) {
    if (msg) toast(msg);
    const r = await busy(btn, api(name, id));
    if (r && r.ok === false) toast(r.error || 'Could not open that.', 'bad');
  }
  function hideRow(id, on) { const r = rows.get(id); if (r) r.el.hidden = on !== false; }
  async function removeSong(s) {
    hideRow(s.id);
    const r = await api('remove_song', s.id);
    if (!r || !r.ok) { hideRow(s.id, false); return toast('Could not remove it.', 'bad'); }
    if (S.current && S.current.id === s.id) closeSong();
    S.songs = S.songs.filter(x => x.id !== s.id); setText($('#lib-count'), S.songs.length);
    refreshLibrary();
    toast('Removed from library (files kept)', '', s.missing ? null : { label: 'Undo', run: async () => { const x = await api('add_folder', s.path); if (x && x.ok) refreshLibrary(x.song.id); } });
  }
  async function trashSong(s) {
    const ok = await confirmModal({ title: `Move \u201C${s.title}\u201D to the Recycle Bin?`, body: 'The whole song folder \u2014 MIDI, score, tab, audio and work files \u2014 goes to the Recycle Bin. You can restore it from there.', path: s.path, ok: 'Move to Recycle Bin', danger: true });
    if (!ok) return;
    hideRow(s.id);
    const r = await api('trash_song', s.id);
    if (!r || !r.ok) { hideRow(s.id, false); return toast((r && r.error) || 'Could not move it to the Recycle Bin.', 'bad'); }
    if (S.current && S.current.id === s.id) closeSong();
    await refreshLibrary();
    toast('Moved to the Recycle Bin', 'good');
  }
  async function relink(s) {
    const r = await api('relink_song', s.id);
    if (!r || r.cancelled) return;
    if (!r.ok) return toast(r.error || 'That folder has no synthesia.mid.', 'bad');
    await refreshLibrary(r.song.id); toast('Relinked', 'good');
  }
  async function reconvert(s, confirmed) {
    if (!confirmed && !await confirmModal({ title: `Re-convert \u201C${s.title}\u201D?`, body: 'Reads the sheet music from the video again with the latest Sheet2Synth and follows the recording again. This takes a few minutes. When the new version is ready it replaces this one, and the current version goes to the Recycle Bin.', path: s.path, ok: 'Re-convert', iconName: 'refresh' })) return;
    if (S.current && S.current.id === s.id) closeSong();   // release its files before the swap
    const r = await api('start_reconvert', s.id);
    if (!r || !r.ok) return toast((r && r.error) || 'Could not re-convert.', 'bad');
    S.runThumb = s.youtube_id || null; S.runSheet = false; beginJob(r.job);
  }
  async function realign(s) {
    toast('Re-aligning \u201C' + s.title + '\u201D', '');
    const r = await api('start_realign', s.id);
    if (!r || !r.ok) return toast((r && r.error) || 'Could not re-align.', 'bad');
    S.runThumb = null; S.runSheet = false; beginJob(r.job);
  }
  $('#lib-search').addEventListener('input', e => { S.q = e.target.value.trim(); renderLibrary(); });
  $('#lib-filter').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; S.filter = b.dataset.filter; $$('#lib-filter button').forEach(x => x.classList.toggle('on', x === b)); renderLibrary(); });
  $('#lib-sort').value = S.sort;
  $('#lib-sort').addEventListener('change', e => { S.sort = e.target.value; store.set('sort', S.sort); renderLibrary(); });
  $('#lib-rescan').onclick = async e => { const l = await busy(e.currentTarget, api('rescan')); if (l) { setSongs(l); toast('Library up to date', 'good'); } };
  $('#lib-add').onclick = async e => { const r = await busy(e.currentTarget, api('add_folder')); if (r && r.ok) { await refreshLibrary(r.song.id); toast('Added to library', 'good'); } else if (r && r.error) toast(r.error, 'bad'); };
  $('#lib-empty-go').onclick = () => { setTab('convert'); src.focus(); };

  /* ============================================================= PLAYER */
  let playerLib = null;
  function loadPlayerLib() {
    if (window.S2SPlayer) return Promise.resolve(true);
    if (playerLib) return playerLib;
    playerLib = new Promise(res => {
      const base = new URL('../../web/player/', location.href).href;
      const css = document.createElement('link'); css.rel = 'stylesheet'; css.href = base + 'player.css';
      document.head.appendChild(css);
      const sc = document.createElement('script'); sc.src = base + 'player.js';
      sc.onload = () => res(!!window.S2SPlayer);
      sc.onerror = () => { css.remove(); sc.remove(); res(false); };
      document.head.appendChild(sc);
    }).then(ok => { if (!ok) playerLib = null; return ok; });
    return playerLib;
  }
  // MIDI bytes by song id: fetched on hover, used by Play (a few, most recent kept)
  const midiCache = new Map();
  function prefetchMidi(s) {
    if (!s || s.missing || MOCK || !s.midi_url) return null;
    let p = midiCache.get(s.id);
    if (!p) {
      p = fetch(s.midi_url).then(r => { if (!r.ok) throw new Error('MIDI not found (' + r.status + ')'); return r.arrayBuffer(); });
      p.catch(() => midiCache.delete(s.id));
      midiCache.set(s.id, p);
      while (midiCache.size > 6) midiCache.delete(midiCache.keys().next().value);
    }
    return p;
  }
  function showPlaceholder(title, sub, actionsHTML, extra) {
    const ph = $('#player-placeholder');
    $('#ph-title').textContent = title; $('#ph-sub').textContent = sub;
    $('#ph-actions').innerHTML = actionsHTML || '';
    const old = $('.ph-recent', ph); if (old) old.remove();
    if (extra) $('#ph-actions').insertAdjacentHTML('beforebegin', extra);
    ph.hidden = false;
  }
  function hidePlaceholder() { $('#player-placeholder').hidden = true; }
  function renderPlayerEmpty() {
    $('#player-bar').hidden = true;
    const recent = S.songs.filter(s => !s.missing).slice().sort((a, b) => (b.created || '').localeCompare(a.created || '')).slice(0, 4);
    showPlaceholder('Pick a song to play', recent.length ? 'Recently transcribed:' : 'Convert a video and it plays right here, falling notes and all.',
      `<button class="btn primary" data-ph="library">${icon('library')}Open library</button>`,
      recent.length ? `<div class="ph-recent">${recent.map(s => `<button data-ph-song="${esc(s.id)}"><span class="mini">${s.thumb_url ? `<img alt="" decoding="async" src="${esc(s.thumb_url)}">` : ''}</span><b>${esc(s.title)}</b><small>${fmtDur(s.duration) || ''}</small>${icon('play')}</button>`).join('')}</div>` : '');
  }
  $('#player-placeholder').addEventListener('click', e => {
    const b = e.target.closest('[data-ph], [data-ph-song]'); if (!b) return;
    if (b.dataset.phSong) return openSong(b.dataset.phSong);
    const a = b.dataset.ph, id = S.current && S.current.id;
    if (a === 'library') setTab('library');
    if (a === 'synthesia') act('open_midi', id, 'Opening in Synthesia');
    if (a === 'standalone') act('open_player_html', id, 'Opening the player');
    if (a === 'folder') act('open_folder', id, null, b);
    if (a === 'retry') openSong(id);
  });
  function closeSong() {
    if (S.player) { try { S.player.destroy(); } catch (e) { /* ignore */ } S.player = null; }
    $('#player-host').innerHTML = ''; S.current = null; renderPlayerEmpty();
  }
  async function openSong(id) {
    const s = S.songs.find(x => x.id === id) || (S.job && S.job.result && S.job.result.id === id ? S.job.result : null);
    if (!s) return toast('Song not found.', 'bad');
    if (s.missing) return toast('That song folder is missing.', 'bad');
    if (S.player) { try { S.player.destroy(); } catch (e) { /* ignore */ } S.player = null; }
    S.current = s;
    const midiP = prefetchMidi(s);
    $('#player-bar').hidden = false;
    $('#player-name').textContent = s.title;
    $('#player-chips').innerHTML = songChips(s) + followChip(s);
    $('#player-score').hidden = !(s.files && s.files.score);
    const host = $('#player-host');
    host.innerHTML = '<div class="player-loading"><div class="spinner"></div></div>';
    hidePlaceholder();
    if (S.tab !== 'player') setTab('player');
    await afterPaint();   // the click shows first, then the build
    if (S.current !== s) return;
    const ok = await loadPlayerLib();
    if (S.current !== s) return;
    const fallbackActs = `<button class="btn primary" data-ph="synthesia">${icon('keys')}Open in Synthesia</button>` +
      (s.files && s.files.player ? `<button class="btn" data-ph="standalone">${icon('external')}Standalone player</button>` : '') +
      `<button class="btn" data-ph="folder">${icon('folder')}Folder</button>`;
    if (!ok) {
      host.innerHTML = '';
      return showPlaceholder('In-app player not installed yet', 'The player component (sheet2synth/web/player) is missing, so this song can\u2019t play here. Open it in Synthesia or the standalone player instead.', fallbackActs);
    }
    try {
      const midi = MOCK || !s.midi_url ? window.MockApi.demo_midi(s.id) : await midiP;
      if (S.current !== s) return;
      host.innerHTML = '';
      S.player = window.S2SPlayer.create(host, {
        midi, audioUrl: (s.aligned && s.audio_url) || undefined,   // unaligned: Original/Both would drift
        audioOffset: +s.audio_offset || 0,
        firstBar: s.first_bar != null ? s.first_bar : (s.aligned ? 0 : 1),   // match the sheet's bar numbers
        title: s.title, theme: 'dark',
        samplesBaseUrl: new URL('../../web/player/piano/', location.href).href,
        onState: st => { S.playerState = st; },
        keyboard: () => S.tab === 'player'   // keys only while its tab is the one shown
      });
      if (S.tab === 'player' && S.player.focus) S.player.focus();   // Space plays right away
    } catch (e) {
      console.error(e); host.innerHTML = '';
      midiCache.delete(s.id);
      showPlaceholder('The player hit a snag', String(e && e.message || e), `<button class="btn primary" data-ph="retry">${icon('refresh')}Try again</button>` + fallbackActs);
    }
  }
  $('#player-back').onclick = () => setTab('library');
  $('#player-synthesia').onclick = e => S.current && act('open_midi', S.current.id, 'Opening in Synthesia', e.currentTarget);
  $('#player-score').onclick = e => S.current && act('open_score', S.current.id, 'Opening the score', e.currentTarget);
  $('#player-folder').onclick = e => S.current && act('open_folder', S.current.id, null, e.currentTarget);

  /* ======================================================== VIDEO EXPORT */
  // Renders the falling notes frame by frame with the player's own renderer and
  // encoder (S2SPlayer.exportVideo); the backend muxes the MP4 into <song>/videos.
  const RES = { '720p': [1280, 720], '1080p': [1920, 1080], '1440p': [2560, 1440], '4K': [3840, 2160] };
  const EX = { running: null };
  function exportPrefs(s) {
    const p = Object.assign({ res: '1080p', shape: 'wide', fps: 60, audio: 'piano', titleCard: true, progress: false,
      watermark: '', subtitle: '' }, store.get('export', {}));
    const v = S.player && S.player.getView ? S.player.getView() : {};
    p.theme = p.themeLock && p.theme ? p.theme : (v.theme || p.theme || 'recital');
    p.view = v;
    p.range = p.shape === 'tall' ? 'fit' : (v.range || 'full');
    if (p.audio === 'original' && !(s.aligned && s.audio_url)) p.audio = 'piano';
    p.title = s.title;
    return p;
  }
  function exportDims(p) {
    const [w, h] = RES[p.res] || RES['1080p'];
    return p.shape === 'tall' ? [h, w] : [w, h];
  }
  function u8b64(u) { let s = ''; for (let i = 0; i < u.length; i += 32768) s += String.fromCharCode.apply(null, u.subarray(i, i + 32768)); return btoa(s); }
  async function postBytes(url, data) {
    const r = await fetch(url, { method: 'POST', body: data, headers: { 'Content-Type': 'application/octet-stream' } });
    if (!r.ok) throw new Error('the app refused the video data (' + r.status + ')');
  }

  async function openExport() {
    const s = S.current;
    if (!s || !S.player || !window.S2SPlayer) return toast('Open a song in the player first.', 'bad');
    if (MOCK && !params.has('exportui')) return toast('Video export runs in the desktop app.', '');
    if (!MOCK && (!window.S2SPlayer.exportVideo || typeof VideoEncoder === 'undefined')) return toast('Video export needs the desktop app (WebView2).', 'bad');
    if (EX.running) return toast('A video is already being exported.', 'bad');
    if (S.player.pause) S.player.pause();
    const P2 = exportPrefs(s);
    const themes = window.S2SPlayer.themes || [];
    const root = $('#modal-root');
    root.innerHTML = `<div class="modal export-modal" role="dialog" aria-modal="true" aria-label="Export video">
      <div class="ex-head"><div class="m-ico ex-ico">${icon('film')}</div><div><h3>Export video</h3>
        <p>Every frame rendered and encoded in full, so motion stays perfectly smooth at any resolution.</p></div></div>
      <div class="ex-grid">
        <div class="ex-left">
          <div class="ex-preview"><canvas id="ex-canvas"></canvas><div class="ex-badge" id="ex-badge"></div></div>
          <div class="ex-run" id="ex-run" hidden>
            <div class="ex-bar"><i id="ex-fill"></i></div>
            <div class="ex-stat"><b id="ex-stage">Preparing\u2026</b><span id="ex-eta"></span></div>
          </div>
          <div class="ex-done" id="ex-done" hidden></div>
        </div>
        <div class="ex-form" id="ex-form">
          <div class="field"><span>Resolution</span><div class="seg ex-seg" data-k="res">${Object.keys(RES).map(k => `<button data-v="${k}">${k}</button>`).join('')}</div></div>
          <div class="field"><span>Format</span><div class="seg ex-seg" data-k="shape"><button data-v="wide">16:9 Landscape</button><button data-v="tall">9:16 Shorts</button></div></div>
          <div class="field"><span>Keyboard</span><div class="seg ex-seg" data-k="range"><button data-v="full">88 keys</button><button data-v="fit">Fit the song</button></div></div>
          <div class="field"><span>Frame rate</span><div class="seg ex-seg" data-k="fps"><button data-v="30">30 fps</button><button data-v="60">60 fps</button></div></div>
          <div class="field"><span>Design</span><select data-k="theme">${themes.map(t => `<option value="${esc(t.id)}">${esc(t.name)}</option>`).join('')}</select></div>
          <div class="field"><span>Sound</span><div class="seg ex-seg" data-k="audio"><button data-v="piano">Piano</button><button data-v="original" ${s.aligned && s.audio_url ? '' : 'disabled title="Only for songs that follow a recording"'}>Original</button><button data-v="none">None</button></div>
            <small id="ex-audio-note"></small></div>
          <div class="field"><span>Title</span><input data-k="title" maxlength="120" spellcheck="false"><input data-k="subtitle" maxlength="120" placeholder="Subtitle, e.g. Piano tutorial (optional)" spellcheck="false"></div>
          <div class="field"><span>Watermark</span><input data-k="watermark" maxlength="60" placeholder="Your channel name (optional)" spellcheck="false"></div>
          <div class="ex-toggles">
            <label class="toggle"><input type="checkbox" data-k="titleCard"><i></i><span><b>Title card</b><small>first 5 seconds</small></span></label>
            <label class="toggle"><input type="checkbox" data-k="progress"><i></i><span><b>Progress line</b><small>along the top</small></span></label>
          </div>
          <small class="ex-hint">Note speed, note names, particles and bar lines come from the player's Design panel.</small>
        </div>
      </div>
      <div class="m-actions"><span class="ex-size" id="ex-size"></span><button class="btn" data-x="close">Cancel</button><button class="btn primary" data-x="go">${icon('download')}Export</button></div>
    </div>`;
    root.hidden = false;
    const M = $('.export-modal', root), form = $('#ex-form', M), cv = $('#ex-canvas', M);
    const prev = { r: null, song: null, t: 0 };

    function sync() {
      $$('.ex-seg', form).forEach(g => $$('button', g).forEach(b => b.classList.toggle('on', String(P2[g.dataset.k]) === b.dataset.v)));
      $('select[data-k="theme"]', form).value = P2.theme;
      $$('input[data-k]', form).forEach(i => { if (i.type === 'checkbox') i.checked = !!P2[i.dataset.k]; else if (document.activeElement !== i) i.value = P2[i.dataset.k] || ''; });
      const [w, h] = exportDims(P2);
      $('#ex-badge', M).textContent = `${w}\u00D7${h} \u00B7 ${P2.fps} fps`;
      $('#ex-audio-note', M).textContent = P2.audio === 'piano' ? 'Rendered with the player\u2019s piano: exactly what Play sounds like.'
        : P2.audio === 'original' ? 'The recording, lined up with the notes.' : 'Silent video.';
      const mb = (w * h * P2.fps * 0.13 / 8 / 1e6) * ((+s.duration || 180) + 5) * 0.7;
      $('#ex-size', M).textContent = '\u2248 ' + (mb > 1000 ? (mb / 1000).toFixed(1) + ' GB' : Math.round(mb) + ' MB');
      drawPreview();
    }
    function drawPreview() {
      if (EX.running) return;
      const [w, h] = exportDims(P2), box = cv.parentNode.getBoundingClientRect();
      const scale = Math.min(box.width / w, box.height / h), cw = Math.round(w * scale), ch = Math.round(h * scale);
      cv.style.width = cw + 'px'; cv.style.height = ch + 'px';
      const song = S.player.song;
      if (!prev.r) {
        prev.r = new window.S2SPlayer.core.Renderer(cv, song, {});
        const ns = song.notes; prev.t = ns.length ? ns[Math.floor(ns.length * 0.3)].start + 0.4 : 1;
      }
      const v = P2.view || {}, base = w >= h ? 1920 : 1080;
      prev.r.set({ theme: P2.theme, fall: v.fall, labels: v.labels, range: P2.range, particles: false, bars: v.bars !== false,
        pedal: false, title: P2.title, subtitle: P2.subtitle, titleCard: P2.titleCard, progress: P2.progress, watermark: P2.watermark });
      prev.r.setSize(base, base * h / w, cw * (devicePixelRatio || 1) / base);
      prev.r.draw(prev.t, 0, { videoTime: P2.titleCard ? 2.0 : 10, spawn: false });
    }
    form.addEventListener('click', e => {
      const b = e.target.closest('.ex-seg button'); if (!b || EX.running) return;
      const k = b.parentNode.dataset.k; P2[k] = k === 'fps' ? +b.dataset.v : b.dataset.v;
      if (k === 'shape') P2.range = P2.shape === 'tall' ? 'fit' : ((P2.view && P2.view.range) || 'full');   // Shorts: wide enough notes
      sync();
    });
    form.addEventListener('input', e => {
      const i = e.target.closest('[data-k]'); if (!i || EX.running) return;
      P2[i.dataset.k] = i.type === 'checkbox' ? i.checked : i.value;
      if (i.dataset.k === 'theme') P2.themeLock = true;
      sync();
    });
    const save = () => store.set('export', { res: P2.res, shape: P2.shape, fps: P2.fps, audio: P2.audio, titleCard: P2.titleCard,
      progress: P2.progress, watermark: P2.watermark, subtitle: P2.subtitle, theme: P2.theme, themeLock: !!P2.themeLock });
    const close = () => {
      if (EX.running) return;
      save();
      root.hidden = true; root.innerHTML = ''; S.modal = null;
    };
    S.modal = () => { if (EX.running) EX.running.cancel(); else close(); };
    root.onclick = e => {
      if (e.target === root) return close();
      const b = e.target.closest('[data-x]'); if (!b) return;
      if (b.dataset.x === 'close') { if (EX.running) EX.running.cancel(); else close(); }
      if (b.dataset.x === 'go') run();
      if (b.dataset.x === 'open' && EX.path) api('open_file', EX.path);
      if (b.dataset.x === 'reveal' && EX.path) api('reveal_file', EX.path);
    };
    afterPaint().then(sync);

    async function run() {
      if (MOCK) return toast('Video export runs in the desktop app.', '');
      save();
      const [w, h] = exportDims(P2), goBtn = $('[data-x="go"]', M), closeBtn = $('[data-x="close"]', M);
      const signal = { aborted: false };
      let eid = null, url = null;
      EX.running = { cancel() { signal.aborted = true; $('#ex-stage', M).textContent = 'Cancelling\u2026'; } };
      EX.path = null;
      M.classList.add('running'); goBtn.disabled = true; closeBtn.textContent = 'Cancel export';
      $('#ex-run', M).hidden = false; $('#ex-done', M).hidden = true;
      const fill = $('#ex-fill', M), stage = $('#ex-stage', M), eta = $('#ex-eta', M);
      const pctx = cv.getContext('2d');
      const setP = (f, text) => { fill.style.width = (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%'; if (text) stage.textContent = text; };
      const t0 = performance.now();
      try {
        let bank = S.player.engine && S.player.engine.bank;
        if (!bank && P2.audio === 'piano') {
          setP(0, 'Loading the piano\u2026');
          bank = await window.S2SPlayer.core.loadBank({ samplesBaseUrl: new URL('../../web/player/piano/', location.href).href });
        }
        const r = await fetch(s.midi_url); if (!r.ok) throw new Error('MIDI not found (' + r.status + ')');
        const midi = await r.arrayBuffer();
        const sink = {
          begin: async info => {
            const b = await api('export_begin', s.id, { width: info.width, height: info.height, fps: info.fps, frames: info.frames,
              preroll: info.preroll, codec: info.codec, description: u8b64(info.description), title: P2.title || s.title,
              design: (themes.find(t => t.id === P2.theme) || {}).name || P2.theme });
            if (!b || !b.ok) throw new Error((b && b.error) || 'could not start the export');
            eid = b.id; url = b.url; EX.path = b.path;
          },
          audio: (pcm, sr) => postBytes(url + 'audio?sr=' + sr, pcm),
          video: bytes => postBytes(url + 'video', bytes),
        };
        const res = await window.S2SPlayer.exportVideo({
          midi, firstBar: s.first_bar != null ? s.first_bar : (s.aligned ? 0 : 1),
          width: w, height: h, fps: P2.fps, view: Object.assign({}, P2.view, { theme: P2.theme, range: P2.range }),
          title: P2.title, subtitle: P2.subtitle, titleCard: P2.titleCard, progress: P2.progress, watermark: P2.watermark,
          audio: P2.audio === 'piano' ? 'piano' : 'none', bank, signal,
          onProgress(st, f, canvas, info) {
            if (st === 'audio') setP(f * 0.08, 'Rendering the piano\u2026');
            else {
              setP(0.08 + f * 0.86, `Rendering video \u00B7 ${Math.round(f * 100)}%`);
              if (info && info.fps > 0 && f > 0.01) {
                const left = (info.frames - info.frame) / info.fps;
                eta.textContent = `${Math.round(info.fps)} fps \u00B7 ${fmtDur(left)} left`;
              }
              if (canvas) { cv.width = cv.clientWidth * (devicePixelRatio || 1); cv.height = cv.clientHeight * (devicePixelRatio || 1); pctx.drawImage(canvas, 0, 0, cv.width, cv.height); }
            }
          }
        }, sink);
        setP(0.95, 'Writing the MP4\u2026'); eta.textContent = '';
        const fin = await api('export_finish', eid, P2.audio);
        if (!fin || !fin.ok) throw new Error((fin && fin.error) || 'could not write the video');
        let st;
        for (;;) {
          await new Promise(r2 => setTimeout(r2, 300));
          st = await api('export_status', eid);
          if (!st || st.state === 'done' || st.state === 'error' || st.state === 'unknown') break;
          setP(0.95 + 0.05 * (st.progress || 0));
        }
        if (!st || st.state !== 'done') throw new Error((st && st.error) || 'the video could not be written');
        setP(1, 'Done');
        const secs = (performance.now() - t0) / 1000;
        $('#ex-run', M).hidden = true;
        const done = $('#ex-done', M);
        done.hidden = false;
        done.innerHTML = `<div class="ex-ok">${icon('check')}<div><b>Video saved</b><small>${res.width}\u00D7${res.height} \u00B7 ${res.fps} fps \u00B7 ${fmtDur(res.duration)} \u00B7 ${(st.size / 1e6).toFixed(st.size > 1e8 ? 0 : 1)} MB \u00B7 made in ${fmtDur(secs)}</small></div></div>
          <code>${esc(st.path)}</code>
          <div class="ex-done-actions"><button class="btn primary small" data-x="open">${icon('play')}Play video</button><button class="btn small" data-x="reveal">${icon('folder')}Show in folder</button></div>`;
        toast('Video exported', 'good');
      } catch (e) {
        const cancelled = signal.aborted || (e && e.cancelled);
        if (eid) api('export_cancel', eid);
        $('#ex-run', M).hidden = true;
        if (!cancelled) {
          console.error(e);
          const done = $('#ex-done', M); done.hidden = false;
          done.innerHTML = `<div class="ex-ok bad">${icon('alert')}<div><b>Export failed</b><small>${esc(String(e && e.message || e))}</small></div></div>`;
        } else toast('Export cancelled', '');
      } finally {
        EX.running = null;
        M.classList.remove('running'); goBtn.disabled = false; closeBtn.textContent = 'Close';
        prev.r = null; drawPreview();
      }
    }
  }
  $('#player-export').onclick = () => openExport();

  /* ======================================================= drag & drop */
  let dragDepth = 0;
  const hasFiles = e => e.dataTransfer && Array.from(e.dataTransfer.types || []).includes('Files');
  addEventListener('dragenter', e => { if (!hasFiles(e)) return; e.preventDefault(); dragDepth++; $('#drop-overlay').hidden = false; });
  addEventListener('dragover', e => { if (hasFiles(e)) e.preventDefault(); });
  addEventListener('dragleave', e => { if (!hasFiles(e)) return; dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) $('#drop-overlay').hidden = true; });
  addEventListener('drop', e => {
    if (!hasFiles(e)) return;
    e.preventDefault(); dragDepth = 0; $('#drop-overlay').hidden = true;
    const f = e.dataTransfer.files[0];
    if (!f) return;
    if (f.pywebviewFullPath) return useDropped([f.pywebviewFullPath]);
    // in the desktop app the full path arrives via S2S.onNativeDrop; in a browser only the name exists
    S.dropTimer = setTimeout(() => { if (MOCK) useDropped(['C:\\Users\\you\\Videos\\' + f.name]); }, 400);
  });
  function useDropped(paths) {
    clearTimeout(S.dropTimer);
    paths = (paths || []).filter(Boolean);
    if (!paths.length) return;
    if (S.tab !== 'convert') setTab('convert');
    if (!$('#convert-run').hidden) backToCompose();
    // a recording dropped on its own while sheet music is chosen: the performance to follow
    const cur = SHEET_KINDS.includes(fileKind(src.value.trim()));
    if (cur && paths.length === 1 && (fileKind(paths[0]) === 'audio' || (fileKind(paths[0]) === 'video'))) {
      recIn.value = paths[0]; recInfo(); toast('Recording added: the MIDI will follow it.', 'good'); return;
    }
    if (/^https?:\/\//i.test(paths[0])) { src.value = paths[0]; S.more = []; detectSource(); return; }
    setSourceFiles(paths.slice().sort((a, b) => a.split(/[\\/]/).pop().toLowerCase().localeCompare(b.split(/[\\/]/).pop().toLowerCase())));
  }

  /* ========================================================== keyboard */
  addEventListener('keydown', async e => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (e.key === 'F11') { e.preventDefault(); setFull(await api('win_toggle_fullscreen')); return; }
    if (e.key === 'Escape') {
      if (S.menu) return S.menu();
      if (S.modal) return S.modal();
      if (typing) return document.activeElement.blur();
      if (S.fullscreen) { e.preventDefault(); setFull(await api('win_set_fullscreen', false)); }
      return;
    }
    if (e.ctrlKey && /^[123]$/.test(e.key)) { e.preventDefault(); setTab(TABS[+e.key - 1]); return; }
    if (e.ctrlKey && e.key.toLowerCase() === 'f') { e.preventDefault(); if (S.tab !== 'library') setTab('library'); $('#lib-search').focus(); return; }
  });
  addEventListener('paste', e => {
    if (/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
    const t = (e.clipboardData && e.clipboardData.getData('text') || '').trim();
    if (!t || !(/^https?:\/\//i.test(t) || isVideoPath(t))) return;
    e.preventDefault();
    useDropped([t]);
  });

  // The first time a face is shaped with a feature set (small caps, old-style or tabular figures,
  // italic) the browser loads the font and builds its shaping caches: tens of ms. Do that once,
  // off screen, while idle, so no click pays for it.
  function warmFonts() {
    const w = document.createElement('div');
    w.setAttribute('aria-hidden', 'true');
    w.style.cssText = 'position:fixed;left:-9999px;top:0;visibility:hidden;contain:strict;width:10px;height:10px';
    const t = 'Aa Bb Cc Dd 0123456789 % \u00B7 \u2013 Library Convert Player Play Folder Synthesia';
    const looks = [['--text', ''], ['--text', 'font-style:italic'], ['--text', 'font-variant-caps:all-small-caps;letter-spacing:.1em'],
      ['--text', 'font-variant-numeric:oldstyle-nums'], ['--text', 'font-style:italic;font-variant-numeric:oldstyle-nums'],
      ['--text', 'font-variant-numeric:lining-nums tabular-nums'], ['--display', ''], ['--display', 'font-style:italic'],
      ['--display', 'font-variant-numeric:lining-nums tabular-nums'], ['--mono', '']];
    w.innerHTML = looks.map(([f, css]) => `<span style="font-family:var(${f});${css}">${t}</span>`).join('') +
      '<span class="smufl">\uE050\uE4C0\uE032\uECA5</span>';
    document.body.appendChild(w);
    void w.offsetWidth;
    requestAnimationFrame(() => setTimeout(() => w.remove(), 0));
  }

  /* ============================================================== boot */
  window.S2S = { onNativeDrop: useDropped, setTab, openSong, state: S };

  // the window is usable at once: the Convert form shows before the backend has answered
  if (params.get('reduced') === '1') document.body.classList.add('reduced');
  $('#opt-align').checked = store.get('align', true);
  $('#opt-guitar').checked = store.get('guitarTab', false);
  $('#opt-out').value = store.get('out', '') || '';
  swingUI(); tuneSummary();
  setTab(params.get('tab') || 'convert');
  document.body.classList.remove('booting');
  if (S.tab === 'convert' && !params.get('demo')) src.focus({ preventScroll: true });

  async function boot() {
    if (MOCK) backend = window.MockApi;
    else {
      backend = await whenPywebview();
      if (!backend) { backend = window.MockApi; toast('Desktop bridge not found \u2014 showing demo data.', 'bad'); }
    }
    backendReady(backend);
    const st = await api('get_state') || {};
    S.defaultOut = st.default_out || '';
    setFull(st.fullscreen);
    if (!$('#opt-out').value) $('#opt-out').value = S.defaultOut;
    setSongs(st.library || []);
    if (params.get('open') === 'tune') tune.classList.add('open');
    if (params.get('src')) { src.value = params.get('src'); detectSource(); }
    if (st.job && st.job.state === 'running') { beginJob(st.job); }
    const demo = params.get('demo');
    if (MOCK && demo) {
      const j = MockApi._demo(demo); S.runThumb = null;
      beginJob(j); stopPolling();
      appendLogs(j.logs); S.prevJobState = 'demo'; renderJob(j);
      if (j.state !== 'running') onJobEnd(j);
      if (params.get('log') === '1') $('#console').open = true;
    }
    if (params.get('song')) openSong(params.get('song'));
    if (MOCK && params.get('menu')) setTimeout(() => { const c = $(`.card[data-id="${params.get('menu')}"] .more-btn`); if (c) c.click(); }, 100);
    if (MOCK && params.get('modal') === 'trash' && S.songs[0]) setTimeout(() => trashSong(S.songs[0]), 100);
    if (MOCK && params.get('toast')) toast(params.get('toast'), 'good', { label: 'Undo', run() {} });
    idle(warmFonts);
    idle(() => loadPlayerLib());   // the first Play needs no download
  }
  boot();
})();
