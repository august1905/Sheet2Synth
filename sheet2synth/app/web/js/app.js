/* Sheet2Synth desktop front end. Talks to Python through pywebview's js_api
   (sheet2synth/app/api.py) or, with ?mock=1 / file://, to js/mock.js. */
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

  /* ================================================================ API */
  let backend = null;
  function whenPywebview() {
    return new Promise(res => {
      if (window.pywebview && window.pywebview.api) return res(window.pywebview.api);
      window.addEventListener('pywebviewready', () => res(window.pywebview.api), { once: true });
      setTimeout(() => res(null), 6000);
    });
  }
  async function api(name, ...args) {
    try {
      const fn = backend && backend[name];
      if (!fn) throw new Error('API not available: ' + name);
      return await fn.apply(backend, args);
    } catch (e) {
      console.error(name, e);
      toast(String(e && e.message || e), 'bad');
      return null;
    }
  }

  /* ============================================================ helpers */
  const MAJ = { '-7': 'C\u266D', '-6': 'G\u266D', '-5': 'D\u266D', '-4': 'A\u266D', '-3': 'E\u266D', '-2': 'B\u266D', '-1': 'F', 0: 'C', 1: 'G', 2: 'D', 3: 'A', 4: 'E', 5: 'B', 6: 'F\u266F', 7: 'C\u266F' };
  const MIN = { '-7': 'A\u266D', '-6': 'E\u266D', '-5': 'B\u266D', '-4': 'F', '-3': 'C', '-2': 'G', '-1': 'D', 0: 'A', 1: 'E', 2: 'B', 3: 'F\u266F', 4: 'C\u266F', 5: 'G\u266F', 6: 'D\u266F', 7: 'A\u266F' };
  const keyName = f => (f === null || f === undefined || MAJ[f] === undefined) ? null : MAJ[f] + ' major';
  const fmtDur = s => { if (s == null || isNaN(s)) return null; s = Math.round(s); const h = (s / 3600) | 0, m = ((s % 3600) / 60) | 0, x = s % 60; return (h ? h + ':' + String(m).padStart(2, '0') : m) + ':' + String(x).padStart(2, '0'); };
  const fmtLong = s => { s = Math.round(s || 0); const h = (s / 3600) | 0, m = Math.round((s % 3600) / 60); return h ? `${h} h ${m} min` : `${m} min`; };
  const rtf = new Intl.RelativeTimeFormat('en', { numeric: 'auto' });
  function relDate(iso) {
    if (!iso) return '';
    const d = new Date(iso), diff = (d - Date.now()) / 1000, a = Math.abs(diff);
    if (a < 60) return 'just now';
    if (a < 3600) return rtf.format(Math.round(diff / 60), 'minute');
    if (a < 86400) return rtf.format(Math.round(diff / 3600), 'hour');
    if (a < 86400 * 7) return rtf.format(Math.round(diff / 86400), 'day');
    return d.toLocaleDateString(undefined, { day: 'numeric', month: 'short', year: d.getFullYear() === new Date().getFullYear() ? undefined : 'numeric' });
  }
  const quality = s => {
    // share of sheet notes whose timing came straight from the audio
    const a = s.align || {};
    if (typeof a.matched_pct === 'number') return a.matched_pct / 100;
    if (a.matched && a.score_notes) return a.matched / a.score_notes;
    return null;
  };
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

  /* ============================================================== state */
  const S = { tab: 'convert', songs: [], fullscreen: false, defaultOut: '', job: null, jobCursor: 0, pollTimer: 0,
    filter: 'all', sort: store.get('sort', 'new'), q: '', source: { kind: null }, current: null, player: null, prevJobState: null };

  /* ============================================================== toasts */
  function toast(msg, kind, action) {
    const t = document.createElement('div');
    t.className = 'toast ' + (kind || '');
    t.innerHTML = `<span class="t-ico">${icon(kind === 'bad' ? 'alert' : kind === 'good' ? 'check' : 'sparkles')}</span><span class="t-msg">${esc(msg)}</span>`;
    if (action) {
      const b = document.createElement('button'); b.textContent = action.label;
      b.onclick = () => { action.run(); close(); }; t.appendChild(b);
    }
    $('#toasts').appendChild(t);
    const close = () => { t.classList.add('out'); setTimeout(() => t.remove(), 350); };
    setTimeout(close, action ? 6500 : 3800);
  }

  /* =============================================================== modal */
  function confirmModal({ title, body, path, ok, danger, iconName }) {
    return new Promise(res => {
      const root = $('#modal-root');
      root.innerHTML = `<div class="modal" role="dialog" aria-modal="true">
        <div class="m-ico">${icon(iconName || 'trash')}</div><h3>${esc(title)}</h3><p>${esc(body)}</p>
        ${path ? `<code>${esc(path)}</code>` : ''}
        <div class="m-actions"><button class="btn ghost" data-r="0">Cancel</button>
        <button class="btn ${danger ? 'danger' : 'primary'}" data-r="1">${esc(ok || 'OK')}</button></div></div>`;
      root.hidden = false; root.classList.remove('closing');
      const done = v => { root.classList.add('closing'); setTimeout(() => { root.hidden = true; root.innerHTML = ''; }, 240); S.modal = null; res(v); };
      S.modal = () => done(false);
      root.onclick = e => { if (e.target === root) done(false); const b = e.target.closest('[data-r]'); if (b) done(b.dataset.r === '1'); };
      setTimeout(() => $('[data-r="1"]', root).focus(), 50);
    });
  }

  /* ================================================================ menu */
  function openMenu(anchor, items) {
    const m = $('#menu');
    m.innerHTML = items.map((it, i) => it === '-' ? '<hr>' :
      `<button data-i="${i}" class="${it.danger ? 'danger' : ''}" ${it.disabled ? 'disabled' : ''}>${icon(it.icon)}${esc(it.label)}${it.hint ? `<small>${esc(it.hint)}</small>` : ''}</button>`).join('');
    m.hidden = false;
    const r = anchor.getBoundingClientRect(), mw = m.offsetWidth, mh = m.offsetHeight;
    let x = r.right - mw, y = r.bottom + 8, oy = 'top';
    if (x < 12) x = 12;
    if (y + mh > innerHeight - 12) { y = r.top - mh - 8; oy = 'bottom'; }
    m.style.left = x + 'px'; m.style.top = y + 'px'; m.style.setProperty('--ox', oy + ' right');
    anchor.classList.add('open');
    m.style.animation = 'none'; void m.offsetWidth; m.style.animation = '';
    S.menu = () => { m.hidden = true; anchor.classList.remove('open'); S.menu = null; };
    m.onclick = e => { const b = e.target.closest('[data-i]'); if (!b) return; const it = items[+b.dataset.i]; S.menu && S.menu(); it.run(); };
  }
  document.addEventListener('pointerdown', e => { if (S.menu && !e.target.closest('#menu') && !e.target.closest('.more-btn')) S.menu(); }, true);

  /* ================================================================ tabs */
  const TABS = ['convert', 'library', 'player'];
  function moveIndicator() {
    const b = $(`.tab[data-tab="${S.tab}"]`), ind = $('#tab-indicator');
    if (!b) return;
    ind.style.width = b.offsetWidth + 'px';
    ind.style.transform = `translateX(${b.offsetLeft}px)`;
  }
  function setTab(tab, opts) {
    if (!TABS.includes(tab)) tab = 'convert';
    const prev = S.tab;
    $$('.tab').forEach(b => { b.classList.toggle('on', b.dataset.tab === tab); b.setAttribute('aria-selected', b.dataset.tab === tab); });
    S.tab = tab; moveIndicator();
    const from = $(`.view[data-view="${prev}"]`), to = $(`.view[data-view="${tab}"]`);
    const back = TABS.indexOf(tab) < TABS.indexOf(prev);
    if (from !== to && !(opts && opts.instant)) {
      from.classList.remove('active', 'enter', 'from-left');
      from.classList.add('leave'); if (back) from.classList.add('to-right');
      setTimeout(() => from.classList.remove('leave', 'to-right'), 330);
      to.classList.remove('leave', 'to-right');
      to.classList.add('active', 'enter'); to.classList.toggle('from-left', back);
      setTimeout(() => to.classList.remove('enter', 'from-left'), 650);
    } else {
      $$('.view').forEach(v => v.classList.toggle('active', v === to));
    }
    if (prev === 'player' && tab !== 'player' && S.player && S.player.pause) { try { S.player.pause(); } catch (e) { /* ignore */ } }
    if (tab === 'library') renderLibrary();
    if (tab === 'player' && !S.current) renderPlayerEmpty();
    if (tab === 'player' && S.player && S.player.focus) setTimeout(() => S.player && S.player.focus(), 60);
    updateJobPill();
  }
  $('#tabs').addEventListener('click', e => { const b = e.target.closest('.tab'); if (b) setTab(b.dataset.tab); });
  addEventListener('resize', moveIndicator);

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
  src.addEventListener('input', () => { clearTimeout(srcTimer); srcTimer = setTimeout(detectSource, 220); });
  src.addEventListener('paste', () => setTimeout(detectSource, 0));

  function thumbHTML(kind, id) {
    if (kind === 'yt') return `${icon('youtube')}<img alt="" src="https://i.ytimg.com/vi/${id}/maxresdefault.jpg" onerror="if(!this.dataset.f){this.dataset.f=1;this.src='https://i.ytimg.com/vi/${id}/hqdefault.jpg'}else{this.remove()}">`;
    if (kind && KIND_ICON[kind]) return icon(KIND_ICON[kind]);
    return icon(kind === 'file' ? 'film' : 'link');
  }
  async function detectSource() {
    const v = src.value.trim(), seq = ++srcSeq;
    const card = $('#source-card'), id = ytId(v);
    cmd.classList.toggle('has-source', !!v);
    cmd.classList.toggle('is-yt', !!id);
    const fk = !id && v && isVideoPath(v) ? (fileKind(v) || 'video') : null;
    cmd.classList.toggle('is-file', !!fk);
    $('#command-icon').innerHTML = icon(id ? 'youtube' : fk ? (KIND_ICON[fk] || 'film') : 'link');
    $('#convert-compose').classList.toggle('compact', !!v);
    if (S.moreFor !== v) { S.more = []; S.moreFor = null; }
    const sheet = SHEET_KINDS.includes(fk);
    $('#rec-card').hidden = !sheet;
    $('#tune').classList.toggle('sheet-src', sheet);
    $('#opt-title').placeholder = 'From the ' + (sheet ? 'file' : 'video');
    if (!v) { card.hidden = true; S.source = { kind: null }; return; }
    if (id) {
      if (S.source.id === id) return;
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
        $('#source-thumb').innerHTML = `${icon(KIND_ICON[fk] || 'film')}<img alt="" class="${SHEET_KINDS.includes(fk) ? 'page' : ''}" src="${fi.thumb}">`;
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
    const card = $('#source-card');
    $('#source-thumb').innerHTML = thumbHTML(kind, id);
    const k = $('#source-kind');
    k.className = 'source-kind' + (kind === 'yt' ? '' : ' file') + (SHEET_KINDS.includes(kind) ? ' sheet' : '');
    k.innerHTML = icon(kind === 'yt' ? 'youtube' : KIND_ICON[kind] || (kind === 'file' ? 'film' : 'link')) + esc(label);
    $('#source-title').innerHTML = title ? esc(title) : '<span class="skeleton"></span>';
    $('#source-sub').innerHTML = title ? '' : '<span class="skeleton" style="width:30%"></span>';
    if (card.hidden) { card.hidden = false; card.style.animation = 'none'; void card.offsetWidth; card.style.animation = ''; }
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
  $('#browse-video').onclick = async () => {
    const r = backend && backend.pick_source ? await api('pick_source') : await api('pick_video');
    if (r) setSourceFiles(Array.isArray(r) ? r : [r]);
  };
  // the performance to follow (sheet-music sources): its timing, dynamics and pedal
  const recIn = $('#opt-recording');
  let recTimer = 0, recSeq = 0;
  async function recInfo() {
    const v = recIn.value.trim(), seq = ++recSeq, note = $('#rec-note'), yid = ytId(v);
    $('#rec-card').classList.toggle('has-rec', !!v);
    if (!v) { note.textContent = 'Optional. With one, the MIDI plays with its timing, dynamics and pedal; without one, at the score\u2019s tempo.'; return; }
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
  recIn.addEventListener('input', () => { clearTimeout(recTimer); recTimer = setTimeout(recInfo, 250); });
  recIn.addEventListener('paste', () => setTimeout(recInfo, 0));
  $('#pick-recording').onclick = async () => { const p = await api('pick_recording'); if (p) { recIn.value = p; recInfo(); } };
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
  $('#opt-guitar').addEventListener('change', () => store.set('guitar', $('#opt-guitar').checked));
  $('#opt-out').addEventListener('change', () => store.set('out', $('#opt-out').value.trim()));
  $('#pick-out').onclick = async () => { const p = await api('pick_folder', $('#opt-out').value); if (p) { $('#opt-out').value = p; store.set('out', p); } };
  function tuneSummary() {
    const c = [];
    const k = $('#opt-key').value; if (k) c.push('Key ' + k.replace('b', '\u266D').replace('#', '\u266F'));
    if ($('#opt-time').value) c.push($('#opt-time').value);
    if ($('#opt-bpm').value) c.push($('#opt-bpm').value + ' BPM');
    if (+swing.value > 0.5) c.push('Swing ' + (+swing.value).toFixed(2));
    const st = $('#opt-start').value.trim(), en = $('#opt-end').value.trim();
    if (st || en) c.push((st || '0:00') + ' \u2192 ' + (en || 'end'));
    if (!$('#opt-align').checked) c.push('No audio alignment');
    if (!$('#opt-guitar').checked) c.push('No guitar tab');
    $('#tune-summary').innerHTML = (c.length ? c : ['Everything automatic']).map((x, i) =>
      `<span class="chip ${c.length ? 'accent' : ''}" style="animation-delay:${i * 40}ms">${esc(x)}</span>`).join('');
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
    const btn = $('#convert-btn'); btn.disabled = true;
    S.alignOff = S.alignOff || {};
    const r = await api('start_convert', opts);
    btn.disabled = false;
    if (!r || !r.ok) { shake(); toast((r && r.error) || 'Could not start.', 'bad'); return; }
    if (r.queued) {   // a song is converting: this one waits in line
      const q = r.queue[r.queue.length - 1];
      toast(`Queued: ${q.title}` + (r.queued > 1 ? ` (${r.queued} waiting)` : ' — starts after this one'), 'good');
      src.value = ''; recIn.value = ''; detectSource(); recInfo(); renderQueue(r.queue); showRun();
      return;
    }
    S.runThumb = S.source.kind === 'yt' ? S.source.id : null;
    S.runSheet = sheet;
    if (opts.align === false) S.alignOff[r.job.id] = true;   // unaligned on purpose: no warning
    beginJob(r.job);
  });
  function shake() { cmd.classList.remove('shake'); void cmd.offsetWidth; cmd.classList.add('shake'); }

  /* ---------------------------------------------------------- job / run */
  const STAGES = [
    { k: 'download', label: 'Download', icon: 'download', w: 8 },
    { k: 'frames', label: 'Frames', icon: 'frames', w: 14 },
    { k: 'omr', label: 'Read score', icon: 'eye', w: 30 },
    { k: 'transcribe', label: 'Listen', icon: 'wave', w: 20 },
    { k: 'align', label: 'Align', icon: 'target', w: 18 },
    { k: 'write', label: 'Write', icon: 'write', w: 10 },
    { k: 'done', label: 'Done', icon: 'flag', w: 0 }
  ];
  $('#timeline').innerHTML = STAGES.map((s, i) => `<li class="stage" data-stage="${s.k}" style="animation-delay:${i * 60}ms">
    <div class="node"><svg class="ring" viewBox="0 0 78 78"><circle class="ring-bg" cx="39" cy="39" r="36"/><circle class="ring-fg" cx="39" cy="39" r="36" pathLength="100"/></svg>
    ${icon(s.icon, 'ico')}${icon('check', 'tick')}</div>
    <span class="stage-label">${s.label}</span><span class="stage-val"></span></li>`).join('');

  function overallPct(job) {
    let tot = 0, got = 0;
    for (const s of STAGES) {
      if (!s.w || isSkipped(job, s.k)) continue;
      tot += s.w; got += s.w * Math.min(1, job.stages[s.k] || 0);
    }
    return job.state === 'done' ? 100 : tot ? Math.min(99, got / tot * 100) : 0;
  }
  const isSkipped = (job, k) => job.state === 'done' && (job.stages[k] || 0) === 0 && k !== 'done';

  function beginJob(job, opts) {
    S.job = job; S.jobCursor = 0; S.prevJobState = 'running'; S.ended = null; S.queueNext = null;
    $('#busy-note').hidden = true; refreshQueue();
    $('#log').innerHTML = ''; $('#console').open = false;
    $('#convert-compose').hidden = true;
    const run = $('#convert-run'); run.hidden = false; run.classList.remove('finished', 'failed');
    run.style.animation = 'none'; void run.offsetWidth; run.style.animation = '';
    $('#done-card').hidden = true; $('#error-card').hidden = true; $('#cancel-btn').hidden = false; $('#cancel-btn').disabled = false;
    $('#cancel-btn').innerHTML = icon('stop') + 'Cancel';
    const rs = job.kind !== 'convert' && S.songs.find(x => x.id === job.song_id);
    $('#run-thumb').innerHTML = S.runThumb ? thumbHTML('yt', S.runThumb)
      : (rs && rs.thumb_url) || job._thumb ? `<img class="sheet-inv" alt="" src="${esc((rs && rs.thumb_url) || job._thumb)}">` : icon(job.kind === 'realign' ? 'target' : 'film');
    $$('.stage').forEach(li => { li.className = 'stage'; li.style.setProperty('--fill', 0); });
    const sheetRun = job.kind === 'convert' && S.runSheet;   // sheet music: no video frames to read
    $('.stage[data-stage="download"] .stage-label').textContent = sheetRun ? 'Load' : 'Download';
    $('.stage[data-stage="frames"] .stage-label').textContent = sheetRun ? 'Pages' : 'Frames';
    if (S.tab !== 'convert' && job.kind !== 'realign' && !(opts && opts.stay)) setTab('convert');   // a queued start never pulls you off another tab
    renderJob(job);
    startPolling();
  }
  function startPolling() {
    clearInterval(S.pollTimer);
    S.pollTimer = setInterval(async () => {
      const j = await (backend && backend.poll_job ? backend.poll_job(S.jobCursor, S.job && S.job.id) : null);
      if (!j) return;
      if (S.ended === j.id) {   // finished and shown: follow the queue to the next song
        if (j.latest && j.latest !== j.id) {
          if (Date.now() < (S.nextAt || 0)) return;   // let the result show first
          const nj = await backend.poll_job(0);
          if (nj && nj.id !== j.id && nj.state === 'running') {
            S.runThumb = ytId(S.queueNext && S.queueNext.source || '');
            toast('Next up: ' + nj.title, '');
            beginJob(nj, { stay: true });
          }
        } else if (!S.queueNext) clearInterval(S.pollTimer);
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
    }, 180);
  }
  function appendLogs(lines) {
    if (!lines.length) return;
    const pre = $('#log'), atBottom = pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40;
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
    if (atBottom) pre.scrollTop = pre.scrollHeight;
    $('#log-count').textContent = pre.childElementCount + ' lines';
  }
  function renderJob(j) {
    const run = $('#convert-run'), pct = overallPct(j);
    const stateEl = $('#run-state');
    const label = { running: { realign: 'Re-aligning', reconvert: 'Re-converting' }[j.kind] || 'Converting', done: 'Finished', error: 'Failed', cancelled: 'Cancelled' }[j.state] || j.state;
    stateEl.className = 'run-state ' + j.state;
    stateEl.innerHTML = `<span class="pulse-dot"></span>${label}`;
    $('#run-name').textContent = j.title || 'New song';
    $('#run-elapsed').textContent = fmtDur(j.elapsed || 0);
    const p = pct / 100;
    $('#run-eta').textContent = j.state !== 'running' ? (j.state === 'done' ? 'all stages complete' : 'stopped')
      : p > 0.06 ? 'about ' + fmtDur(Math.max(1, (j.elapsed || 0) * (1 - p) / p)) + ' left' : 'estimating\u2026';
    FX.countTo($('#overall-pct'), pct);
    $('#overall-fill').style.width = pct + '%';
    $('#overall-detail').textContent = j.state === 'error' ? (j.error || 'Something went wrong') : (j.detail || stageLabel(j.stage) + '\u2026');
    run.classList.toggle('finished', j.state === 'done');
    run.classList.toggle('failed', j.state === 'error' || j.state === 'cancelled');
    const curIdx = STAGES.findIndex(s => s.k === j.stage);
    STAGES.forEach((s, i) => {
      const li = $(`.stage[data-stage="${s.k}"]`), f = Math.min(1, j.stages[s.k] || 0);
      const done = f >= 1 || (j.state === 'done') || (i < curIdx && f > 0);
      const skipped = !done && i < curIdx && f === 0 || isSkipped(j, s.k);
      const active = j.state === 'running' && i === curIdx && !done;
      const failed = (j.state === 'error' || j.state === 'cancelled') && i === curIdx;
      li.classList.toggle('done', done && !skipped);
      li.classList.toggle('active', active);
      li.classList.toggle('failed', failed);
      li.classList.toggle('skipped', skipped);
      li.style.setProperty('--fill', done || skipped ? 1 : 0);
      $('.ring-fg', li).style.strokeDashoffset = 100 - (active ? f * 100 : 0);
      $('.stage-val', li).textContent = skipped ? 'Skipped' : done ? 'Done' : active ? Math.round(f * 100) + '%' : failed ? 'Stopped' : '';
    });
    updateJobPill();
  }
  const stageLabel = k => (STAGES.find(s => s.k === k) || { label: 'Working' }).label;

  async function onJobEnd(j) {
    $('#cancel-btn').hidden = true;
    if (j.state === 'done') {
      if (j.kind !== 'realign') {
        $('#done-card').hidden = false;
        const s = j.result || {};
        $('#done-title').textContent = j.kind === 'reconvert' ? 'Re-converted' : 'Your MIDI is ready';
        $('#done-sub').textContent = (s.title || j.title) + ' is in your library.' + (s.aligned === false && !(S.alignOff && S.alignOff[j.id])
          ? ' It could not be aligned to the audio (no usable audio track), so its timing is the sheet’s even grid.' : '');
        $('#done-stats').innerHTML = songChips(s, true);
        S.doneSong = s;
      } else {
        toast('Re-aligned: ' + (j.title || 'song'), 'good');
        backToCompose();   // a re-align has no done card: don't leave Convert on a dead end
      }
      if (S.prevJobState === 'running') FX.confetti();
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
  $('#cancel-btn').onclick = async () => { const b = $('#cancel-btn'); b.disabled = true; b.innerHTML = '<span class="spinner" style="width:16px;height:16px;border-width:2px"></span>Cancelling'; await api('cancel_job'); };
  const backToCompose = () => {
    $('#convert-run').hidden = true; const c = $('#convert-compose'); c.hidden = false; c.style.animation = 'rise-blur .7s var(--s2s-ease) both';
    $('#busy-note').hidden = !(S.job && S.job.state === 'running');
  };
  function showRun() { $('#convert-compose').hidden = true; $('#busy-note').hidden = true; const r = $('#convert-run'); r.hidden = false; }
  $('#queue-add').onclick = () => { backToCompose(); setTimeout(() => src.focus(), 80); };
  $('#busy-back').onclick = showRun;
  function renderQueue(list) {
    const q = list || [], box = $('#queue');
    box.hidden = !q.length;
    $('#queue-items').innerHTML = q.map((x, i) => `<span class="queue-item" data-q="${esc(x.id)}"><i>${i + 1}</i><b title="${esc(x.source)}">${esc(x.title)}</b><button type="button" aria-label="Remove from queue">${icon('close')}</button></span>`).join('');
  }
  async function refreshQueue() { renderQueue(await api('queue') || []); }
  $('#queue-items').addEventListener('click', async e => {
    const b = e.target.closest('button'), it = e.target.closest('.queue-item');
    if (!b || !it) return;
    const r = await api('unqueue', it.dataset.q);
    if (r) { renderQueue(r.queue); toast('Removed from the queue'); }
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
  $('#done-synthesia').onclick = () => S.doneSong && act('open_midi', S.doneSong.id, 'Opening in Synthesia');
  $('#done-folder').onclick = () => S.doneSong && act('open_folder', S.doneSong.id);
  $('#log-copy').onclick = e => { e.preventDefault(); e.stopPropagation(); navigator.clipboard && navigator.clipboard.writeText($('#log').innerText).then(() => toast('Log copied', 'good')); };

  function updateJobPill() {
    const j = S.job, pill = $('#job-pill');
    const show = j && j.state === 'running' && S.tab !== 'convert';
    pill.hidden = !show;
    if (!show) return;
    const pct = overallPct(j);
    $('#job-pill-pct').textContent = Math.round(pct) + '%';
    $('#job-pill-stage').textContent = stageLabel(j.stage);
    $('.ring-fg', pill).style.strokeDashoffset = 100 - pct;
  }
  $('#job-pill').onclick = () => setTab('convert');

  /* ============================================================ LIBRARY */
  async function refreshLibrary(flashId) {
    const list = await api('list_songs');
    if (list) setSongs(list, flashId);
  }
  function setSongs(list, flashId) {
    const before = S.songs.length;
    S.songs = list;
    const c = $('#lib-count');
    c.textContent = list.length;
    if (list.length > before && before) { c.classList.add('bump'); setTimeout(() => c.classList.remove('bump'), 500); }
    S.flash = flashId || null;
    if (S.tab === 'library') renderLibrary();
    if (S.current) { const cur = list.find(s => s.id === S.current.id); if (cur) S.current = cur; }
  }
  function songChips(s, big) {
    const c = [];
    const d = fmtDur(s.duration); if (d) c.push(`<span class="chip">${icon('clock')}${d}</span>`);
    if (s.bpm) c.push(`<span class="chip">${icon('metronome')}${Math.round(s.bpm)} BPM</span>`);
    const k = keyName(s.key_fifths); if (k) c.push(`<span class="chip">${icon('music')}${k}</span>`);
    if (s.time) c.push(`<span class="chip">${s.time[0]}/${s.time[1]}</span>`);
    if (big && s.notes) c.push(`<span class="chip">${s.notes.toLocaleString()} notes</span>`);
    const q = quality(s);
    if (big && s.aligned) c.push(`<span class="chip good">${icon('target')}Aligned${q != null ? ' ' + Math.round(q * 100) + '%' : ''}</span>`);
    const SRC = { pdf: 'PDF', image: s.pages > 1 ? s.pages + ' pages' : 'Image', musicxml: 'MusicXML', midi: 'MIDI' };
    if (big && SRC[s.source_kind]) c.push(`<span class="chip">${icon(KIND_ICON[s.source_kind] || 'score')}${SRC[s.source_kind]}${s.source_kind === 'pdf' && s.pages ? ' · ' + s.pages + ' p.' : ''}</span>`);
    if (big && s.recording) c.push(`<span class="chip">${icon('wave')}Recording</span>`);
    return c.join('');
  }
  function filtered() {
    const q = S.q.toLowerCase();
    let l = S.songs.filter(s => (S.filter === 'all' || (S.filter === 'aligned' && s.aligned) || (S.filter === 'attention' && s.missing)) &&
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
  function renderLibrary() {
    const grid = $('#lib-grid'), list = filtered();
    const total = S.songs.reduce((a, s) => a + (s.duration || 0), 0), al = S.songs.filter(s => s.aligned).length, miss = S.songs.filter(s => s.missing).length;
    $('#lib-summary').textContent = S.songs.length ? `${S.songs.length} song${S.songs.length === 1 ? '' : 's'} \u00B7 ${fmtLong(total)} of music \u00B7 ${al} aligned${miss ? ` \u00B7 ${miss} missing` : ''}` : 'Nothing here yet';
    $('[data-filter="attention"]').textContent = 'Missing' + (miss ? ` (${miss})` : '');
    const empty = $('#lib-empty');
    empty.hidden = list.length > 0;
    if (!list.length) {
      $('#lib-empty-title').textContent = S.songs.length ? 'No matches' : 'No songs yet';
      $('#lib-empty-sub').textContent = S.songs.length ? 'Try a different search or filter.' : 'Everything you convert lands here, ready to play.';
      $('#lib-empty-go').hidden = !!S.songs.length;
    }
    grid.innerHTML = list.map((s, i) => cardHTML(s, i)).join('');
    $$('.card', grid).forEach(el => FX.tilt(el, 6));
    S.flash = null;
  }
  function cardHTML(s, i) {
    const q = quality(s);
    const img = s.thumb_url ? `<img class="sheet" alt="" loading="lazy" src="${esc(s.thumb_url)}" onerror="this.remove()">`
      : s.youtube_id ? `<img class="photo" alt="" loading="lazy" src="https://i.ytimg.com/vi/${s.youtube_id}/hqdefault.jpg" onerror="this.remove()">` : '';
    const badges = [];
    if (s.missing) badges.push(`<span class="badge missing">${icon('unlink')}Missing</span>`);
    else if (s.isNew || S.flash === s.id) badges.push(`<span class="badge new">${icon('sparkles')}New</span>`);
    if (s.aligned && !s.missing) badges.push(`<span class="badge aligned" title="Onset match within 50 ms">${icon('target')}Aligned${q != null ? ` ${Math.round(q * 100)}% <span class="q"><i style="width:${Math.round(q * 100)}%"></i></span>` : ''}</span>`);
    const actions = s.missing
      ? `<button class="act primary" data-a="relink">${icon('relink')}Relink\u2026</button><button class="act" data-a="remove">${icon('remove')}Remove</button>`
      : `<button class="act primary" data-a="play">${icon('play')}Play</button><button class="act" data-a="synthesia" title="Open synthesia.mid in its default app">${icon('keys')}Synthesia</button><button class="act" data-a="folder" title="Open folder">${icon('folder')}Folder</button>`;
    return `<article class="card${s.missing ? ' missing' : ''}${S.flash === s.id ? ' flash' : ''}" data-id="${esc(s.id)}" style="--i:${Math.min(i, 14)}" tabindex="0">
      <div class="thumb">${img}<div class="tint"></div><div class="fade"></div>
        <div class="badges">${badges.join('')}</div>
        <button class="more-btn" data-a="more" title="More">${icon('more')}</button>
        ${s.missing ? '' : `<button class="play-fab" data-a="play" title="Play">${icon('play')}</button>`}
      </div>
      <div class="card-body">
        <h3 class="card-title" title="${esc(s.title)}">${esc(s.title)}</h3>
        <p class="card-sub">${esc(s.missing ? 'Folder not found' : relDate(s.created || s.added))}${s.measures && !s.missing ? `<span class="dotsep"></span>${s.measures} bars` : ''}</p>
        <div class="chips">${songChips(s)}</div>
        <div class="card-actions">${actions}</div>
      </div></article>`;
  }
  $('#lib-grid').addEventListener('click', e => {
    const card = e.target.closest('.card'); if (!card) return;
    const s = S.songs.find(x => x.id === card.dataset.id); if (!s) return;
    const b = e.target.closest('[data-a]'), a = b ? b.dataset.a : (s.missing ? null : 'play');
    if (!a) return;
    e.stopPropagation();
    ({
      play: () => openSong(s.id),
      synthesia: () => act('open_midi', s.id, 'Opening in Synthesia'),
      folder: () => act('open_folder', s.id),
      relink: () => relink(s),
      remove: () => removeSong(s),
      more: () => openMenu(b, songMenu(s))
    })[a]();
  });
  $('#lib-grid').addEventListener('keydown', e => { if (e.key === 'Enter' && e.target.classList.contains('card')) e.target.click(); });
  function songMenu(s) {
    const has = k => s.files && s.files[k];
    if (s.missing) return [
      { icon: 'relink', label: 'Relink folder\u2026', run: () => relink(s) },
      { icon: 'remove', label: 'Remove from library', run: () => removeSong(s) }];
    return [
      { icon: 'play', label: 'Play in app', run: () => openSong(s.id) },
      { icon: 'keys', label: 'Open in Synthesia', hint: '.mid', run: () => act('open_midi', s.id, 'Opening in Synthesia') },
      { icon: 'score', label: 'Open score', hint: 'MusicXML', disabled: !has('score'), run: () => act('open_score', s.id) },
      { icon: 'external', label: 'Open standalone player', disabled: !has('player'), run: () => act('open_player_html', s.id) },
      { icon: 'folder', label: 'Open folder', run: () => act('open_folder', s.id) },
      { icon: 'target', label: 'Re-align to audio', hint: s.can_realign ? '' : 'needs audio', disabled: !s.can_realign, run: () => realign(s) },
      { icon: 'refresh', label: 'Re-convert from video…', hint: s.can_reconvert ? '' : 'no source', disabled: !s.can_reconvert, run: () => reconvert(s) },
      '-',
      { icon: 'remove', label: 'Remove from library', run: () => removeSong(s) },
      { icon: 'trash', label: 'Move to Recycle Bin\u2026', danger: true, run: () => trashSong(s) }];
  }
  async function act(name, id, msg) {
    const r = await api(name, id);
    if (r && r.ok === false) toast(r.error || 'Could not open that.', 'bad');
    else if (msg) toast(msg);
  }
  function animateOut(id) {
    const el = $(`.card[data-id="${CSS.escape(id)}"]`);
    if (el) el.classList.add('leaving');
    return new Promise(r => setTimeout(r, el ? 420 : 0));
  }
  async function removeSong(s) {
    await animateOut(s.id);
    const r = await api('remove_song', s.id);
    if (!r || !r.ok) return toast('Could not remove it.', 'bad');
    if (S.current && S.current.id === s.id) closeSong();
    await refreshLibrary();
    toast('Removed from library (files kept)', '', s.missing ? null : { label: 'Undo', run: async () => { const x = await api('add_folder', s.path); if (x && x.ok) refreshLibrary(x.song.id); } });
  }
  async function trashSong(s) {
    const ok = await confirmModal({ title: `Move \u201C${s.title}\u201D to the Recycle Bin?`, body: 'The whole song folder \u2014 MIDI, score, tab, audio and work files \u2014 goes to the Recycle Bin. You can restore it from there.', path: s.path, ok: 'Move to Recycle Bin', danger: true });
    if (!ok) return;
    const r = await api('trash_song', s.id);
    if (!r || !r.ok) return toast((r && r.error) || 'Could not move it to the Recycle Bin.', 'bad');
    await animateOut(s.id);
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
    if (!confirmed && !await confirmModal({ title: `Re-convert “${s.title}”?`, body: 'Reads the sheet music from the video again with the latest Sheet2Synth and re-aligns it to the audio. This takes a few minutes. When the new version is ready it replaces this one, and the current version goes to the Recycle Bin.', path: s.path, ok: 'Re-convert', iconName: 'refresh' })) return;
    if (S.current && S.current.id === s.id) closeSong();   // release its files before the swap
    const r = await api('start_reconvert', s.id);
    if (!r || !r.ok) return toast((r && r.error) || 'Could not re-convert.', 'bad');
    S.runThumb = s.youtube_id || null; beginJob(r.job);
  }
  async function realign(s) {
    const r = await api('start_realign', s.id);
    if (!r || !r.ok) return toast((r && r.error) || 'Could not re-align.', 'bad');
    S.runThumb = null; beginJob(r.job);
    toast('Re-aligning \u201C' + s.title + '\u201D', '');
  }
  $('#lib-search').addEventListener('input', e => { S.q = e.target.value.trim(); renderLibrary(); });
  $('#lib-filter').addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; S.filter = b.dataset.filter; $$('#lib-filter button').forEach(x => x.classList.toggle('on', x === b)); renderLibrary(); });
  $('#lib-sort').value = S.sort;
  $('#lib-sort').addEventListener('change', e => { S.sort = e.target.value; store.set('sort', S.sort); renderLibrary(); });
  $('#lib-rescan').onclick = async e => { const b = e.currentTarget; b.classList.remove('spin'); void b.offsetWidth; b.classList.add('spin'); const l = await api('rescan'); if (l) { setSongs(l); renderLibrary(); toast('Library up to date', 'good'); } };
  $('#lib-add').onclick = async () => { const r = await api('add_folder'); if (r && r.ok) { await refreshLibrary(r.song.id); toast('Added to library', 'good'); } else if (r && r.error) toast(r.error, 'bad'); };
  $('#lib-empty-go').onclick = () => { setTab('convert'); setTimeout(() => src.focus(), 300); };

  /* ============================================================= PLAYER */
  let playerLib = null, rainFx = null;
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
  function showPlaceholder(title, sub, actionsHTML, extra) {
    const ph = $('#player-placeholder');
    $('#ph-title').textContent = title; $('#ph-sub').textContent = sub;
    $('#ph-actions').innerHTML = actionsHTML || '';
    const old = $('.ph-recent', ph); if (old) old.remove();
    if (extra) $('#ph-actions').insertAdjacentHTML('beforebegin', extra);
    ph.hidden = false;
    const card = $('.ph-card', ph); card.style.animation = 'none'; void card.offsetWidth; card.style.animation = '';
    if (!rainFx) rainFx = FX.rain($('#rain'));
  }
  function hidePlaceholder() { $('#player-placeholder').hidden = true; if (rainFx) { rainFx.stop(); rainFx = null; } }
  function renderPlayerEmpty() {
    $('#player-bar').hidden = true;
    const recent = S.songs.filter(s => !s.missing).slice().sort((a, b) => (b.created || '').localeCompare(a.created || '')).slice(0, 4);
    showPlaceholder('Pick a song to play', recent.length ? 'Recently transcribed:' : 'Convert a video and it plays right here, falling notes and all.',
      `<button class="btn primary" data-ph="library">${icon('library')}Open library</button>`,
      recent.length ? `<div class="ph-recent">${recent.map(s => `<button data-ph-song="${esc(s.id)}"><span class="mini">${s.thumb_url ? `<img alt="" src="${esc(s.thumb_url)}">` : ''}</span><b>${esc(s.title)}</b><small>${fmtDur(s.duration) || ''}</small>${icon('play')}</button>`).join('')}</div>` : '');
  }
  $('#player-placeholder').addEventListener('click', e => {
    const b = e.target.closest('[data-ph], [data-ph-song]'); if (!b) return;
    if (b.dataset.phSong) return openSong(b.dataset.phSong);
    const a = b.dataset.ph, id = S.current && S.current.id;
    if (a === 'library') setTab('library');
    if (a === 'synthesia') act('open_midi', id, 'Opening in Synthesia');
    if (a === 'standalone') act('open_player_html', id);
    if (a === 'folder') act('open_folder', id);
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
    $('#player-bar').hidden = false;
    $('#player-name').textContent = s.title;
    $('#player-chips').innerHTML = songChips(s).replace('class="chip"', 'class="chip"');
    if (s.aligned) $('#player-chips').insertAdjacentHTML('beforeend', `<span class="chip good">${icon('target')}Aligned</span>`);
    $('#player-score').hidden = !(s.files && s.files.score);
    if (S.tab !== 'player') setTab('player');
    const host = $('#player-host');
    host.innerHTML = '<div class="player-loading"><div class="spinner"></div></div>';
    hidePlaceholder();
    const ok = await loadPlayerLib();
    if (S.current !== s) return;
    const fallbackActs = `<button class="btn primary" data-ph="synthesia">${icon('keys')}Open in Synthesia</button>` +
      (s.files && s.files.player ? `<button class="btn ghost" data-ph="standalone">${icon('external')}Standalone player</button>` : '') +
      `<button class="btn ghost" data-ph="folder">${icon('folder')}Folder</button>`;
    if (!ok) {
      host.innerHTML = '';
      return showPlaceholder('In-app player not installed yet', 'The player component (sheet2synth/web/player) is missing, so this song can\u2019t play here. Open it in Synthesia or the standalone player instead.', fallbackActs);
    }
    try {
      let midi;
      if (MOCK || !s.midi_url) midi = window.MockApi.demo_midi(s.id);
      else {
        const r = await fetch(s.midi_url); if (!r.ok) throw new Error('MIDI not found (' + r.status + ')');
        midi = await r.arrayBuffer();
      }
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
      showPlaceholder('The player hit a snag', String(e && e.message || e), `<button class="btn primary" data-ph="retry">${icon('refresh')}Try again</button>` + fallbackActs);
    }
  }
  $('#player-back').onclick = () => setTab('library');
  $('#player-synthesia').onclick = () => S.current && act('open_midi', S.current.id, 'Opening in Synthesia');
  $('#player-score').onclick = () => S.current && act('open_score', S.current.id);
  $('#player-folder').onclick = () => S.current && act('open_folder', S.current.id);

  /* ======================================================== VIDEO EXPORT */
  // Renders the falling notes frame by frame with the player's own renderer and
  // encoder (S2SPlayer.exportVideo); the backend muxes the MP4 into <song>/videos.
  const RES = { '720p': [1280, 720], '1080p': [1920, 1080], '1440p': [2560, 1440], '4K': [3840, 2160] };
  const EX = { running: null };
  function exportPrefs(s) {
    const p = Object.assign({ res: '1080p', shape: 'wide', fps: 60, audio: 'piano', titleCard: true, progress: false,
      watermark: '', subtitle: '' }, store.get('export', {}));
    const v = S.player && S.player.getView ? S.player.getView() : {};
    p.theme = p.themeLock && p.theme ? p.theme : (v.theme || p.theme || 'aurora');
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
    if (MOCK) return toast('Video export runs in the desktop app.', '');
    if (!window.S2SPlayer.exportVideo || typeof VideoEncoder === 'undefined') return toast('Video export needs the desktop app (WebView2).', 'bad');
    if (EX.running) return toast('A video is already being exported.', 'bad');
    if (S.player.pause) S.player.pause();
    const P = exportPrefs(s);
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
            <div class="ex-stat"><b id="ex-stage">Preparing…</b><span id="ex-eta"></span></div>
          </div>
          <div class="ex-done" id="ex-done" hidden></div>
        </div>
        <div class="ex-form" id="ex-form">
          <div class="field"><span>Resolution</span><div class="seg ex-seg" data-k="res">${Object.keys(RES).map(k => `<button data-v="${k}">${k}</button>`).join('')}</div></div>
          <div class="field"><span>Format</span><div class="seg ex-seg" data-k="shape"><button data-v="wide">16:9 Landscape</button><button data-v="tall">9:16 Shorts</button></div></div>
          <div class="field"><span>Keyboard</span><div class="seg ex-seg" data-k="range"><button data-v="full">88 keys</button><button data-v="fit">Fit the song</button></div></div>
          <div class="field"><span>Frame rate</span><div class="seg ex-seg" data-k="fps"><button data-v="30">30 fps</button><button data-v="60">60 fps</button></div></div>
          <div class="field"><span>Design</span><select data-k="theme">${themes.map(t => `<option value="${esc(t.id)}">${esc(t.name)}</option>`).join('')}</select></div>
          <div class="field"><span>Sound</span><div class="seg ex-seg" data-k="audio"><button data-v="piano">Piano</button><button data-v="original" ${s.aligned && s.audio_url ? '' : 'disabled title="Only for songs aligned to a recording"'}>Original</button><button data-v="none">None</button></div>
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
      <div class="m-actions"><span class="ex-size" id="ex-size"></span><button class="btn ghost" data-x="close">Cancel</button><button class="btn primary" data-x="go">${icon('download')}Export</button></div>
    </div>`;
    root.hidden = false; root.classList.remove('closing');
    const M = $('.export-modal', root), form = $('#ex-form', M), cv = $('#ex-canvas', M);
    const prev = { r: null, song: null, t: 0 };

    function sync() {
      $$('.ex-seg', form).forEach(g => $$('button', g).forEach(b => b.classList.toggle('on', String(P[g.dataset.k]) === b.dataset.v)));
      $('select[data-k="theme"]', form).value = P.theme;
      $$('input[data-k]', form).forEach(i => { if (i.type === 'checkbox') i.checked = !!P[i.dataset.k]; else if (document.activeElement !== i) i.value = P[i.dataset.k] || ''; });
      const [w, h] = exportDims(P);
      $('#ex-badge', M).textContent = `${w}×${h} · ${P.fps} fps`;
      $('#ex-audio-note', M).textContent = P.audio === 'piano' ? 'Rendered with the player’s piano: exactly what Play sounds like.'
        : P.audio === 'original' ? 'The recording, lined up with the notes.' : 'Silent video.';
      const mb = (w * h * P.fps * 0.13 / 8 / 1e6) * ((+s.duration || 180) + 5) * 0.7;
      $('#ex-size', M).textContent = '≈ ' + (mb > 1000 ? (mb / 1000).toFixed(1) + ' GB' : Math.round(mb) + ' MB');
      drawPreview();
    }
    function drawPreview() {
      if (EX.running) return;
      const [w, h] = exportDims(P), box = cv.parentNode.getBoundingClientRect();
      const scale = Math.min(box.width / w, box.height / h), cw = Math.round(w * scale), ch = Math.round(h * scale);
      cv.style.width = cw + 'px'; cv.style.height = ch + 'px';
      const song = S.player.song;
      if (!prev.r) {
        prev.r = new window.S2SPlayer.core.Renderer(cv, song, {});
        const ns = song.notes; prev.t = ns.length ? ns[Math.floor(ns.length * 0.3)].start + 0.4 : 1;
      }
      const v = P.view || {}, base = w >= h ? 1920 : 1080;
      prev.r.set({ theme: P.theme, fall: v.fall, labels: v.labels, range: P.range, particles: false, bars: v.bars !== false,
        pedal: false, title: P.title, subtitle: P.subtitle, titleCard: P.titleCard, progress: P.progress, watermark: P.watermark });
      prev.r.setSize(base, base * h / w, cw * (devicePixelRatio || 1) / base);
      prev.r.draw(prev.t, 0, { videoTime: P.titleCard ? 2.0 : 10, spawn: false });
    }
    form.addEventListener('click', e => {
      const b = e.target.closest('.ex-seg button'); if (!b || EX.running) return;
      const k = b.parentNode.dataset.k; P[k] = k === 'fps' ? +b.dataset.v : b.dataset.v;
      if (k === 'shape') P.range = P.shape === 'tall' ? 'fit' : ((P.view && P.view.range) || 'full');   // Shorts: wide enough notes
      sync();
    });
    form.addEventListener('input', e => {
      const i = e.target.closest('[data-k]'); if (!i || EX.running) return;
      P[i.dataset.k] = i.type === 'checkbox' ? i.checked : i.value;
      if (i.dataset.k === 'theme') P.themeLock = true;
      sync();
    });
    const save = () => store.set('export', { res: P.res, shape: P.shape, fps: P.fps, audio: P.audio, titleCard: P.titleCard,
      progress: P.progress, watermark: P.watermark, subtitle: P.subtitle, theme: P.theme, themeLock: !!P.themeLock });
    const close = () => {
      if (EX.running) return;
      save();
      root.classList.add('closing'); setTimeout(() => { root.hidden = true; root.innerHTML = ''; }, 240); S.modal = null;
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
    requestAnimationFrame(sync);

    async function run() {
      save();
      const [w, h] = exportDims(P), goBtn = $('[data-x="go"]', M), closeBtn = $('[data-x="close"]', M);
      const signal = { aborted: false };
      let eid = null, url = null;
      EX.running = { cancel() { signal.aborted = true; $('#ex-stage', M).textContent = 'Cancelling…'; } };
      EX.path = null;
      M.classList.add('running'); goBtn.disabled = true; closeBtn.textContent = 'Cancel export';
      $('#ex-run', M).hidden = false; $('#ex-done', M).hidden = true;
      const fill = $('#ex-fill', M), stage = $('#ex-stage', M), eta = $('#ex-eta', M);
      const pctx = cv.getContext('2d');
      const setP = (f, text) => { fill.style.width = (Math.max(0, Math.min(1, f)) * 100).toFixed(1) + '%'; if (text) stage.textContent = text; };
      const t0 = performance.now();
      try {
        let bank = S.player.engine && S.player.engine.bank;
        if (!bank && P.audio === 'piano') {
          setP(0, 'Loading the piano…');
          bank = await window.S2SPlayer.core.loadBank({ samplesBaseUrl: new URL('../../web/player/piano/', location.href).href });
        }
        const r = await fetch(s.midi_url); if (!r.ok) throw new Error('MIDI not found (' + r.status + ')');
        const midi = await r.arrayBuffer();
        const sink = {
          begin: async info => {
            const b = await api('export_begin', s.id, { width: info.width, height: info.height, fps: info.fps, frames: info.frames,
              preroll: info.preroll, codec: info.codec, description: u8b64(info.description), title: P.title || s.title,
              design: (themes.find(t => t.id === P.theme) || {}).name || P.theme });
            if (!b || !b.ok) throw new Error((b && b.error) || 'could not start the export');
            eid = b.id; url = b.url; EX.path = b.path;
          },
          audio: (pcm, sr) => postBytes(url + 'audio?sr=' + sr, pcm),
          video: bytes => postBytes(url + 'video', bytes),
        };
        const res = await window.S2SPlayer.exportVideo({
          midi, firstBar: s.first_bar != null ? s.first_bar : (s.aligned ? 0 : 1),
          width: w, height: h, fps: P.fps, view: Object.assign({}, P.view, { theme: P.theme, range: P.range }),
          title: P.title, subtitle: P.subtitle, titleCard: P.titleCard, progress: P.progress, watermark: P.watermark,
          audio: P.audio === 'piano' ? 'piano' : 'none', bank, signal,
          onProgress(st, f, canvas, info) {
            if (st === 'audio') setP(f * 0.08, 'Rendering the piano…');
            else {
              setP(0.08 + f * 0.86, `Rendering video · ${Math.round(f * 100)}%`);
              if (info && info.fps > 0 && f > 0.01) {
                const left = (info.frames - info.frame) / info.fps;
                eta.textContent = `${Math.round(info.fps)} fps · ${fmtDur(left)} left`;
              }
              if (canvas) { cv.width = cv.clientWidth * (devicePixelRatio || 1); cv.height = cv.clientHeight * (devicePixelRatio || 1); pctx.drawImage(canvas, 0, 0, cv.width, cv.height); }
            }
          }
        }, sink);
        setP(0.95, 'Writing the MP4…'); eta.textContent = '';
        const fin = await api('export_finish', eid, P.audio);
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
        done.innerHTML = `<div class="ex-ok">${icon('check')}<div><b>Video saved</b><small>${res.width}×${res.height} · ${res.fps} fps · ${fmtDur(res.duration)} · ${(st.size / 1e6).toFixed(st.size > 1e8 ? 0 : 1)} MB · made in ${fmtDur(secs)}</small></div></div>
          <code>${esc(st.path)}</code>
          <div class="ex-done-actions"><button class="btn primary small" data-x="open">${icon('play')}Play video</button><button class="btn ghost small" data-x="reveal">${icon('folder')}Show in folder</button></div>`;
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
    if (e.ctrlKey && e.key.toLowerCase() === 'f') { e.preventDefault(); if (S.tab !== 'library') setTab('library'); setTimeout(() => $('#lib-search').focus(), 60); return; }
  });
  addEventListener('paste', e => {
    if (/^(INPUT|TEXTAREA)$/.test(document.activeElement.tagName)) return;
    const t = (e.clipboardData && e.clipboardData.getData('text') || '').trim();
    if (!t || !(/^https?:\/\//i.test(t) || isVideoPath(t))) return;
    e.preventDefault();
    useDropped([t]);
  });

  /* ============================================================== boot */
  window.S2S = { onNativeDrop: useDropped, setTab, openSong, state: S };

  async function boot() {
    FX.ripples(document.body);
    FX.spotlight();
    if (params.get('reduced') === '1') document.body.classList.add('reduced');
    if (params.get('shot') === '1') document.body.classList.add('shot');   // headless screenshots: settle entrance animations
    if (MOCK) backend = window.MockApi;
    else {
      backend = await whenPywebview();
      if (!backend) { backend = window.MockApi; toast('Desktop bridge not found \u2014 showing demo data.', 'bad'); }
    }
    const st = await api('get_state') || {};
    S.defaultOut = st.default_out || '';
    setFull(st.fullscreen);
    $('#opt-out').value = store.get('out', '') || S.defaultOut;
    $('#opt-align').checked = store.get('align', true);
    $('#opt-guitar').checked = store.get('guitar', true);
    swingUI(); tuneSummary();
    setSongs(st.library || []);
    const tab = params.get('tab') || 'convert';
    const ind = $('#tab-indicator'); ind.classList.add('instant');
    setTab(tab, { instant: true });
    document.body.classList.remove('booting');
    requestAnimationFrame(() => { moveIndicator(); requestAnimationFrame(() => ind.classList.remove('instant')); });
    if (params.get('open') === 'tune') tune.classList.add('open');
    if (params.get('src')) { src.value = params.get('src'); detectSource(); }
    if (st.job && st.job.state === 'running') { beginJob(st.job); }
    const demo = params.get('demo');
    if (MOCK && demo) {
      const j = MockApi._demo(demo); S.runThumb = null;
      beginJob(j); clearInterval(S.pollTimer);
      appendLogs(j.logs); S.prevJobState = 'demo'; renderJob(j);
      if (j.state !== 'running') onJobEnd(j);
      if (params.get('log') === '1') $('#console').open = true;
      if (demo === 'done' && params.get('confetti') === '1') setTimeout(() => FX.confetti({ prewarm: +params.get('prewarm') || 34 }), 50);
    }
    if (params.get('song')) openSong(params.get('song'));
    if (MOCK && params.get('menu')) setTimeout(() => { const c = $(`.card[data-id="${params.get('menu')}"] .more-btn`); if (c) c.click(); }, 300);
    if (MOCK && params.get('modal') === 'trash' && S.songs[0]) setTimeout(() => trashSong(S.songs[0]), 300);
    if (MOCK && params.get('toast')) toast(params.get('toast'), 'good', { label: 'Undo', run() {} });
    if (tab === 'convert' && !demo) setTimeout(() => src.focus(), 400);
  }
  boot();
})();
