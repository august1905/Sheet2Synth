/* Mock of the Python js_api so the front end runs in a normal browser (index.html?mock=1).
   Fake library data + a simulated conversion. Mirrors sheet2synth/app/api.py. */
window.MockApi = (function () {
  const STAGES = ['download', 'frames', 'omr', 'transcribe', 'align', 'write', 'done'];
  const wait = ms => new Promise(r => setTimeout(r, ms));

  // deterministic PRNG
  function rng(seed) {
    let s = 0; for (const c of String(seed)) s = (s * 31 + c.charCodeAt(0)) >>> 0;
    return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
  }

  /* procedural "sheet music" thumbnail (black on white, like a real sheet frame): a JPEG behind a
     short blob: URL, like the real app's work/thumb.jpg served over http (lazy, decoded off-thread) */
  const thumbCache = new Map();
  function sheetThumb(seed) {
    if (thumbCache.has(seed)) return thumbCache.get(seed);
    const r = rng(seed), W = 640, H = 300;
    const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
    const g = cv.getContext('2d');
    g.fillStyle = '#fff'; g.fillRect(0, 0, W, H);
    g.strokeStyle = '#000'; g.fillStyle = '#000';
    const line = (x1, y1, x2, y2, w) => { g.lineWidth = w; g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); };
    const staves = [62, 172];
    for (const top of staves) {
      for (let i = 0; i < 5; i++) line(12, top + i * 11, W - 8, top + i * 11, 1.3);
      line(12, top, 12, top + 44, 2);
    }
    g.font = '52px "Segoe UI Symbol"'; g.fillText('\u{1D11E}', 18, staves[0] + 40);
    g.font = '38px "Segoe UI Symbol"'; g.fillText('\u{1D122}', 20, staves[1] + 30);
    const bars = 3 + ((r() * 2) | 0), bw = (W - 90) / bars;
    for (let b = 0; b < bars; b++) {
      const x0 = 80 + b * bw;
      for (const top of staves) line(x0 + bw - 6, top, x0 + bw - 6, top + 44, 1.6);
      const n = 4 + ((r() * 5) | 0);
      for (let k = 0; k < n; k++) {
        const x = x0 + 14 + k * ((bw - 30) / n);
        for (const [si, top] of staves.entries()) {
          const chord = 1 + ((r() * (si ? 2 : 3)) | 0);
          const ys = [];
          for (let c = 0; c < chord; c++) ys.push(top - 10 + ((r() * 12) | 0) * 5.5);
          ys.forEach(y => { g.beginPath(); g.ellipse(x, y, 6.2, 4.4, -20 * Math.PI / 180, 0, 2 * Math.PI); g.fill(); });
          const up = si === 0;
          const y1 = up ? Math.min(...ys) - 34 : Math.max(...ys) + 34;
          const sx = up ? x + 5.5 : x - 5.5;
          line(sx, up ? Math.max(...ys) : Math.min(...ys), sx, y1, 1.5);
          if (k % 2 === 0 && k + 1 < n) {
            const nx = x0 + 14 + (k + 1) * ((bw - 30) / n) + (up ? 5.5 : -5.5);
            line(sx, y1, nx, y1 + (r() - 0.5) * 8, 5);
          }
        }
      }
      if (r() < 0.7) { g.font = '19px "Times New Roman"'; g.fillText(['Cmaj7', 'Am7', 'Dm7', 'G7', 'F#7', 'Bm7', 'E7'][(r() * 7) | 0], x0 + 10, staves[0] - 22); }
    }
    const bin = atob(cv.toDataURL('image/jpeg', 0.85).split(',')[1]), u8 = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([u8], { type: 'image/jpeg' }));
    thumbCache.set(seed, url);
    return url;
  }

  const now = Date.now(), day = 86400000;
  const iso = t => { const d = new Date(t); return new Date(d - d.getTimezoneOffset() * 60000).toISOString().slice(0, 19); };
  function song(i, o) {
    const id = 'mock' + String(i).padStart(4, '0');
    return Object.assign({
      id, path: 'C:\\Users\\you\\Sheet2Synth\\' + o.title, added: iso(o.t), created: iso(o.t),
      missing: false, can_realign: !!o.aligned, can_reconvert: !!o.aligned, legacy: !o.aligned,
      source: null, aligned: false, align: null, audio: o.aligned ? 'work/audio.m4a' : null,
      thumbnail: 'work/thumb.jpg', thumb_url: 'thumb_url' in o ? o.thumb_url : sheetThumb(o.title), youtube_id: null,
      files: { midi: 'synthesia.mid', player: 'player.html', score: 'score.musicxml', tab: 'guitar_tab.txt' },
      midi_url: null, audio_url: null
    }, o);
  }
  let songs = [
    song(1, { title: 'Sunny Pierre-Yves Plat (Piano Transcription)', t: now - 2 * 3600e3, duration: 212.4, bpm: 177, key_fifths: 1, time: [4, 4], measures: 147, notes: 3267, aligned: true, align: { score_notes: 3267, matched: 3190, score_only: 77, audio_only: 41, onset_f1_50ms: 0.97, median_abs_err_ms: 6.1, p95_abs_err_ms: 21 } }),
    song(2, { title: 'Anomalie - Dance of the Sugar Plum Fairy (Transcription)', t: now - 2.1 * 3600e3, duration: 96.3, bpm: 171, key_fifths: 1, time: null, measures: 45, notes: 989 }),
    song(3, { title: 'Clair de Lune (Debussy) - Piano Tutorial', t: now - 1 * day, duration: 318.0, bpm: 66, key_fifths: -5, time: [9, 8], measures: 72, notes: 2210, aligned: true, align: { onset_f1_50ms: 0.93, matched: 2050, score_notes: 2210 } }),
    song(4, { title: 'Gymnopédie No. 1', t: now - 3 * day, duration: 201.7, bpm: 72, key_fifths: 1, time: [3, 4], measures: 78, notes: 612, aligned: true, align: { onset_f1_50ms: 0.99, matched: 609, score_notes: 612 } }),
    song(5, { title: 'Comptine d\u2019un autre été - L\u2019après-midi', t: now - 6 * day, duration: 142.5, bpm: 100, key_fifths: -3, time: [4, 4], measures: 61, notes: 1840 }),
    song(6, { title: 'Nuvole Bianche', t: now - 9 * day, duration: 356.2, bpm: 80, key_fifths: -1, time: [4, 4], measures: 120, notes: 2702, aligned: true, align: { onset_f1_50ms: 0.88, matched: 2400, score_notes: 2702 } }),
    song(7, { title: 'Merry-Go-Round of Life (Howl\u2019s Moving Castle)', t: now - 14 * day, duration: 288.9, bpm: 152, key_fifths: -2, time: [3, 4], measures: 190, notes: 3901, missing: true }),
    song(8, { title: 'Experience - Ludovico Einaudi', t: now - 21 * day, duration: 314.0, bpm: 118, key_fifths: -4, time: [4, 4], measures: 154, notes: 4102, aligned: true, align: { onset_f1_50ms: 0.95, matched: 3900, score_notes: 4102 } }),
    song(9, { title: 'River Flows in You', t: now - 40 * day, duration: 190.2, bpm: 65, key_fifths: 3, time: [4, 4], measures: 66, notes: 1500 })
  ];
  const params = new URLSearchParams(location.search);
  if (params.get('empty') === '1') songs = [];
  // ?songs=60: a big library (performance checks)
  const many = +params.get('songs') || 0;
  for (let i = songs.length; i < many; i++) {
    const b = songs[i % 9];
    songs.push(song(i + 1, { title: b.title.replace(/ \(.*\)$/, '') + ' No. ' + (i + 1), t: now - (i + 1) * 0.7 * day,
      duration: b.duration, bpm: b.bpm, key_fifths: b.key_fifths, time: b.time, measures: b.measures, notes: b.notes,
      aligned: b.aligned, align: b.align, missing: i % 23 === 6, thumb_url: b.thumb_url }));
  }

  /* tiny SMF writer so the player (if installed) has real MIDI bytes in mock mode */
  function demoMidi(seed) {
    const r = rng(seed || 'demo'), ppq = 480, ev = [];
    const vlq = n => { const b = [n & 127]; while ((n >>= 7)) b.unshift((n & 127) | 128); return b; };
    const prog = [[60, 64, 67, 72], [57, 60, 64, 69], [53, 57, 60, 65], [55, 59, 62, 67]];
    let t = 0;
    for (let bar = 0; bar < 16; bar++) {
      const ch = prog[bar % 4];
      ev.push([t, 0x90, ch[0] - 24, 70], [t + ppq * 4 - 10, 0x80, ch[0] - 24, 0]);
      ev.push([t, 0xB0, 64, 127], [t + ppq * 4 - 30, 0xB0, 64, 0]);
      for (let b = 0; b < 8; b++) {
        const n = ch[(b + (r() * 2 | 0)) % 4] + 12 * (b > 3 ? 1 : 0);
        ev.push([t + b * ppq / 2, 0x90, n, 60 + (r() * 40 | 0)], [t + b * ppq / 2 + ppq / 2 - 20, 0x80, n, 0]);
      }
      t += ppq * 4;
    }
    ev.sort((a, b) => a[0] - b[0]);
    let last = 0; const trk = [0, 0xFF, 0x51, 3, 0x07, 0xA1, 0x20];
    for (const e of ev) { trk.push(...vlq(e[0] - last), e[1], e[2], e[3]); last = e[0]; }
    trk.push(0, 0xFF, 0x2F, 0);
    const be32 = n => [(n >>> 24) & 255, (n >>> 16) & 255, (n >>> 8) & 255, n & 255];
    return new Uint8Array([0x4D, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, (ppq >> 8) & 255, ppq & 255,
      0x4D, 0x54, 0x72, 0x6B, ...be32(trk.length), ...trk]).buffer;
  }

  /* ------------------------------------------------------- simulated job */
  let job = null, timer = null;
  const LOGS = {
    download: ['resolving YouTube formats', 'video: 1920x1080 avc1, 4:58', 'audio: m4a 129 kbps', 'downloaded: {title}'],
    frames: ['sampling frames every 0.5 s', 'grand staff found: 2 staves, spacing 14.2 px', 'scroll detected: stitching columns', 'systems: 66 (12 with clef)'],
    omr: ['Audiveris 5.4 batch 1/3 (24 images)', 'Audiveris batch 2/3 (24 images)', 'Audiveris batch 3/3 (18 images)', 'read 147 measures, 3267 notes', 'fixes: 6 grace, 8 octave, 2 ties'],
    transcribe: ['loading piano transcription model (CPU)', 'transcribing audio 25%', 'transcribing audio 60%', 'transcribed 3231 notes, 412 pedal events'],
    align: ['DTW on chroma + onset features', 'matched 3190/3267 score notes (F1@50ms 0.97)', 'median |err| 6.1 ms, p95 21.0 ms', 'velocities and pedal transferred from audio'],
    write: ['writing synthesia.mid (Right Hand / Left Hand)', 'writing score.musicxml', 'writing guitar tab + chords', 'writing player.html', 'done: synthesia.mid']
  };
  const DUR = { download: 2.2, frames: 2.6, omr: 4.2, transcribe: 3.2, align: 2.4, write: 1.4 };
  const COARSE = params.get('coarse') === '1';

  const jobs = {};
  function snapshot(cursor, id) {
    const j = (id && jobs[id]) || job;
    if (!j) return null;
    return Object.assign({}, j, { logs: j.logs.slice(cursor || 0), cursor: j.logs.length, latest: job && job.id,
      stages: Object.assign({}, j.stages), elapsed: +(((j.ended || Date.now()) - j.started) / 1000).toFixed(1) });
  }

  let mq = [];   // queued conversions (like Api._queue)
  const qPublic = () => mq.map(q => ({ id: q.id, title: q.title, source: q.opts.source }));
  function nextFromQueue() { if (mq.length) { const q = mq.shift(); setTimeout(() => runSim(q.opts), 60); } }
  function runSim(opts) {
    const title = opts.title || (opts._yt && opts._yt.title) || 'Untitled';
    job = { id: 'job' + Date.now(), kind: 'convert', title, state: 'running', stage: 'download', frac: 0, detail: '',
      stages: Object.fromEntries(STAGES.map(s => [s, 0])), logs: [], started: Date.now(), ended: null, result: null, error: null };
    jobs[job.id] = job;
    job.logs.push('Output folder: ' + (opts.out || 'C:\\Users\\you\\Sheet2Synth') + '\\' + title);
    const order = STAGES.slice(0, 6).filter(s => opts.align !== false || (s !== 'align' && s !== 'transcribe'));
    let si = 0, t0 = performance.now(), li = 0;
    const speed = parseFloat(params.get('speed') || '1');
    clearInterval(timer);
    timer = setInterval(() => {
      if (!job || job.state !== 'running') return clearInterval(timer);
      if (job.cancelReq) { job.state = 'cancelled'; job.ended = Date.now(); job.logs.push('Cancelled.'); clearInterval(timer); return nextFromQueue(); }
      const st = order[si], d = DUR[st] * 1000 / speed;
      const k = Math.min(1, (performance.now() - t0) / d);
      // ?coarse=1 reports like the real pipeline: OMR per Audiveris batch, transcribe/align
      // silent until they finish, write 0 -> 0.6 -> 1
      const rep = !COARSE ? k : st === 'omr' ? Math.floor(k * 3) / 3 : st === 'write' ? (k < 0.6 ? 0 : 0.6)
        : st === 'transcribe' || st === 'align' ? 0 : k;
      job.stage = st; job.frac = rep; job.stages[st] = rep;
      const lines = LOGS[st];
      while (li < lines.length && k >= li / lines.length) {
        const ln = lines[li++].replace('{title}', title);
        job.logs.push(ln); job.detail = ln;
      }
      if (k >= 1) {
        job.stages[st] = 1; si++; li = 0; t0 = performance.now();
        if (si >= order.length) {
          job.stages.done = 1; job.stage = 'done'; job.frac = 1; job.state = 'done'; job.ended = Date.now();
          const s = song(songs.length + 1, { title, t: Date.now(), duration: 212.4, bpm: +(opts.bpm || 120), key_fifths: 0, time: [4, 4], measures: 147, notes: 3267,
            aligned: opts.align !== false, align: opts.align !== false ? { onset_f1_50ms: 0.96, matched: 3150, score_notes: 3267 } : null,
            source: opts.source, youtube_id: opts._yt ? opts._yt.id : null });
          s.isNew = true;
          songs.unshift(s); job.result = s; job.song_id = s.id;
          clearInterval(timer); nextFromQueue();
        }
      }
    }, 90);
  }

  const api = {
    get_state: async () => ({ default_out: 'C:\\Users\\you\\Sheet2Synth', library: songs.slice(), index_path: '%APPDATA%\\Sheet2Synth\\library.json', fullscreen: false, job: null, platform: 'mock' }),
    list_songs: async () => songs.slice(),
    rescan: async () => { await wait(500); return songs.slice(); },
    pick_video: async () => 'C:\\Users\\you\\Videos\\Clair de Lune - sheet music.mp4',
    pick_folder: async () => 'D:\\Music\\Sheet2Synth',
    youtube_info: async url => {
      await wait(700);
      const m = /(?:v=|youtu\.be\/|shorts\/)([\w-]{11})/.exec(url);
      return m ? { id: m[1], title: params.get('yttitle') || 'Sunny - Pierre-Yves Plat (Piano Transcription)', author: 'Piano Transcriptions' } : null;
    },
    file_info: async p => {
      const name = p.split(/[\\/]/).pop(), ext = (name.split('.').pop() || '').toLowerCase();
      const kind = ext === 'pdf' ? 'pdf' : /^(png|jpe?g|tiff?|bmp|webp)$/.test(ext) ? 'image' : /^(musicxml|xml|mxl)$/.test(ext) ? 'musicxml'
        : /^midi?$/.test(ext) ? 'midi' : /^(mp3|wav|m4a|flac|ogg|opus|aac)$/.test(ext) ? 'audio' : 'video';
      const extra = kind === 'pdf' ? { pages: 4 } : kind === 'image' ? { pages: 1 }
        : kind === 'musicxml' ? { measures: 64, title: 'Nocturne in C sharp minor', composer: 'F. Chopin' }
        : kind === 'midi' ? { duration: 251, notes: 790 } : kind === 'video' ? { duration: 251 } : {};
      return Object.assign({ path: p, name, size: 48234112, exists: true, kind }, extra);
    },
    pick_source: async () => ['C:\\Users\\you\\Documents\\Nocturne - page 1.png', 'C:\\Users\\you\\Documents\\Nocturne - page 2.png'],
    pick_recording: async () => 'C:\\Users\\you\\Music\\Nocturne (live).mp3',
    start_convert: async opts => {
      if (!opts.title && !opts._yt) opts = Object.assign({}, opts, { title: opts.source.split(/[\\/]/).pop().replace(/\.[^.]+$/, '') });   // like the real Api
      if (job && job.state === 'running') {
        mq.push({ id: 'q' + Date.now(), opts, title: opts.title || (opts._yt && opts._yt.title) || opts.source });
        return { ok: true, queued: mq.length, queue: qPublic() };
      }
      runSim(opts); return { ok: true, job: snapshot(0) };
    },
    queue: async () => qPublic(),
    unqueue: async id => { mq = mq.filter(q => q.id !== id); return { ok: true, queue: qPublic() }; },
    start_reconvert: async id => {
      const s = songs.find(x => x.id === id);
      runSim({ title: s.title, align: true, _yt: s.youtube_id ? { id: s.youtube_id, title: s.title } : null });
      Object.assign(job, { kind: 'reconvert', song_id: id });
      return { ok: true, job: snapshot(0) };
    },
    start_realign: async id => {
      const s = songs.find(x => x.id === id);
      runSim({ title: s.title, align: true });
      Object.assign(job, { kind: 'realign', song_id: id });
      STAGES.slice(0, 4).forEach(k => job.stages[k] = 1);
      return { ok: true, job: snapshot(0) };
    },
    poll_job: async (cursor, id) => snapshot(cursor, id),
    cancel_job: async () => { if (job) job.cancelReq = true; return true; },
    open_folder: async () => ({ ok: true }), open_out_root: async () => ({ ok: true }),
    open_midi: async () => ({ ok: true }), open_score: async () => ({ ok: true }), open_player_html: async () => ({ ok: true }),
    remove_song: async id => { songs = songs.filter(s => s.id !== id); return { ok: true }; },
    trash_song: async id => { await wait(300); songs = songs.filter(s => s.id !== id); return { ok: true }; },
    relink_song: async id => { const s = songs.find(x => x.id === id); s.missing = false; return { ok: true, song: s }; },
    add_folder: async () => ({ ok: false, cancelled: true }),
    win_minimize: async () => {}, win_maximize: async () => {}, win_toggle_fullscreen: async () => false, win_set_fullscreen: async () => false, win_close: async () => {},
    demo_midi: demoMidi
  };

  // ?lat=150: every bridge call answers after ~150 ms (pywebview under load), for checks
  const LAT = +params.get('lat') || 0;
  if (LAT) Object.keys(api).forEach(k => {
    const f = api[k];
    if (k === 'demo_midi' || typeof f !== 'function') return;
    api[k] = async (...a) => { await wait(LAT * (0.5 + Math.random())); return f(...a); };
  });

  /* screenshot helpers: ?demo=converting|done|error */
  api._demo = function (kind) {
    const t = Date.now();
    job = { id: 'demo', kind: 'convert', title: 'Sunny - Pierre-Yves Plat (Piano Transcription)', state: 'running', stage: 'omr', frac: 0.62,
      detail: 'Audiveris batch 2/3 (24 images)', stages: { download: 1, frames: 1, omr: 0.62, transcribe: 0, align: 0, write: 0, done: 0 },
      logs: [].concat(LOGS.download.map(l => l.replace('{title}', 'Sunny - Pierre-Yves Plat (Piano Transcription)')), LOGS.frames, LOGS.omr.slice(0, 2)),
      started: t - 83000, ended: null, result: null, error: null, elapsed: 83.4, _thumb: songs[0] && songs[0].thumb_url };
    if (kind === 'done') {
      STAGES.forEach(s => job.stages[s] = 1);
      Object.assign(job, { state: 'done', stage: 'done', frac: 1, ended: t, elapsed: 287.2, detail: 'done: synthesia.mid', result: songs[0], song_id: songs[0].id });
      job.logs = job.logs.concat(LOGS.omr.slice(2), LOGS.transcribe, LOGS.align, LOGS.write);
    } else if (kind === 'error') {
      Object.assign(job, { state: 'error', ended: t, elapsed: 41.9, stage: 'frames', stages: { download: 1, frames: 0.4, omr: 0, transcribe: 0, align: 0, write: 0, done: 0 }, error: 'No grand staff found in the video. Try --staves 1 or check the video.' });
      job.logs.push('Error: ' + job.error);
    }
    return job;
  };
  return api;
})();
