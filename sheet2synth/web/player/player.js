/*!
 * Sheet2Synth player - global S2SPlayer
 * Classic script, no dependencies, no network access of its own (samples are
 * either inlined or loaded from samplesBaseUrl). Also loadable from Node
 * (module.exports) so the timing core can be tested against mido.
 *
 * Piano samples: Salamander Grand Piano V3 by Alexander Holm, CC BY 3.0.
 *
 *   const p = S2SPlayer.create(el, {midi, audioUrl, title, samplesBaseUrl, theme, onState});
 *   p.play(); p.pause(); p.seek(sec); p.setRate(0.5..2); p.setMode("midi"|"original"|"both"); p.destroy();
 */
(function (root, factory) {
  var api = factory(root);
  if (typeof module === 'object' && module && module.exports) module.exports = api;
  if (root) root.S2SPlayer = api;
}(typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this), function (root) {
  'use strict';

  var VERSION = '1.0.0';
  var SCRIPT_SRC = (typeof document !== 'undefined' && document.currentScript && document.currentScript.src) || '';

  // ---------------------------------------------------------------- constants
  var LOOKAHEAD = 0.2;        // seconds of audio scheduled ahead of ctx.currentTime
  var TICK_MS = 25;           // scheduler wake-up period (only wakes it; never times notes)
  var START_DELAY = 0.06;     // play(): first sound this long after ctx.currentTime
  var SEEK_DELAY = 0.03;      // seek()/rate change while playing
  var ONSET_BACKOFF = 0.002;  // seconds of pre-attack kept before a sample's detected onset
  var MAX_VOICES = 112;
  var KILL_TAU = 0.012;       // seek / pause / voice stealing
  var DAMP_TAU = 0.03;        // re-struck key damps its previous voice
  var LOOP_TAU = 0.04;        // A-B loop wrap
  var FADE_IN = 0.006;        // voices started mid-note (after a seek)
  var BUS_GAIN = 0.5;
  var MIN_RATE = 0.5, MAX_RATE = 2;

  // one Salamander sample every minor third: C, D#, F#, A
  var SAMPLE_NAMES = (function () {
    var out = [], names = ['C', 'Ds', 'Fs', 'A'], offs = [0, 3, 6, 9];
    for (var o = 0; o <= 8; o++) {
      for (var i = 0; i < 4; i++) {
        var midi = 12 * (o + 1) + offs[i];
        if (midi >= 21 && midi <= 108) out.push({ name: names[i] + o, midi: midi });
      }
    }
    return out;
  }());

  // ---------------------------------------------------------------- utilities
  function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }
  function perfNow() { return (typeof performance !== 'undefined' && performance.now) ? performance.now() : Date.now(); }

  function b64ToU8(s) {
    s = String(s).replace(/^data:[^,]*,/, '').replace(/\s+/g, '');
    if (typeof atob === 'function') {
      var bin = atob(s), u = new Uint8Array(bin.length);
      for (var i = 0; i < bin.length; i++) u[i] = bin.charCodeAt(i);
      return u;
    }
    return new Uint8Array(Buffer.from(s, 'base64')); // eslint-disable-line no-undef
  }

  function toU8(x) {
    if (x instanceof Uint8Array) return x;
    if (typeof ArrayBuffer !== 'undefined') {
      if (x instanceof ArrayBuffer) return new Uint8Array(x);
      if (ArrayBuffer.isView(x)) return new Uint8Array(x.buffer, x.byteOffset, x.byteLength);
    }
    if (typeof x === 'string') return b64ToU8(x);
    if (x && typeof x.length === 'number') return Uint8Array.from(x);
    throw new Error('S2SPlayer: midi must be an ArrayBuffer, Uint8Array or base64 string');
  }

  function latin1(u8) {
    var s = '';
    for (var i = 0; i < u8.length; i++) s += String.fromCharCode(u8[i]);
    try { return decodeURIComponent(escape(s)); } catch (e) { return s; } // utf-8 if valid
  }

  // first index i with arr[i][key] >= x (arr sorted by key)
  function lowerBound(arr, x, key) {
    var lo = 0, hi = arr.length;
    while (lo < hi) { var m = (lo + hi) >> 1; if (arr[m][key] < x) lo = m + 1; else hi = m; }
    return lo;
  }
  // first index i with arr[i][key] > x
  function upperBound(arr, x, key) {
    var lo = 0, hi = arr.length;
    while (lo < hi) { var m = (lo + hi) >> 1; if (arr[m][key] <= x) lo = m + 1; else hi = m; }
    return lo;
  }

  // ---------------------------------------------------------------- MIDI parser
  function parseMidi(input) {
    var d = toU8(input), p = -1, i;
    for (i = 0; i + 14 <= d.length && i < 65536; i++) {
      if (d[i] === 0x4D && d[i + 1] === 0x54 && d[i + 2] === 0x68 && d[i + 3] === 0x64) { p = i; break; } // MThd (also inside RIFF/RMID)
    }
    if (p < 0) throw new Error('S2SPlayer: not a Standard MIDI File');
    function u32(k) { return d[k] * 16777216 + (d[k + 1] << 16) + (d[k + 2] << 8) + d[k + 3]; }
    function u16(k) { return (d[k] << 8) | d[k + 1]; }
    var hlen = u32(p + 4), format = u16(p + 8), ntrks = u16(p + 10), division = u16(p + 12);
    p += 8 + hlen;
    var tracks = [];
    while (p + 8 <= d.length) {
      var id = String.fromCharCode(d[p], d[p + 1], d[p + 2], d[p + 3]), len = u32(p + 4);
      p += 8;
      var end = Math.min(p + len, d.length);
      if (id === 'MTrk') tracks.push(parseTrack(d, p, end));
      p = end;
    }
    return { format: format, ntrks: ntrks, division: division, tracks: tracks };
  }

  function parseTrack(d, p, end) {
    var ev = [], tick = 0, running = 0, name = null, b, v, len;
    while (p < end) {
      v = 0;
      do { b = d[p++]; v = v * 128 + (b & 0x7f); } while ((b & 0x80) && p < end);
      tick += v;
      if (p >= end) break;
      var s = d[p];
      if (s === 0xFF) {                                   // meta (does not touch running status, like mido)
        var mt = d[p + 1]; p += 2; len = 0;
        do { b = d[p++]; len = len * 128 + (b & 0x7f); } while ((b & 0x80) && p < end);
        var data = d.subarray(p, Math.min(p + len, end));
        p += len;
        ev.push({ tick: tick, meta: mt, data: data });
        if (mt === 0x03 && name === null) name = latin1(data);
        if (mt === 0x2F) break;
      } else if (s === 0xF0 || s === 0xF7) {              // sysex: skip, cancels running status
        p++; len = 0;
        do { b = d[p++]; len = len * 128 + (b & 0x7f); } while ((b & 0x80) && p < end);
        p += len; running = 0;
      } else {
        if (s & 0x80) {
          p++;
          if (s >= 0xF0) { running = 0; continue; }      // stray system byte (invalid in a file)
          running = s;
        } else if (!running) { p++; continue; }           // data byte without status: skip
        var hi = running & 0xF0, a = d[p++] & 0x7f, c = 0;
        if (hi !== 0xC0 && hi !== 0xD0) c = d[p++] & 0x7f;
        ev.push({ tick: tick, st: hi, ch: running & 0x0F, a: a, b: c });
      }
    }
    return { events: ev, endTick: tick, name: name };
  }

  // ---------------------------------------------------------------- song model
  // Converts every tick to seconds through the tempo map (set_tempo from any track),
  // pairs note on/off FIFO per (channel, key), and works out how long each note
  // actually sounds (CC64 sustain per channel, re-strike damping across channels).
  function buildSong(m) {
    var div = m.division, smpte = (div & 0x8000) !== 0, tpq = div || 480, spt = 0, i, e, k, n;
    if (smpte) {
      var fps = 256 - (div >> 8);
      if (fps === 29) fps = 29.97;
      spt = 1 / (fps * ((div & 0xff) || 1));
    }
    var all = [], lastTick = 0;
    for (var ti = 0; ti < m.tracks.length; ti++) {
      var tr = m.tracks[ti];
      if (tr.endTick > lastTick) lastTick = tr.endTick;
      for (var ei = 0; ei < tr.events.length; ei++) {
        e = tr.events[ei]; e.tr = ti; e.ord = ei; all.push(e);
      }
    }
    // same order as mido.merge_tracks: by tick, then track, then file order
    all.sort(function (x, y) { return (x.tick - y.tick) || (x.tr - y.tr) || (x.ord - y.ord); });

    var segs = [{ tick: 0, sec: 0, us: 500000 }], timeSigs = [];
    for (i = 0; i < all.length; i++) {
      e = all[i];
      if (e.meta === 0x51 && e.data.length >= 3 && !smpte) {
        var us = (e.data[0] << 16) | (e.data[1] << 8) | e.data[2];
        if (us <= 0) continue;
        var L = segs[segs.length - 1];
        if (e.tick === L.tick) L.us = us;
        else segs.push({ tick: e.tick, sec: L.sec + (e.tick - L.tick) * L.us / 1e6 / tpq, us: us });
      } else if (e.meta === 0x58 && e.data.length >= 2) {
        timeSigs.push({ tick: e.tick, num: e.data[0] || 4, den: Math.pow(2, e.data[1]) });
      }
    }
    function tickToSec(t) {
      if (smpte) return t * spt;
      var lo = 0, hi = segs.length - 1;
      while (lo < hi) { var mid = (lo + hi + 1) >> 1; if (segs[mid].tick <= t) lo = mid; else hi = mid - 1; }
      var s = segs[lo];
      return s.sec + (t - s.tick) * s.us / 1e6 / tpq;
    }

    var notes = [], pedals = [], held = {}, sustained = {}, pdown = {}, sounding = {};
    for (i = 0; i < all.length; i++) {
      e = all[i];
      if (e.st === undefined) continue;
      var t = tickToSec(e.tick), ch = e.ch;
      if (e.st === 0x90 && e.b > 0) {
        var snd = sounding[e.a];
        if (snd) {
          for (k = 0; k < snd.length; k++) {
            var o = snd[k];
            if (o.soundEnd > t) { o.soundEnd = t; o.damped = true; }
          }
        }
        n = { start: t, end: NaN, pitch: e.a, vel: e.b, ch: ch, track: e.tr, startTick: e.tick, endTick: -1,
              soundEnd: Infinity, damped: false, hand: 'R', i: 0 };
        sounding[e.a] = [n];
        var key = ch * 128 + e.a;
        (held[key] || (held[key] = [])).push(n);
        notes.push(n);
      } else if (e.st === 0x80 || e.st === 0x90) {
        var q = held[ch * 128 + e.a];
        if (q && q.length) {
          n = q.shift();
          n.end = t; n.endTick = e.tick;
          if (pdown[ch]) (sustained[ch] || (sustained[ch] = [])).push(n);
          else if (n.soundEnd > t) n.soundEnd = t;
        }
      } else if (e.st === 0xB0 && e.a === 64) {
        pedals.push({ time: t, tick: e.tick, ch: ch, value: e.b });
        var down = e.b >= 64;
        if (!down && sustained[ch]) {
          for (k = 0; k < sustained[ch].length; k++) {
            n = sustained[ch][k];
            if (n.soundEnd > t) n.soundEnd = t;
          }
          sustained[ch] = [];
        }
        pdown[ch] = down;
      }
    }
    var endSec = tickToSec(lastTick);
    for (k = 0; k < notes.length; k++) {
      n = notes[k];
      if (isNaN(n.end)) { n.end = Math.max(endSec, n.start); n.endTick = Math.max(lastTick, n.startTick); n.open = true; }
      if (n.soundEnd === Infinity) n.soundEnd = Math.max(n.end, endSec);
    }

    // hands: track names first, then two (track, channel) groups by mean pitch, else split at middle C
    var trackHand = m.tracks.map(function (tr) {
      var nm = (tr.name || '').toLowerCase();
      if (/left|\blh\b|l\.h\.?|bass|links|gauche|sinistra|izquierda/.test(nm)) return 'L';
      if (/right|\brh\b|r\.h\.?|treble|rechts|droite|destra|derecha/.test(nm)) return 'R';
      return null;
    });
    var groups = {}, gkeys = [];
    notes.forEach(function (nn) {
      var h = trackHand[nn.track];
      if (h) { nn.hand = h; return; }
      var g = nn.track * 16 + nn.ch;
      if (!groups[g]) { groups[g] = { sum: 0, cnt: 0 }; gkeys.push(g); }
      groups[g].sum += nn.pitch; groups[g].cnt++;
    });
    if (gkeys.length) {
      var ghand = {};
      if (gkeys.length === 2) {
        var m0 = groups[gkeys[0]].sum / groups[gkeys[0]].cnt, m1 = groups[gkeys[1]].sum / groups[gkeys[1]].cnt;
        ghand[gkeys[0]] = m0 >= m1 ? 'R' : 'L';
        ghand[gkeys[1]] = m0 >= m1 ? 'L' : 'R';
      }
      notes.forEach(function (nn) {
        if (trackHand[nn.track]) return;
        nn.hand = ghand[nn.track * 16 + nn.ch] || (nn.pitch >= 60 ? 'R' : 'L');
      });
    }

    notes.sort(function (a, b) { return (a.start - b.start) || (a.pitch - b.pitch) || (a.ch - b.ch); });
    var maxLen = 0, events = [];
    for (k = 0; k < notes.length; k++) {
      n = notes[k]; n.i = k;
      if (n.end - n.start > maxLen) maxLen = n.end - n.start;
      events.push({ t: n.start, k: 1, n: k });
      events.push({ t: n.soundEnd, k: 0, n: k, damp: n.damped });
    }
    // at equal times releases come before starts (a re-struck key)
    events.sort(function (a, b) { return (a.t - b.t) || (a.k - b.k) || (a.n - b.n); });

    // pedal spans (any channel down)
    var pstate = {}, pcnt = 0, spans = [], cur = null;
    pedals.forEach(function (pe) {
      var dn = pe.value >= 64;
      if (dn && !pstate[pe.ch]) { pstate[pe.ch] = true; if (pcnt++ === 0) cur = { start: pe.time, end: endSec }; }
      else if (!dn && pstate[pe.ch]) { pstate[pe.ch] = false; if (--pcnt === 0 && cur) { cur.end = pe.time; spans.push(cur); cur = null; } }
    });
    if (cur) spans.push(cur);

    // measures from the time signatures
    var measures = [];
    if (!smpte) {
      var ts = { num: 4, den: 4 }, tk = 0, si = 0, bar = 1;
      while (tk <= lastTick && measures.length < 20000) {
        while (si < timeSigs.length && timeSigs[si].tick <= tk) ts = timeSigs[si++];
        measures.push({ t: tickToSec(tk), n: bar++, num: ts.num, den: ts.den });
        var nxt = tk + Math.max(1, Math.round(ts.num * tpq * 4 / ts.den));
        if (si < timeSigs.length && timeSigs[si].tick < nxt && timeSigs[si].tick > tk) nxt = timeSigs[si].tick;
        tk = nxt;
      }
    }

    return {
      format: m.format, division: div, smpte: smpte, ticksPerBeat: smpte ? 0 : tpq,
      tempoSegments: segs, tickToSec: tickToSec, duration: endSec, lastTick: lastTick,
      notes: notes, events: events, pedals: pedals, pedalSpans: spans, measures: measures,
      trackNames: m.tracks.map(function (tr) { return tr.name || ''; }), maxNoteLen: maxLen
    };
  }

  function loadSong(input) { return buildSong(parseMidi(input)); }

  // ---------------------------------------------------------------- piano sample bank
  function detectOnset(buf) {
    var c0 = buf.getChannelData(0), c1 = buf.numberOfChannels > 1 ? buf.getChannelData(1) : c0;
    var n = Math.min(c0.length, Math.floor(buf.sampleRate * 0.5)), peak = 0, i, x;
    for (i = 0; i < n; i++) { x = Math.max(Math.abs(c0[i]), Math.abs(c1[i])); if (x > peak) peak = x; }
    if (peak <= 0) return 0;
    var th = peak * 0.02;
    for (i = 0; i < n; i++) if (Math.abs(c0[i]) > th || Math.abs(c1[i]) > th) return i / buf.sampleRate;
    return 0;
  }

  function Bank() { this.samples = []; this.lookup = new Array(128); }
  Bank.prototype.add = function (midi, buffer, onset) {
    this.samples.push({ midi: midi, buffer: buffer, onset: onset === undefined ? detectOnset(buffer) : onset });
  };
  Bank.prototype.finish = function () {
    this.samples.sort(function (a, b) { return a.midi - b.midi; });
    for (var p = 0; p < 128; p++) {
      var best = null, bd = 1e9;
      for (var i = 0; i < this.samples.length; i++) {
        var dd = Math.abs(this.samples[i].midi - p);
        if (dd < bd) { bd = dd; best = this.samples[i]; }
      }
      this.lookup[p] = best;
    }
    return this;
  };

  function defaultSamplesBase() {
    if (!SCRIPT_SRC) return '';
    return SCRIPT_SRC.replace(/[?#].*$/, '').replace(/[^\/]*$/, '') + 'piano/';
  }

  function fetchArrayBuffer(url) {
    var viaXhr = function () {
      return new Promise(function (res, rej) {
        var x = new XMLHttpRequest();
        x.open('GET', url);
        x.responseType = 'arraybuffer';
        x.onload = function () { if ((x.status === 200 || x.status === 0) && x.response && x.response.byteLength) res(x.response); else rej(new Error('HTTP ' + x.status)); };
        x.onerror = function () { rej(new Error('XHR failed')); };
        x.send();
      });
    };
    if (typeof fetch !== 'function') return viaXhr();
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.arrayBuffer();
    }).catch(function () { return typeof XMLHttpRequest !== 'undefined' ? viaXhr() : Promise.reject(new Error('no loader')); });
  }

  function decodeAudio(ctx, ab) {
    return new Promise(function (res, rej) {
      var pr = ctx.decodeAudioData(ab, res, rej);
      if (pr && typeof pr.then === 'function') pr.then(res, rej);
    });
  }

  // samples: {name: base64 | ArrayBuffer}, else window.S2S_PIANO_SAMPLES, else <base>/<name>.mp3
  function loadBank(opts, onProgress) {
    var map = opts.samples || root.S2S_PIANO_SAMPLES || null;
    var base = opts.samplesBaseUrl || defaultSamplesBase();
    if (base && !/\/$/.test(base)) base += '/';
    var OAC = root.OfflineAudioContext || root.webkitOfflineAudioContext;
    if ((!map && !base) || !OAC) return Promise.resolve(null);
    var dec;
    try { dec = new OAC(2, 1, 44100); } catch (err) { return Promise.resolve(null); }
    var bank = new Bank(), done = 0;
    // middle of the keyboard first so the common range is ready soonest
    var order = SAMPLE_NAMES.slice().sort(function (a, b) { return Math.abs(a.midi - 64) - Math.abs(b.midi - 64); });
    return Promise.all(order.map(function (s) {
      var src = map && map[s.name];
      var get = src ? Promise.resolve(typeof src === 'string' ? b64ToU8(src).buffer : src.slice(0))
                    : (base ? fetchArrayBuffer(base + s.name + '.mp3') : Promise.reject(new Error('missing ' + s.name)));
      return get.then(function (ab) { return decodeAudio(dec, ab); })
        .then(function (buf) { bank.add(s.midi, buf); })
        .catch(function () { /* that sample is simply missing; neighbours cover it */ })
        .then(function () { done++; if (onProgress) onProgress(done / order.length); });
    })).then(function () { return bank.samples.length ? bank.finish() : null; });
  }

  // ---------------------------------------------------------------- audio engine
  function velGain(v) { var x = clamp(v, 1, 127) / 127; return 0.035 + 0.965 * Math.pow(x, 1.85); }
  function brightness(v, p) {
    var x = clamp(v, 1, 127) / 127;
    return clamp(900 * Math.pow(2, 4.4 * x) * Math.pow(2, (p - 60) / 36), 500, 20000);
  }
  function releaseTau(p) {
    if (p >= 89) return 0.4;                      // top strings have no dampers
    return 0.075 + (88 - Math.max(21, p)) * 0.0012;
  }

  function Engine(song, opts) {
    opts = opts || {};
    this.song = song;
    this.ctx = opts.audioContext || null;
    this.ownCtx = !opts.audioContext;
    this.manual = !!opts.manualTick;
    this.useReverb = opts.reverb !== false;
    this.dry = !!opts.dry;      // no master compressor (the exporter applies it once to the sum)
    this.trace = typeof opts.trace === 'function' ? opts.trace : null;
    this.rate = 1; this.pos = 0; this.playing = false;
    this.voices = new Map(); this.anchors = []; this.evIdx = 0; this.loop = null;
    this.mute = { L: false, R: false };
    this.midiLevel = 1; this.bank = null; this.timer = null; this.bus = null;
    this.onEnded = null; this.onWrap = null;
    // the original recording, decoded, played on this same clock (sample-exact at 1x)
    this.orig = null; this.origLevel = 0; this.origGain = null; this.origSrc = null;
  }

  Engine.prototype.ensureCtx = function () {
    if (!this.ctx) {
      var AC = root.AudioContext || root.webkitAudioContext;
      if (!AC) return null;
      try { this.ctx = new AC({ latencyHint: 'interactive' }); } catch (e) { this.ctx = new AC(); }
      this.ownCtx = true;
    }
    if (!this.bus) this._buildGraph();
    return this.ctx;
  };

  // the piano's master section: compressor -> output gain
  function masterChain(c) {
    var comp = c.createDynamicsCompressor();
    try {
      comp.threshold.value = -10; comp.knee.value = 10; comp.ratio.value = 6;
      comp.attack.value = 0.003; comp.release.value = 0.25;
    } catch (e) { /* fake contexts */ }
    // make-up gain (+6 dB: the piano was ~10 dB quieter than a mastered recording)
    // into a brick-wall limiter, so loud passages never clip
    var out = c.createGain();
    out.gain.value = 1.9;
    var lim = c.createDynamicsCompressor();
    try {
      lim.threshold.value = -2; lim.knee.value = 0; lim.ratio.value = 20;
      lim.attack.value = 0.001; lim.release.value = 0.12;
    } catch (e2) { /* fake contexts */ }
    comp.connect(out); out.connect(lim);
    return { input: comp, output: lim };
  }

  Engine.prototype._buildGraph = function () {
    var c = this.ctx;
    this.bus = c.createGain();
    this.bus.gain.value = BUS_GAIN * this.midiLevel;
    var master = this.dry ? null : masterChain(c), comp = master ? master.input : c.destination;
    this.bus.connect(comp);
    if (this.useReverb && c.createConvolver && c.createBuffer) {
      try {
        var sr = c.sampleRate || 44100, len = Math.floor(sr * 2.4), ir = c.createBuffer(2, len, sr);
        for (var chn = 0; chn < 2; chn++) {
          var dd = ir.getChannelData(chn), seed = 1234567 + chn * 7654321;
          for (var i = 0; i < len; i++) {
            seed = (seed * 1103515245 + 12345) & 0x7fffffff;
            var x = i / sr, env = Math.exp(-x * 2.6) * (x < 0.012 ? x / 0.012 : 1);
            dd[i] = ((seed / 0x7fffffff) * 2 - 1) * env;
          }
        }
        var conv = c.createConvolver();
        conv.buffer = ir;
        var tone = c.createBiquadFilter();
        tone.type = 'lowpass'; tone.frequency.value = 4800;
        var wet = c.createGain();
        wet.gain.value = 0.12;
        this.bus.connect(conv); conv.connect(tone); tone.connect(wet); wet.connect(comp);
      } catch (e2) { /* no reverb */ }
    }
    if (master) master.output.connect(c.destination);
    this.origGain = c.createGain();          // the recording skips the piano's compressor/reverb
    this.origGain.gain.value = this.origLevel;
    this.origGain.connect(c.destination);
  };

  // ---- original recording ------------------------------------------------
  // song time s sounds at audio time audioAt(s) for the piano; the recording's own
  // second (s + offset) is started at that same audio time, so both share one
  // clock. Only at 1x: other speeds would change its pitch (the UI then uses a
  // pitch-preserving media element instead).
  Engine.prototype.setOriginal = function (buffer, offset) {
    this.orig = buffer ? { buf: buffer, offset: +offset || 0 } : null;
    this._origResync();
  };
  Engine.prototype.origActive = function () {
    return !!(this.orig && this.origLevel > 0 && Math.abs(this.rate - 1) < 1e-9);
  };
  Engine.prototype.setOriginalLevel = function (v) {
    var was = this.origActive();
    this.origLevel = v;
    if (this.origGain && this.ctx) {
      var gg = this.origGain.gain, now = this.ctx.currentTime;
      gg.cancelScheduledValues(now);
      gg.setTargetAtTime(v, now, 0.02);
    }
    if (was !== this.origActive()) this._origResync();
  };
  Engine.prototype._songAtAudio = function (a) {
    var an = this.anchors[0];
    for (var i = this.anchors.length - 1; i >= 0; i--) if (this.anchors[i].audio <= a) { an = this.anchors[i]; break; }
    return an.song + (a - an.audio) * an.rate;
  };
  Engine.prototype._origResync = function () {
    if (!this.ctx) return;
    var now = this.ctx.currentTime;
    if (!this.playing || !this.anchors.length || !this.origActive()) { this._origStop(now); return; }
    var a = Math.max(now + SEEK_DELAY, this.anchors[0].audio);
    this._origStart(a, Math.max(0, this._songAtAudio(a)));
  };
  Engine.prototype._origStop = function (t) {
    if (!this.origSrc) return;
    try { this.origSrc.stop(Math.max(t, this.ctx ? this.ctx.currentTime : 0)); } catch (e) { /* already stopped */ }
    this.origSrc = null;
  };
  Engine.prototype._origStart = function (audioT, songPos) {
    this._origStop(audioT);
    if (!this.playing || !this.origActive() || !this.origGain) return;
    var c = this.ctx, o = this.orig, off = songPos + o.offset, when = audioT;
    if (off < 0) { when -= off; off = 0; }              // the recording starts after the MIDI
    if (when < c.currentTime) { off += c.currentTime - when; when = c.currentTime; }
    if (off >= o.buf.duration - 0.01) return;
    var s = c.createBufferSource();
    s.buffer = o.buf;
    s.connect(this.origGain);
    s.start(when, off);
    this.origSrc = s;
    if (this.trace) this.trace('orig', -1, when, { start: when, offset: off });
  };

  // offline (OfflineAudioContext): the whole song from song time `from`, heard at
  // audio time startAt, at 1x. Same voices, pedal, damping and release as live
  // playback; voices retire by time instead of by a running clock.
  Engine.prototype.renderOffline = function (from, startAt, o) {
    if (!this.ensureCtx()) return;
    this.rate = 1;
    from = clamp(from || 0, 0, this.song.duration);
    this._anchor(startAt || 0, from, true);
    this.playing = true;
    this.evIdx = lowerBound(this.song.events, from, 't');
    if (!o || o.held !== false) this._startHeld(from, startAt || 0);
    var evs = this.song.events, self = this, at;
    function retire(v, k) { if (v.endAt < at - 0.05) self.voices.delete(k); }
    for (; this.evIdx < evs.length; this.evIdx++) {
      at = this.audioAt(evs[this.evIdx].t);
      this.voices.forEach(retire);
      this._process(evs[this.evIdx]);
    }
    this.playing = false;
    this.voices.clear();
  };

  Engine.prototype.setMidiLevel = function (v) {
    this.midiLevel = v;
    if (this.bus && this.ctx) {
      var g = this.bus.gain, now = this.ctx.currentTime;
      g.cancelScheduledValues(now);
      g.setTargetAtTime(BUS_GAIN * v, now, 0.03);
    }
  };

  Engine.prototype._anchor = function (audio, song, reset) {
    if (reset) this.anchors = [];
    this.anchors.push({ audio: audio, song: song, rate: this.rate });
    if (this.anchors.length > 6) this.anchors.shift();
  };
  Engine.prototype.audioAt = function (s) {
    var an = this.anchors[this.anchors.length - 1];
    return an.audio + (s - an.song) / an.rate;
  };
  Engine.prototype.songAt = function (a) {
    var an = this.anchors[this.anchors.length - 1];
    return an.song + (a - an.audio) * an.rate;
  };

  // context time of the sample that is leaving the speakers right now
  Engine.prototype.audibleTime = function () {
    var c = this.ctx;
    if (!c) return 0;
    if (c.getOutputTimestamp && typeof performance !== 'undefined') {
      var ts = c.getOutputTimestamp();
      if (ts && ts.contextTime > 0 && ts.performanceTime > 0) {
        return ts.contextTime + clamp((performance.now() - ts.performanceTime) / 1000, 0, 0.1);
      }
    }
    return c.currentTime - (c.outputLatency || 0) - (c.baseLatency || 0);
  };

  Engine.prototype.time = function () {
    if (!this.playing || !this.anchors.length) return this.pos;
    var a = this.audibleTime(), an = this.anchors[0];
    for (var i = this.anchors.length - 1; i >= 0; i--) if (this.anchors[i].audio <= a) { an = this.anchors[i]; break; }
    return clamp(an.song + Math.max(0, a - an.audio) * an.rate, 0, this.song.duration);
  };

  Engine.prototype._startVoice = function (idx, audioT, elapsed, fadeIn) {
    var n = this.song.notes[idx], c = this.ctx;
    if (this.mute[n.hand]) return null;
    var now = c.currentTime, vg = velGain(n.vel), v, self = this;
    if (this.voices.size >= MAX_VOICES) this._steal(Math.max(now, audioT));
    var smp = this.bank && this.bank.lookup[n.pitch];
    var g = c.createGain(), src, when;
    if (smp) {
      var pr = Math.pow(2, (n.pitch - smp.midi) / 12);
      var back = Math.min(ONSET_BACKOFF, smp.onset);
      // the sample's attack (buffer time smp.onset) must reach the output exactly at audioT
      when = audioT - back / pr;
      var off = smp.onset - back + elapsed * pr;
      if (when < now) { off += (now - when) * pr; when = now; if (off > smp.onset + 0.004) fadeIn = true; }
      var remain = (smp.buffer.duration - off) / pr;
      if (remain <= 0.03) return null;
      src = c.createBufferSource();
      src.buffer = smp.buffer;
      src.playbackRate.value = pr;
      var f = c.createBiquadFilter();
      f.type = 'lowpass'; f.frequency.value = brightness(n.vel, n.pitch); f.Q.value = 0;
      src.connect(f); f.connect(g);
      if (fadeIn) { g.gain.setValueAtTime(0, when); g.gain.linearRampToValueAtTime(vg, when + FADE_IN); }
      else g.gain.setValueAtTime(vg, when);
      src.start(when, off);
      v = { idx: idx, src: src, g: g, start: when, noteAudio: audioT, releaseAt: null, natEnd: when + remain };
    } else {
      // fallback when no samples could be loaded: a soft, decaying two-oscillator tone
      when = Math.max(now, audioT);
      src = c.createOscillator();
      var freq = 440 * Math.pow(2, (n.pitch - 69) / 12);
      src.type = 'triangle'; src.frequency.value = freq;
      var o2 = c.createOscillator(), g2 = c.createGain();
      o2.type = 'sine'; o2.frequency.value = freq * 2; g2.gain.value = 0.25;
      o2.connect(g2); g2.connect(g); src.connect(g);
      var decay = 1.6 - (n.pitch - 21) / 88 * 1.2;
      g.gain.setValueAtTime(0, when);
      g.gain.linearRampToValueAtTime(vg * 0.4, when + 0.004);
      g.gain.setTargetAtTime(0, when + 0.004, Math.max(0.2, decay));
      src.start(when); o2.start(when);
      src.stop(when + 8); o2.stop(when + 8);
      v = { idx: idx, src: src, g: g, start: when, noteAudio: audioT, releaseAt: null, natEnd: when + 8, osc2: o2 };
    }
    g.connect(this.bus);
    v.endAt = v.natEnd;
    src.onended = function () {
      if (self.voices.get(idx) === v) self.voices.delete(idx);
      try { src.disconnect(); g.disconnect(); } catch (e) { /* ignore */ }
    };
    var old = this.voices.get(idx);
    if (old && old.releaseAt === null) this._kill(old, when);
    this.voices.set(idx, v);
    if (this.trace) this.trace('start', idx, audioT, v);
    return v;
  };

  Engine.prototype._releaseVoice = function (v, audioT, tau) {
    var t = Math.max(audioT, v.start), stopAt = Math.min(v.natEnd, t + tau * 9);
    v.g.gain.setTargetAtTime(0, t, tau);
    v.src.stop(stopAt);
    if (v.osc2) v.osc2.stop(stopAt);
    v.releaseAt = t; v.endAt = stopAt;
    if (this.trace) this.trace('release', v.idx, audioT, v);
  };

  Engine.prototype._kill = function (v, t) {
    try {
      if (v.start >= t) { v.src.stop(t); if (v.osc2) v.osc2.stop(t); }
      else {
        v.g.gain.cancelScheduledValues(t);
        v.g.gain.setTargetAtTime(0, t, KILL_TAU);
        v.src.stop(t + KILL_TAU * 8);
        if (v.osc2) v.osc2.stop(t + KILL_TAU * 8);
      }
    } catch (e) { /* already stopped */ }
    v.releaseAt = t; v.endAt = t + KILL_TAU * 8; v.killed = true;
    if (this.trace) this.trace('kill', v.idx, t, v);
  };

  Engine.prototype._killAll = function (t) {
    var self = this;
    this.voices.forEach(function (v) { if (!v.killed) self._kill(v, t); });
    this.voices.clear();
  };

  Engine.prototype._steal = function (t) {
    var victim = null, key = null;
    this.voices.forEach(function (v, k) {
      if (victim && victim.releaseAt !== null) return;
      if (!victim || v.releaseAt !== null) { victim = v; key = k; }
    });
    if (victim) { this._kill(victim, t); this.voices.delete(key); }
  };

  // notes that are sounding at `pos` (key held or pedal) restart mid-sample at audio time a0
  Engine.prototype._startHeld = function (pos, a0) {
    var notes = this.song.notes;
    for (var i = 0; i < notes.length && notes[i].start < pos; i++) {
      var n = notes[i];
      if (n.soundEnd > pos + 1e-6) this._startVoice(i, a0, (pos - n.start) / this.rate, true);
    }
  };

  Engine.prototype._process = function (ev) {
    var v = this.voices.get(ev.n);
    if (ev.k === 1) {
      if (v && v.releaseAt === null) return;
      this._startVoice(ev.n, this.audioAt(ev.t), 0, false);
    } else if (v && v.releaseAt === null) {
      this._releaseVoice(v, this.audioAt(ev.t), ev.damp ? DAMP_TAU : releaseTau(this.song.notes[ev.n].pitch));
    }
  };

  Engine.prototype._tick = function () {
    if (!this.playing || !this.anchors.length) return;
    var c = this.ctx, now = c.currentTime, horizon = now + LOOKAHEAD, evs = this.song.events, self = this;
    this.voices.forEach(function (v, k) { if (v.endAt < now - 0.05) self.voices.delete(k); });
    for (var guard = 0; guard < 8; guard++) {
      var an = this.anchors[this.anchors.length - 1];
      var hs = an.song + (horizon - an.audio) * an.rate, lp = this.loop, limit = hs, wrap = false;
      if (lp && an.song < lp.b && hs >= lp.b) { limit = lp.b; wrap = true; }
      while (this.evIdx < evs.length && evs[this.evIdx].t < limit) { this._process(evs[this.evIdx]); this.evIdx++; }
      if (!wrap) break;
      // A-B loop: song time B (at audio aB) continues seamlessly at song time A
      var aB = this.audioAt(lp.b);
      this.voices.forEach(function (v) {
        if (v.releaseAt === null || v.releaseAt > aB) {
          if (v.releaseAt !== null) v.g.gain.cancelScheduledValues(aB);
          v.releaseAt = null;
          self._releaseVoice(v, aB, LOOP_TAU);
        }
      });
      this._anchor(aB, lp.a);
      this.evIdx = lowerBound(evs, lp.a, 't');
      this._startHeld(lp.a, aB);
      this._origStart(aB, lp.a);
      if (this.onWrap) this.onWrap(lp, aB);
    }
  };

  Engine.prototype._begin = function (pos, delay) {
    var c = this.ctx, now = c.currentTime, a0 = now + delay;
    this._killAll(now);
    this._anchor(a0, pos, true);
    this.evIdx = lowerBound(this.song.events, pos, 't');
    this._startHeld(pos, a0);
    this.playing = true;
    this._origStart(a0, pos);
    this._tick();
    if (!this.manual && !this.timer) {
      var self = this;
      this.timer = setInterval(function () { self._tick(); }, TICK_MS);
    }
  };

  // synchronous start, for callers that already resumed the context and loaded samples
  Engine.prototype.start = function (pos) {
    this.ensureCtx();
    if (pos === undefined) pos = this.pos;
    pos = clamp(pos, 0, this.song.duration);
    if (pos >= this.song.duration - 1e-3) pos = this.loop ? this.loop.a : 0;
    this.pos = pos;
    this._begin(pos, START_DELAY);
  };

  Engine.prototype.stop = function (gentle) {
    if (!this.playing) return;
    this.pos = this.time();
    this.playing = false;
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    var now = this.ctx.currentTime, self = this;
    this._origStop(now);
    if (gentle) {
      this.voices.forEach(function (v) {
        if (v.noteAudio > now) self._kill(v, now);
        else if (v.releaseAt === null || v.releaseAt > now) {
          if (v.releaseAt !== null) v.g.gain.cancelScheduledValues(now);
          self._releaseVoice(v, now, 0.5);
        }
      });
      this.voices.clear();
    } else this._killAll(now);
    this.anchors = [];
  };

  Engine.prototype.seek = function (t) {
    t = clamp(t, 0, this.song.duration);
    this.pos = t;
    if (this.playing) this._begin(t, SEEK_DELAY);
  };

  Engine.prototype.setRate = function (r) {
    r = clamp(+r || 1, MIN_RATE, MAX_RATE);
    if (r === this.rate) return;
    if (!this.playing) { this.rate = r; return; }
    var now = this.ctx.currentTime, self = this, an = this.anchors;
    // drop anchors that are not in effect yet (pending loop wrap); a pending start is simply restarted
    while (an.length > 1 && an[an.length - 1].audio > now) an.pop();
    if (an[0].audio > now && an.length === 1) { this.rate = r; this._begin(an[0].song, an[0].audio - now); return; }
    var s = this.songAt(now);
    this.voices.forEach(function (v, k) {
      if (v.noteAudio > now) { self._kill(v, now); self.voices.delete(k); }      // not sounding yet: rescheduled below
      else if (v.releaseAt !== null && v.releaseAt > now && !v.killed) {          // release in the future: rescheduled below
        v.g.gain.cancelScheduledValues(v.releaseAt);
        v.src.stop(v.natEnd);
        if (v.osc2) v.osc2.stop(v.natEnd);
        v.releaseAt = null; v.endAt = v.natEnd;
      }
    });
    this.rate = r;
    this._anchor(now, s);
    this.evIdx = lowerBound(this.song.events, s, 't');
    if (this.origActive()) this._origStart(now + SEEK_DELAY, s + SEEK_DELAY * r);
    else this._origStop(now);
    this._tick();
  };

  Engine.prototype.setLoop = function (a, b) {
    if (a === null || a === undefined || b === null || b === undefined || !(b - a > 0.05)) { this.loop = null; return; }
    this.loop = { a: clamp(a, 0, this.song.duration), b: clamp(b, 0, this.song.duration) };
  };

  Engine.prototype.setHandMuted = function (hand, muted) {
    this.mute[hand] = !!muted;
    if (muted && this.ctx) {
      var now = this.ctx.currentTime, self = this;
      this.voices.forEach(function (v, k) {
        if (self.song.notes[v.idx].hand === hand) { self._kill(v, now); self.voices.delete(k); }
      });
    }
  };

  // call once per frame; returns true when the end was reached
  Engine.prototype.update = function () {
    if (this.playing && !this.loop && this.time() >= this.song.duration - 1e-4) {
      this.stop(true);
      this.pos = this.song.duration;
      if (this.onEnded) this.onEnded();
      return true;
    }
    return false;
  };

  Engine.prototype.destroy = function () {
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
    this.playing = false;
    if (this.ctx) {
      try { this._origStop(this.ctx.currentTime); this._killAll(this.ctx.currentTime); } catch (e) { /* ignore */ }
      if (this.ownCtx && this.ctx.close) { try { this.ctx.close(); } catch (e2) { /* ignore */ } }
    }
    this.ctx = null; this.bus = null;
  };

  // ======================================================================== UI
  var BLACK = [0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0];
  var BLACK_OFF = { 1: -0.12, 3: 0.12, 6: -0.16, 8: 0, 10: 0.16 };
  function isBlack(p) { return BLACK[p % 12] === 1; }

  var ICONS = {
    play: '<svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M8 5.6v12.8c0 .8.9 1.3 1.6.9l10.2-6.4c.6-.4.6-1.3 0-1.7L9.6 4.7C8.9 4.3 8 4.8 8 5.6z"/></svg>',
    pause: '<svg viewBox="0 0 24 24" aria-hidden="true"><rect fill="currentColor" x="6.5" y="5" width="4" height="14" rx="1.3"/><rect fill="currentColor" x="13.5" y="5" width="4" height="14" rx="1.3"/></svg>',
    back: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 12a8 8 0 1 0 2.4-5.7"/><path d="M4 4v4.5h4.5"/><text x="12" y="15.2" fill="currentColor" stroke="none" font-size="7.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, system-ui, sans-serif">5</text></svg>',
    fwd: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M20 12a8 8 0 1 1-2.4-5.7"/><path d="M20 4v4.5h-4.5"/><text x="12" y="15.2" fill="currentColor" stroke="none" font-size="7.5" font-weight="700" text-anchor="middle" font-family="Segoe UI, system-ui, sans-serif">5</text></svg>',
    loop: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M17 3l3 3-3 3"/><path d="M4 11V9a3 3 0 0 1 3-3h13"/><path d="M7 21l-3-3 3-3"/><path d="M20 13v2a3 3 0 0 1-3 3H4"/></svg>',
    pedal: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M9 4h6l2 11H7z"/><path d="M5 19h14"/></svg>',
    minus: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 12h12"/></svg>',
    plus: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M6 12h12M12 6v12"/></svg>',
    palette: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M12 3a9 9 0 1 0 0 18c1.1 0 1.8-.9 1.8-1.9 0-.5-.2-.9-.5-1.3-.3-.3-.5-.8-.5-1.3 0-1 .8-1.8 1.8-1.8H17a4 4 0 0 0 4-4c0-4.3-4-7.7-9-7.7z"/><circle cx="7.5" cy="11" r="1.2" fill="currentColor"/><circle cx="10.5" cy="7.2" r="1.2" fill="currentColor"/><circle cx="15" cy="7.5" r="1.2" fill="currentColor"/></svg>',
    expand: '<svg viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M4 9V5a1 1 0 0 1 1-1h4M15 4h4a1 1 0 0 1 1 1v4M20 15v4a1 1 0 0 1-1 1h-4M9 20H5a1 1 0 0 1-1-1v-4"/></svg>'
  };

  function fmtTime(t) {
    t = Math.max(0, t || 0);
    var m = Math.floor(t / 60), s = Math.floor(t % 60);
    return m + ':' + (s < 10 ? '0' : '') + s;
  }
  function esc(s) { return String(s).replace(/[&<>"']/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]; }); }

  function parseColor(str, fallback) {
    str = (str || '').trim();
    var m = /^#([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(str);
    if (m) {
      var h = m[1];
      if (h.length === 3) h = h[0] + h[0] + h[1] + h[1] + h[2] + h[2];
      return [parseInt(h.slice(0, 2), 16), parseInt(h.slice(2, 4), 16), parseInt(h.slice(4, 6), 16)];
    }
    m = /rgba?\(\s*([\d.]+)[ ,]+([\d.]+)[ ,]+([\d.]+)/i.exec(str);
    if (m) return [+m[1], +m[2], +m[3]];
    return fallback;
  }
  function rgba(c, a) { return 'rgba(' + Math.round(c[0]) + ',' + Math.round(c[1]) + ',' + Math.round(c[2]) + ',' + a + ')'; }
  function mix(c, d, t) { return [c[0] + (d[0] - c[0]) * t, c[1] + (d[1] - c[1]) * t, c[2] + (d[2] - c[2]) * t]; }

  function rr(g, x, y, w, h, r) {
    r = Math.max(0, Math.min(r, w / 2, h / 2));
    g.moveTo(x + r, y);
    g.arcTo(x + w, y, x + w, y + h, r);
    g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r);
    g.arcTo(x, y, x + w, y, r);
    g.closePath();
  }

  function el(tag, cls, html) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (html !== undefined) e.innerHTML = html;
    return e;
  }

  // ======================================================================== designs
  // A design is data; the Renderer turns it into cached gradients and sprites.
  //   bg: three stops (top, middle, just above the keys); haze: glow above the keys
  //   note: gradient | flat | glass | neon;  keys: ivory | dark | paper
  //   fx: sparks | embers | stars | none (particles when a note starts)
  var THEMES = [
    // Recital: a walnut concert hall, gold-leaf right hand, claret-velvet left hand, ivory keys
    // under a felt strip; no particles, hardly any glow
    { id: 'recital', name: 'Recital', bg: ['#0d0906', '#130d09', '#22170f'], haze: ['#d4ae5f', 0.07],
      R: '#d6b05c', L: '#b4506a', note: 'flat', radius: 2, glow: 0.18, beam: 0.08,
      hit: ['#c9a45c', '#c9a45c'], keys: 'paper', fx: 'none', felt: '#5e1a26', line: '#e9dcbc', lanes: 0.03,
      bars: 0.07, vignette: 0.38, text: '#f1e7d0', muted: '#b2a284' },
    { id: 'aurora', name: 'Aurora', bg: ['#0a0c16', '#0d0f21', '#1b1636'], haze: ['#7c5cff', 0.16],
      R: '#f5a524', L: '#22d3ee', note: 'gradient', radius: 5, glow: 1, beam: 0.32,
      hit: ['#7c5cff', '#22d3ee'], keys: 'ivory', fx: 'sparks', line: '#ffffff', lanes: 0.035,
      bars: 0.07, vignette: 0.25, text: '#eef0ff', muted: '#9aa0c3' },
    { id: 'neon', name: 'Neon', bg: ['#04010b', '#07021a', '#160530'], haze: ['#ff2bd6', 0.2],
      R: '#ff3dd8', L: '#29ffb4', note: 'neon', radius: 4, glow: 1.5, beam: 0.42,
      hit: ['#ff3dd8', '#29ffb4'], keys: 'dark', fx: 'sparks', line: '#b06cff', lanes: 0.05,
      grid: 0.05, bars: 0.1, vignette: 0.45, text: '#ffffff', muted: '#c4a8e6' },
    { id: 'classic', name: 'Classic', bg: ['#15171c', '#191b21', '#22252d'], haze: ['#ffffff', 0.04],
      R: '#78c850', L: '#4a90e2', note: 'flat', radius: 3, glow: 0.35, beam: 0.18,
      hit: ['#d0d4de', '#d0d4de'], keys: 'ivory', fx: 'none', felt: '#7a1c26', line: '#ffffff',
      lanes: 0.05, bars: 0.08, vignette: 0, text: '#f2f3f5', muted: '#a3a8b4' },
    { id: 'midnight', name: 'Midnight', bg: ['#01030b', '#030a1e', '#0c1f4a'], haze: ['#38bdf8', 0.16],
      R: '#7dd3fc', L: '#c4b5fd', note: 'glass', radius: 6, glow: 1.1, beam: 0.3,
      hit: ['#38bdf8', '#c4b5fd'], keys: 'ivory', fx: 'stars', stars: 150, line: '#9cc9ff',
      lanes: 0.03, bars: 0.06, vignette: 0.4, text: '#eaf4ff', muted: '#93a9c9' },
    // Sunset and Cyberpunk use the "lux" renderer (see _buildLux): shaded, softly
    // glowing notes, fine sparks and mist, a lit keyboard
    { id: 'sunset', name: 'Sunset', bg: ['#050207', '#0f0511', '#2a0b1d'], haze: ['#ff5a36', 0.2],
      R: '#f8aa4e', L: '#f2608c', note: 'lux', radius: 5, glow: 0.85, beam: 0.16,
      hit: ['#ffb45e', '#ff6b93'], keys: 'ivory', fx: 'lux', line: '#ffd0b0', lanes: 0.045,
      bars: 0.06, vignette: 0.55, text: '#fff1e8', muted: '#d9a8a0',
      lux: { keyR: '#ffa64a', keyL: '#ff5c8d', glowR: '#ff9a3d', glowL: '#ff4d86', spark: '#fff2de',
             smoke: ['#ff6038', '#c42a6a', 0.16], pools: 0.07, stars: 120, felt: '#2b0b17', bed: '#070305',
             ivory: ['#5e5148', '#d8cdbf', '#f0e8dc', '#e0d5c6', '#f7f0e6', '#c3b5a3', '#8c7f70'],
             ebony: ['#0a0608', '#18101a', '#2e2329', '#1c1418', '#0b0709'], label: '#7d6f62' } },
    { id: 'cyberpunk', name: 'Cyberpunk', bg: ['#010205', '#03060d', '#0a1424'], haze: ['#2f6dff', 0.2],
      R: '#d3dff5', L: '#7891c4', note: 'lux', radius: 5, glow: 0.85, beam: 0.16,
      hit: ['#d2e3ff', '#7f9fda'], keys: 'ivory', fx: 'lux', line: '#a8c4ff', lanes: 0.045,
      bars: 0.06, vignette: 0.55, text: '#eef3ff', muted: '#9aa8c0',
      lux: { keyR: '#a9c8ff', keyL: '#4f74c0', glowR: '#86b4ff', glowL: '#3d6bdc', spark: '#eef5ff',
             smoke: ['#2c63ff', '#6a86b8', 0.15], pools: 0.07, stars: 120, felt: '#0a1220', bed: '#020306',
             ivory: ['#4a515c', '#cdd4de', '#e8edf4', '#d5dce6', '#f3f6fb', '#aab4c2', '#757f8f'],
             ebony: ['#05070b', '#111621', '#262e3d', '#151a25', '#06080c'], label: '#6c7686' } },
    { id: 'mono', name: 'Mono', bg: ['#080808', '#0c0c0c', '#151515'], haze: ['#ffffff', 0.05],
      R: '#f4f4f5', L: '#8d8d96', note: 'flat', radius: 2, glow: 0.45, beam: 0.16,
      hit: ['#ffffff', '#ffffff'], keys: 'dark', fx: 'none', line: '#ffffff', lanes: 0.03,
      bars: 0.06, vignette: 0.3, text: '#ffffff', muted: '#a1a1aa' },
    { id: 'paper', name: 'Paper', light: true, bg: ['#f7f2e8', '#f3ecdf', '#e9dfcb'], haze: ['#b45309', 0.08],
      R: '#c2410c', L: '#1d4ed8', note: 'flat', radius: 3, glow: 0.25, beam: 0.14,
      hit: ['#7c2d12', '#1e3a8a'], keys: 'paper', fx: 'none', line: '#3b2f22', lanes: 0.06,
      bars: 0.12, vignette: 0, text: '#1f1a14', muted: '#6b5d4d' },
    { id: 'galaxy', name: 'Galaxy', bg: ['#020108', '#06031a', '#140a38'], haze: ['#a855f7', 0.18],
      R: '#f472b6', L: '#60a5fa', note: 'glass', radius: 6, glow: 1.3, beam: 0.34,
      hit: ['#f472b6', '#60a5fa'], keys: 'ivory', fx: 'stars', stars: 320, nebula: true,
      line: '#c7b8ff', lanes: 0.025, bars: 0.05, vignette: 0.5, text: '#f5f0ff', muted: '#b4a8d6' }
  ];
  function themeById(id) {
    if (id && typeof id === 'object') return id;
    for (var i = 0; i < THEMES.length; i++) if (THEMES[i].id === id) return THEMES[i];
    return THEMES[0];
  }

  var NOTE_NAMES = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
  function noteName(p) { return NOTE_NAMES[p % 12] + (Math.floor(p / 12) - 1); }

  function mulberry32(a) {
    return function () {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function makeCanvas(w, h) {
    w = Math.max(1, Math.round(w)); h = Math.max(1, Math.round(h));
    if (typeof OffscreenCanvas !== 'undefined') return new OffscreenCanvas(w, h);
    var c = document.createElement('canvas'); c.width = w; c.height = h; return c;
  }

  // soft glow sprite: a blurred rounded rect (stretched over a note) or a round dot
  function glowSprite(color, round) {
    var s = 96, m = 30, c = makeCanvas(s, s), x = c.getContext('2d');
    if (round) {
      var rg = x.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
      rg.addColorStop(0, rgba(mix(color, [255, 255, 255], 0.75), 1));
      rg.addColorStop(0.18, rgba(mix(color, [255, 255, 255], 0.3), 0.9));
      rg.addColorStop(0.45, rgba(color, 0.32));
      rg.addColorStop(1, rgba(color, 0));
      x.fillStyle = rg; x.fillRect(0, 0, s, s);
    } else {
      x.shadowColor = rgba(color, 1); x.shadowBlur = m * 0.75;
      x.fillStyle = rgba(color, 0.85);
      x.beginPath(); rr(x, m, m, s - 2 * m, s - 2 * m, 8); x.fill();
    }
    return { img: c, margin: round ? 0 : m, size: s };
  }

  var KEYS = {
    ivory: { bed: '#05060c', white: ['#d6d9e8', '#f3f4fb', '#eceef8', '#c9cde0'], black: ['#1b1e2c', '#2c3044', '#3a3f57'], sep: null, shine: 0.13, label: '#5b6078' },
    dark: { bed: '#000000', white: ['#1c1d24', '#262833', '#22242e', '#17181e'], black: ['#050507', '#0d0d12', '#18181f'], sep: 'rgba(255,255,255,0.10)', shine: 0.08, label: '#8a8ea6' },
    paper: { bed: '#b9ab92', white: ['#efe8da', '#fffdf8', '#fbf6ec', '#e2d8c5'], black: ['#2a241d', '#3a3229', '#4a4034'], sep: null, shine: 0.12, label: '#8a7a64' }
  };

  // ------------------------------------------------------------------------ lux sprites
  // Everything is drawn once at device resolution (sizes below are device pixels)
  // into one atlas. Notes are 3-slice sprites: a top cap, a middle row stretched to
  // the note's length and a bottom cap, so a note of any length keeps crisp, shaded
  // ends. A sprite: {c: canvas, cap: rows per cap, m: clear margin, ov: overlap of
  // the middle slice into the caps (opaque bodies; 0 for additive glows)}.
  var RGB_W = [255, 255, 255], RGB_K = [0, 0, 0];

  function luxBody(c, wD, rD, on, pr) {
    var m = 2, st = 3, cap = m + Math.ceil(rD) + st, cw = Math.ceil(wD) + 2 * m, ch = 2 * cap + 4, sh = ch - 2 * m;
    var cv = makeCanvas(cw, ch), x = cv.getContext('2d');
    // a soft cylinder across the note: shaded edges, a lit core a little left of centre
    var gr = x.createLinearGradient(m, 0, m + wD, 0);
    gr.addColorStop(0, rgba(mix(c, RGB_K, on ? 0.12 : 0.36), 1));
    gr.addColorStop(0.14, rgba(mix(c, RGB_W, on ? 0.2 : 0), 1));
    gr.addColorStop(0.4, rgba(mix(c, RGB_W, on ? 0.44 : 0.13), 1));
    gr.addColorStop(0.62, rgba(mix(c, RGB_W, on ? 0.3 : 0.06), 1));
    gr.addColorStop(0.86, rgba(mix(c, RGB_K, on ? 0 : 0.12), 1));
    gr.addColorStop(1, rgba(mix(c, RGB_K, on ? 0.2 : 0.4), 1));
    x.beginPath(); rr(x, m, m, wD, sh, rD); x.fillStyle = gr; x.fill();
    // light on the leading (bottom) edge, a faint sheen on the top one
    x.save(); x.clip();
    var e = rD + st, lb = x.createLinearGradient(0, ch - m - e, 0, ch - m);
    lb.addColorStop(0, 'rgba(255,255,255,0)'); lb.addColorStop(1, 'rgba(255,255,255,' + (on ? 0.34 : 0.15) + ')');
    x.fillStyle = lb; x.fillRect(0, ch - m - e, cw, e);
    var tb = x.createLinearGradient(0, m, 0, m + e);
    tb.addColorStop(0, 'rgba(255,255,255,' + (on ? 0.2 : 0.09) + ')'); tb.addColorStop(1, 'rgba(255,255,255,0)');
    x.fillStyle = tb; x.fillRect(0, m, cw, e);
    x.restore();
    // a fine inner bevel and a crisp, slightly darker silhouette
    var lw = Math.max(1, pr * 0.7), ins = 0.5 + lw;
    x.lineWidth = lw; x.strokeStyle = 'rgba(255,255,255,' + (on ? 0.3 : 0.14) + ')';
    x.beginPath(); rr(x, m + ins, m + ins, wD - 2 * ins, sh - 2 * ins, Math.max(0, rD - ins)); x.stroke();
    x.lineWidth = 1; x.strokeStyle = rgba(mix(c, RGB_K, 0.62), on ? 0.3 : 0.5);
    x.beginPath(); rr(x, m + 0.5, m + 0.5, wD - 1, sh - 1, Math.max(0, rD - 0.5)); x.stroke();
    return { c: cv, cap: cap, m: m, ov: 2 };
  }

  // the halo around a note (drawn additively, under the bodies); the straight part
  // of each cap is longer than the blur, so the middle row is a long note's profile
  function luxGlow(c, wD, rD, gm) {
    var st = Math.ceil(gm * 1.25), cap = gm + Math.ceil(rD) + st, cw = Math.ceil(wD) + 2 * gm, ch = 2 * cap + 4;
    var cv = makeCanvas(cw, ch), x = cv.getContext('2d');
    x.shadowColor = rgba(c, 1); x.shadowBlur = gm * 0.75;
    x.fillStyle = rgba(c, 1);
    x.beginPath(); rr(x, gm, gm, wD, ch - 2 * gm, rD); x.fill();
    return { c: cv, cap: cap, m: gm, ov: 0 };
  }

  // round light: stops [position, mix towards white, alpha]
  function luxRadial(c, size, stops) {
    var cv = makeCanvas(size, size), x = cv.getContext('2d'), h = size / 2;
    var gr = x.createRadialGradient(h, h, 0, h, h, h);
    for (var i = 0; i < stops.length; i++) gr.addColorStop(stops[i][0], rgba(mix(c, RGB_W, stops[i][1]), stops[i][2]));
    x.fillStyle = gr; x.fillRect(0, 0, size, size);
    return { c: cv, cap: 0, m: 0, ov: 0 };
  }

  // a soft shaft of light rising from a pressed key
  function luxBeam(c) {
    var w = 48, h = 192, cv = makeCanvas(w, h), x = cv.getContext('2d'), cc = mix(c, RGB_W, 0.2);
    var hg = x.createLinearGradient(0, 0, w, 0);
    [[0, 0], [0.18, 0.04], [0.34, 0.28], [0.5, 1], [0.66, 0.28], [0.82, 0.04], [1, 0]].forEach(function (s) { hg.addColorStop(s[0], rgba(cc, s[1])); });
    x.fillStyle = hg; x.fillRect(0, 0, w, h);
    x.globalCompositeOperation = 'destination-in';
    var vg = x.createLinearGradient(0, 0, 0, h);
    vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(0.45, 'rgba(0,0,0,0.12)'); vg.addColorStop(0.82, 'rgba(0,0,0,0.5)'); vg.addColorStop(1, 'rgba(0,0,0,1)');
    x.fillStyle = vg; x.fillRect(0, 0, w, h);
    return { c: cv, cap: 0, m: 0, ov: 0 };
  }

  // sprites stacked into one canvas with clear gutters: {img, name: {sx, sy, sw, sh, cap, m, ov}}
  function packAtlas(items) {
    var names = Object.keys(items), w = 1, h = 2, i, s;
    for (i = 0; i < names.length; i++) { s = items[names[i]]; w = Math.max(w, s.c.width); h += s.c.height + 4; }
    var A = makeCanvas(w + 4, h), x = A.getContext('2d'), y = 2, out = {};
    for (i = 0; i < names.length; i++) {
      s = items[names[i]];
      x.drawImage(s.c, 2, y);
      out[names[i]] = { sx: 2, sy: y, sw: s.c.width, sh: s.c.height, cap: s.cap, m: s.m, ov: s.ov };
      y += s.c.height + 4;
    }
    out.img = A;
    if (A.transferToImageBitmap) { try { out.img = A.transferToImageBitmap(); } catch (e) { /* keep the canvas */ } }
    return out;
  }

  // smoky haze for the background: smooth value noise, thicker towards the keys
  function luxSmoke(w, h, seed, ca, cb, amt) {
    var r = mulberry32(seed), cv = makeCanvas(w, h), x = cv.getContext('2d'), img = x.createImageData ? x.createImageData(w, h) : null;
    if (!img || !img.data) return cv;
    function lattice(gw, gh, k) { var a = new Float32Array((gw + 2) * (gh + 2)); for (var i = 0; i < a.length; i++) a[i] = r(); return { a: a, gw: gw + 2, fx: gw / w, fy: gh / h, k: k }; }
    function sm(t) { return t * t * (3 - 2 * t); }
    function val(L, px, py) {
      var fx = px * L.fx, fy = py * L.fy, ix = Math.floor(fx), iy = Math.floor(fy), tx = sm(fx - ix), ty = sm(fy - iy), a = L.a, gw = L.gw;
      var top = a[iy * gw + ix] + (a[iy * gw + ix + 1] - a[iy * gw + ix]) * tx;
      var bot = a[(iy + 1) * gw + ix] + (a[(iy + 1) * gw + ix + 1] - a[(iy + 1) * gw + ix]) * tx;
      return top + (bot - top) * ty;
    }
    var oct = [lattice(5, 3, 0.5), lattice(11, 6, 0.3), lattice(23, 13, 0.2)], hue = lattice(3, 2, 1), d = img.data;
    for (var py = 0; py < h; py++) {
      var fall = 0.12 + 0.88 * Math.pow(py / h, 1.6);
      for (var px = 0; px < w; px++) {
        var n = 0;
        for (var o = 0; o < 3; o++) n += val(oct[o], px, py) * oct[o].k;
        var v = clamp((n - 0.4) / 0.42, 0, 1); v = v * v * (3 - 2 * v);
        var c = mix(ca, cb, sm(val(hue, px, py))), i = (py * w + px) * 4;
        d[i] = c[0]; d[i + 1] = c[1]; d[i + 2] = c[2]; d[i + 3] = Math.round(255 * clamp(v * fall * amt, 0, 1));
      }
    }
    x.putImageData(img, 0, 0);
    return cv;
  }

  // a tile of 0..2 grey levels, added over the background so its dark gradients never band
  function ditherTile(seed) {
    var n = 64, cv = makeCanvas(n, n), x = cv.getContext('2d'), img = x.createImageData ? x.createImageData(n, n) : null, r = mulberry32(seed);
    if (!img || !img.data) return null;
    for (var i = 0; i < img.data.length; i += 4) { var v = Math.floor(r() * 3); img.data[i] = img.data[i + 1] = img.data[i + 2] = v; img.data[i + 3] = 255; }
    x.putImageData(img, 0, 0);
    return cv;
  }

  // rectangle with square top corners and rounded bottom ones (a white key)
  function rrBottom(g, x, y, w, h, r) {
    r = Math.max(0, Math.min(r, w / 2, h / 2));
    g.moveTo(x, y); g.lineTo(x + w, y);
    g.arcTo(x + w, y + h, x, y + h, r);
    g.arcTo(x, y + h, x, y, r);
    g.closePath();
  }

  // ------------------------------------------------------------------------ Renderer
  // Draws the falling-notes view for song time t. No DOM, clock or audio: the live
  // player calls draw() every display frame, the video exporter once per video frame.
  // Deterministic for a given sequence of (t, dt): particles use a seeded RNG.
  function Renderer(canvas, song, opts) {
    this.canvas = canvas;
    this.g = canvas.getContext('2d', { alpha: false });
    this.song = song;
    this.o = { theme: 'aurora', fall: 3.0, labels: 'off', range: 'full', particles: true, bars: true,
               pedal: true, firstBar: 1, title: '', subtitle: '', titleCard: false, progress: false,
               watermark: '', reduced: false };
    this.W = 0; this.H = 0; this.pr = 1;
    this.particles = []; this.lastT = -1; this.dirty = true;
    this.keyHand = new Array(128); this.keyStart = new Float64Array(128); this.keyVel = new Float32Array(128);
    this.set(opts || {});
  }

  Renderer.prototype.set = function (o) {
    for (var k in o) if (Object.prototype.hasOwnProperty.call(o, k) && o[k] !== undefined) this.o[k] = o[k];
    this.T = themeById(this.o.theme);
    this.dirty = true;
    return this;
  };

  // css size + device pixel ratio (the canvas gets W*pr x H*pr pixels)
  Renderer.prototype.setSize = function (W, H, pr) {
    this.W = Math.max(50, W); this.H = Math.max(50, H); this.pr = pr || 1;
    var cw = Math.round(this.W * this.pr), ch = Math.round(this.H * this.pr);
    if (this.canvas.width !== cw) this.canvas.width = cw;
    if (this.canvas.height !== ch) this.canvas.height = ch;
    this.dirty = true;
  };

  Renderer.prototype.pps = function () {
    if (this.dirty) this._build();
    return this.P;
  };
  Renderer.prototype.reset = function () { this.particles = []; this.lastT = -1; };

  Renderer.prototype._range = function () {
    var lo = 21, hi = 108, notes = this.song.notes, i;
    if (this.o.range === 'fit' && notes.length) {
      lo = 108; hi = 21;
      for (i = 0; i < notes.length; i++) { if (notes[i].pitch < lo) lo = notes[i].pitch; if (notes[i].pitch > hi) hi = notes[i].pitch; }
      lo = Math.max(21, lo - 2); hi = Math.min(108, hi + 2);
      while (lo > 21 && (isBlack(lo) || lo % 12 !== 0 && lo % 12 !== 5)) lo--;   // start at C or F
      while (hi < 108 && (isBlack(hi) || hi % 12 !== 11 && hi % 12 !== 4)) hi++;  // end at B or E
      var whites = function () { var n = 0; for (var p = lo; p <= hi; p++) if (!isBlack(p)) n++; return n; };
      for (var guard = 0; whites() < 22 && guard < 40; guard++) { if (lo > 21) lo--; if (hi < 108) hi++; }
      while (lo > 21 && isBlack(lo)) lo--;
      while (hi < 108 && isBlack(hi)) hi++;
    }
    return [lo, hi];
  };

  Renderer.prototype._build = function () {
    this.dirty = false;
    var T = this.T, W = this.W, H = this.H, pr = this.pr, g = this.g, i, p;
    var S = this.S = clamp(Math.min(W, H * 16 / 9) / 1600, 0.55, 2.4);
    var rng = this._range(), lo = rng[0], hi = rng[1], nWhite = 0;
    for (p = lo; p <= hi; p++) if (!isBlack(p)) nWhite++;
    this.lo = lo; this.hi = hi;
    var ww = this.whiteW = W / nWhite, bw = ww * 0.62, wi = 0;
    this.kx = new Float32Array(128).fill(-1e4); this.kw = new Float32Array(128);
    for (p = lo; p <= hi; p++) {
      if (!isBlack(p)) { this.kx[p] = wi * ww; this.kw[p] = ww; wi++; }
      else { this.kx[p] = wi * ww - bw / 2 + (BLACK_OFF[p % 12] || 0) * bw; this.kw[p] = bw; }
    }
    var portrait = H > W;
    this.kbH = Math.round(clamp(ww * (portrait ? 6.2 : 5.2), 48, H * (portrait ? 0.16 : 0.22)));
    this.hitY = H - this.kbH;
    this.P = this.hitY / clamp(+this.o.fall || 3, 0.6, 12);
    this.minH = Math.max(3, 4 * S);
    this.C = { R: parseColor(T.R, [245, 165, 36]), L: parseColor(T.L, [34, 211, 238]),
               h1: parseColor(T.hit[0]), h2: parseColor(T.hit[1]), haze: parseColor(T.haze[0]),
               line: parseColor(T.line || '#ffffff'), text: parseColor(T.text), muted: parseColor(T.muted) };
    var C = this.C, K = this.K = KEYS[T.keys] || KEYS.ivory;
    this.font = '"Segoe UI Variable Display","Segoe UI",Inter,system-ui,sans-serif';
    if (T.lux) { this._buildLux(); return; }

    // background layer (device pixels)
    var bg = this.bgLayer = makeCanvas(W * pr, H * pr), b = bg.getContext('2d');
    b.setTransform(pr, 0, 0, pr, 0, 0);
    var lg = b.createLinearGradient(0, 0, 0, this.hitY);
    lg.addColorStop(0, T.bg[0]); lg.addColorStop(0.62, T.bg[1]); lg.addColorStop(1, T.bg[2]);
    b.fillStyle = lg; b.fillRect(0, 0, W, H);
    var r0 = mulberry32(99173);
    if (T.nebula) {
      b.globalCompositeOperation = 'lighter';
      [[0.22, 0.25, C.L, 0.16], [0.75, 0.18, C.R, 0.14], [0.55, 0.55, [168, 85, 247], 0.12], [0.1, 0.7, C.R, 0.08]].forEach(function (nb) {
        var rad = Math.max(W, H) * (0.35 + r0() * 0.15), cx = nb[0] * W, cy = nb[1] * H;
        var gg = b.createRadialGradient(cx, cy, 0, cx, cy, rad);
        gg.addColorStop(0, rgba(nb[2], nb[3])); gg.addColorStop(1, rgba(nb[2], 0));
        b.fillStyle = gg; b.fillRect(0, 0, W, H);
      });
      b.globalCompositeOperation = 'source-over';
    }
    this.stars = [];
    if (T.stars) {
      var ns = Math.round(T.stars * (W * H) / (1600 * 900));
      for (i = 0; i < ns; i++) {
        var sx = r0() * W, sy = r0() * this.hitY, sz = (0.4 + r0() * r0() * 1.6) * S, sa = 0.25 + r0() * 0.6;
        if (r0() < 0.12) this.stars.push({ x: sx, y: sy, s: sz * 1.4, a: sa, w: 0.6 + r0() * 2.2, ph: r0() * 6.28 });
        else { b.fillStyle = 'rgba(255,255,255,' + sa.toFixed(3) + ')'; b.fillRect(sx, sy, sz, sz); }
      }
    }
    if (T.grid) {
      b.fillStyle = rgba(C.line, T.grid);
      var step = ww * 3.5;
      for (var gy = this.hitY; gy > 0; gy -= step) b.fillRect(0, Math.round(gy), W, 1);
    }
    if (T.lanes) {   // lanes at every C and F
      b.fillStyle = rgba(C.line, T.lanes);
      for (p = lo; p <= hi; p++) if (p % 12 === 0 || p % 12 === 5) b.fillRect(Math.round(this.kx[p]), 0, Math.max(1, S), this.hitY);
    }
    var hz = b.createLinearGradient(0, this.hitY - H * 0.35, 0, this.hitY);
    hz.addColorStop(0, rgba(C.haze, 0)); hz.addColorStop(1, rgba(C.haze, T.haze[1]));
    b.fillStyle = hz; b.fillRect(0, this.hitY - H * 0.35, W, H * 0.35);
    if (T.vignette) {
      var vg = b.createRadialGradient(W / 2, this.hitY * 0.55, Math.min(W, H) * 0.3, W / 2, this.hitY * 0.55, Math.max(W, H) * 0.85);
      vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, 'rgba(0,0,0,' + T.vignette + ')');
      b.fillStyle = vg; b.fillRect(0, 0, W, this.hitY);
    }

    // per hand x key type: note skins (gradients over [0, w]), glow sprites, beams
    var self = this;
    this.skin = {};
    ['R', 'L'].forEach(function (h) {
      [false, true].forEach(function (black) {
        var c = black ? mix(C[h], [0, 0, 0], T.light ? 0.18 : 0.24) : C[h];
        var w = black ? bw : ww, sk = { c: c, r: Math.min(T.radius * S, w * 0.4) };
        var gr = function (lift) {
          var q = g.createLinearGradient(0, 0, w, 0);
          q.addColorStop(0, rgba(mix(c, [255, 255, 255], 0.22 + lift), 1));
          q.addColorStop(0.45, rgba(mix(c, [255, 255, 255], lift), 1));
          q.addColorStop(1, rgba(mix(c, [0, 0, 0], 0.22 - lift * 0.5), 1));
          return q;
        };
        if (T.note === 'gradient') { sk.fill = gr(0); sk.on = gr(0.3); sk.edge = rgba(mix(c, [0, 0, 0], 0.5), 0.6); }
        else if (T.note === 'flat') { sk.fill = rgba(c, 1); sk.on = rgba(mix(c, [255, 255, 255], T.light ? 0.18 : 0.3), 1); sk.edge = rgba(mix(c, [0, 0, 0], 0.45), T.light ? 0.5 : 0.7); }
        else if (T.note === 'glass') { sk.fill = rgba(c, 0.42); sk.on = rgba(mix(c, [255, 255, 255], 0.2), 0.78); sk.edge = rgba(mix(c, [255, 255, 255], 0.45), 0.95); sk.shine = true; }
        else { sk.fill = rgba(mix(c, [0, 0, 0], 0.72), 0.92); sk.on = rgba(mix(c, [0, 0, 0], 0.25), 0.95); sk.edge = rgba(mix(c, [255, 255, 255], 0.15), 1); sk.neon = true; }
        self.skin[h + (black ? 'b' : 'w')] = sk;
      });
      self.skin['glow' + h] = glowSprite(C[h], false);
      self.skin['dot' + h] = glowSprite(C[h], true);
      var bm = g.createLinearGradient(0, self.hitY - 90 * S, 0, self.hitY);
      bm.addColorStop(0, rgba(C[h], 0)); bm.addColorStop(1, rgba(C[h], T.beam));
      self.skin['beam' + h] = bm;
      var pw = g.createLinearGradient(0, self.hitY, 0, H);
      pw.addColorStop(0, rgba(mix(C[h], [255, 255, 255], 0.2), 1)); pw.addColorStop(1, rgba(mix(C[h], [0, 0, 0], 0.18), 1));
      self.skin['kw' + h] = pw;
      var pb = g.createLinearGradient(0, self.hitY, 0, self.hitY + self.kbH * 0.63);
      pb.addColorStop(0, rgba(mix(C[h], [0, 0, 0], 0.38), 1)); pb.addColorStop(1, rgba(mix(C[h], [0, 0, 0], 0.05), 1));
      self.skin['kb' + h] = pb;
    });
    this.skin.dotW = glowSprite([255, 255, 255], true);
    var wk = g.createLinearGradient(0, this.hitY, 0, H);
    wk.addColorStop(0, K.white[0]); wk.addColorStop(0.08, K.white[1]); wk.addColorStop(0.92, K.white[2]); wk.addColorStop(1, K.white[3]);
    this.gWhite = wk;
    var bk = g.createLinearGradient(0, this.hitY, 0, this.hitY + this.kbH * 0.63);
    bk.addColorStop(0, K.black[0]); bk.addColorStop(0.85, K.black[1]); bk.addColorStop(1, K.black[2]);
    this.gBlack = bk;
    var hl = g.createLinearGradient(0, 0, W, 0);
    hl.addColorStop(0, rgba(C.h1, 0.95)); hl.addColorStop(1, rgba(C.h2, 0.95));
    this.gHit = hl;
    var ks = g.createLinearGradient(0, this.hitY, 0, this.hitY + 12 * S);
    ks.addColorStop(0, 'rgba(0,0,0,0.45)'); ks.addColorStop(1, 'rgba(0,0,0,0)');
    this.gShade = ks;
    this.font = '"Segoe UI Variable Display","Segoe UI",Inter,system-ui,sans-serif';
  };

  Renderer.prototype.draw = function (t, dt, info) {
    if (this.dirty || !this.bgLayer) this._build();
    if (this.T.lux) return this._drawLux(t, dt, info);
    var g = this.g, T = this.T, C = this.C, S = this.S, W = this.W, H = this.H, P = this.P, hitY = this.hitY;
    var song = this.song, o = this.o, i, n, p;
    var spawn = o.particles && T.fx !== 'none' && !o.reduced && (!info || info.spawn !== false) && dt > 0 && dt < 0.25;
    g.setTransform(this.pr, 0, 0, this.pr, 0, 0);
    g.globalCompositeOperation = 'source-over'; g.globalAlpha = 1;
    g.drawImage(this.bgLayer, 0, 0, W, H);
    var tTop = t + hitY / P;

    // twinkling stars
    if (this.stars.length) {
      for (i = 0; i < this.stars.length; i++) {
        var st = this.stars[i], a = st.a * (0.55 + 0.45 * Math.sin(t * st.w + st.ph));
        g.globalAlpha = clamp(a, 0, 1);
        g.drawImage(this.skin.dotW.img, st.x - st.s * 2, st.y - st.s * 2, st.s * 4, st.s * 4);
      }
      g.globalAlpha = 1;
    }

    // bar lines + numbers
    var ms = song.measures;
    if (o.bars && T.bars && ms.length) {
      g.font = '600 ' + Math.round(10 * S + 1) + 'px ' + this.font;
      g.textBaseline = 'bottom';
      for (i = upperBound(ms, t - 0.01, 't'); i < ms.length && ms[i].t <= tTop; i++) {
        var my = hitY - (ms[i].t - t) * P;
        g.fillStyle = rgba(C.line, T.bars);
        g.fillRect(0, my, W, Math.max(1, S));
        var num = ms[i].n + (o.firstBar - 1);
        if (num >= 1) { g.fillStyle = rgba(C.muted, 0.6); g.fillText(String(num), 10 * S, my - 3 * S); }
      }
    }
    // pedal lane (right edge)
    var sp = song.pedalSpans;
    if (o.pedal && sp.length) {
      g.fillStyle = rgba(mix(C.h1, C.h2, 0.5), 0.5);
      for (i = 0; i < sp.length; i++) {
        if (sp[i].end < t || sp[i].start > tTop) continue;
        var y0 = Math.max(0, hitY - (sp[i].end - t) * P), y1 = Math.min(hitY, hitY - (sp[i].start - t) * P);
        if (y1 - y0 < 1) continue;
        g.beginPath(); rr(g, W - 6 * S, y0, 4 * S, y1 - y0, 2 * S); g.fill();
      }
    }

    // notes: falling ones, then the sounding ones (with glow) on top
    var notes = song.notes, iEnd = upperBound(notes, tTop, 'start');
    var kh = this.keyHand, kst = this.keyStart, kv = this.keyVel, active = [];
    for (p = 0; p < 128; p++) { kh[p] = null; kv[p] = 0; }
    g.save();
    g.beginPath(); g.rect(0, 0, W, hitY); g.clip();
    for (i = iEnd - 1; i >= 0; i--) {
      n = notes[i];
      if (n.start < t - song.maxNoteLen - 0.01) break;
      if (n.end <= t || n.pitch < this.lo || n.pitch > this.hi) continue;
      if (n.start <= t) {
        if (!kh[n.pitch] || n.start > kst[n.pitch]) { kh[n.pitch] = n.hand; kst[n.pitch] = n.start; kv[n.pitch] = n.vel; }
        active.push(n);
        if (spawn && n.start > this.lastT) this._spawn(n);
        continue;
      }
      this._note(n, t, false);
    }
    for (i = 0; i < active.length; i++) this._note(active[i], t, true);
    g.restore();

    // hit line, beams over pressed keys, flash when a note starts
    g.globalCompositeOperation = T.light ? 'source-over' : 'lighter';
    for (p = this.lo; p <= this.hi; p++) {
      var h = kh[p];
      if (!h) continue;
      g.fillStyle = this.skin['beam' + h];
      g.fillRect(this.kx[p] - 2 * S, hitY - 90 * S, this.kw[p] + 4 * S, 90 * S);
      var age = t - kst[p], fl = Math.exp(-age / 0.14) * (0.5 + kv[p] / 254) * T.glow;
      if (fl > 0.02 && !T.light) {
        var d = this.skin['dot' + h], sz = (this.kw[p] * 2.6 + 26 * S) * (0.6 + 0.4 * fl);
        g.globalAlpha = clamp(fl, 0, 1);
        g.drawImage(d.img, this.kx[p] + this.kw[p] / 2 - sz / 2, hitY - sz / 2, sz, sz);
        g.globalAlpha = 1;
      }
    }
    g.globalCompositeOperation = 'source-over';
    g.fillStyle = this.gHit;
    g.fillRect(0, hitY - 2 * S, W, 2 * S);

    this._keyboard(t);
    if (this.particles.length) this._particles(dt);
    if (o.titleCard || o.progress || o.watermark) this._overlay(t, info || {});
    this.lastT = t;
  };

  Renderer.prototype._note = function (n, t, on) {
    var g = this.g, T = this.T, S = this.S, p = n.pitch, black = isBlack(p);
    var x = this.kx[p], w = this.kw[p], pad = black ? Math.max(0.5, w * 0.05) : Math.max(1, w * 0.085);
    x += pad; w -= pad * 2;
    var yb = this.hitY - (n.start - t) * this.P, yt = this.hitY - (n.end - t) * this.P;
    var h = Math.max(this.minH, yb - yt), y = yb - h;
    if (y > this.hitY || yb < -20) return;
    var sk = this.skin[n.hand + (black ? 'b' : 'w')] || this.skin.Rw, r = Math.min(sk.r, h / 2);
    if (on && T.glow > 0 && !this.o.reduced && !T.light) {
      var gs = this.skin['glow' + n.hand], m = (10 + 8 * T.glow) * S;
      g.globalCompositeOperation = 'lighter';
      g.globalAlpha = clamp(0.55 * T.glow, 0, 1);
      g.drawImage(gs.img, x - m, y - m, w + 2 * m, h + 2 * m);
      g.globalAlpha = 1;
      g.globalCompositeOperation = 'source-over';
    }
    if (!on && T.note === 'gradient') g.globalAlpha = 0.66 + 0.34 * (n.vel / 127);
    g.translate(x, 0);
    g.beginPath(); rr(g, 0, y, w, h, r);
    g.fillStyle = on ? sk.on : sk.fill;
    g.fill();
    g.globalAlpha = 1;
    if (sk.shine && w > 6) {
      g.fillStyle = 'rgba(255,255,255,' + (on ? 0.32 : 0.2) + ')';
      g.fillRect(w * 0.16, y + r * 0.6, Math.max(1, w * 0.16), Math.max(0, h - r * 1.2));
    }
    if (T.note === 'gradient' && h > 4) {
      g.fillStyle = 'rgba(255,255,255,' + (on ? 0.55 : 0.28) + ')';
      g.fillRect(r * 0.6, y + 1, Math.max(0, w - r * 1.2), Math.max(1, S));
    }
    g.lineWidth = sk.neon ? 1.8 * S : Math.max(1, S);
    g.strokeStyle = sk.neon && on ? 'rgba(255,255,255,0.95)' : sk.edge;
    g.beginPath(); rr(g, g.lineWidth / 2, y + g.lineWidth / 2, w - g.lineWidth, h - g.lineWidth, r);
    g.stroke();
    if (this.o.labels === 'notes' || this.o.labels === 'both') {
      var fs = Math.min(w * 0.52, 13 * S);
      if (fs >= 7 && h > fs * 1.5) {
        g.font = '700 ' + fs.toFixed(1) + 'px ' + this.font;
        g.textAlign = 'center'; g.textBaseline = 'bottom';
        g.fillStyle = T.light ? 'rgba(255,255,255,0.92)' : (T.note === 'neon' ? rgba(sk.c, 1) : 'rgba(10,12,22,0.78)');
        var nm = NOTE_NAMES[p % 12];
        g.fillText(w > fs * 1.7 ? nm : nm.charAt(0), w / 2, yb - 3 * S);
        g.textAlign = 'left';
      }
    }
    g.translate(-x, 0);
  };

  Renderer.prototype._keyboard = function (t) {
    var g = this.g, K = this.K, T = this.T, S = this.S, W = this.W, H = this.H, hitY = this.hitY, kbH = this.kbH;
    var kh = this.keyHand, p, x, w, bh = Math.round(kbH * 0.63);
    g.fillStyle = K.bed; g.fillRect(0, hitY, W, kbH);
    for (p = this.lo; p <= this.hi; p++) {
      if (isBlack(p)) continue;
      x = this.kx[p]; w = this.kw[p];
      var h = kh[p], dip = h ? 1.5 * S : 0;
      g.fillStyle = h ? this.skin['kw' + h] : this.gWhite;
      g.beginPath(); rr(g, x + 0.5, hitY + dip, w - 1, kbH - 2 - dip, Math.min(4 * S, w / 4)); g.fill();
      if (K.sep && !h) { g.fillStyle = K.sep; g.fillRect(x + w - 0.5, hitY, 1, kbH); }
    }
    if (T.felt) { g.fillStyle = T.felt; g.fillRect(0, hitY, W, Math.max(2, 3 * S)); }
    g.fillStyle = this.gShade; g.fillRect(0, hitY, W, 12 * S);
    for (p = this.lo; p <= this.hi; p++) {
      if (!isBlack(p)) continue;
      x = this.kx[p]; w = this.kw[p];
      var hb = kh[p];
      g.fillStyle = 'rgba(0,0,0,0.35)';
      g.fillRect(x + 1, hitY, w, bh + 2);
      g.fillStyle = hb ? this.skin['kb' + hb] : this.gBlack;
      g.beginPath(); rr(g, x, hitY - 1, w, bh + (hb ? 0 : 1), Math.min(3 * S, w / 4)); g.fill();
      if (!hb) { g.fillStyle = 'rgba(255,255,255,' + K.shine + ')'; g.fillRect(x + w * 0.2, hitY + bh - 6 * S, w * 0.6, 2 * S); }
    }
    var lab = this.o.labels === 'keys' || this.o.labels === 'both';
    if (lab || this.whiteW > 9) {
      var fs = clamp(this.whiteW * 0.42, 7, 15 * S);
      g.font = '650 ' + fs.toFixed(1) + 'px ' + this.font;
      g.textAlign = 'center'; g.textBaseline = 'bottom';
      for (p = this.lo; p <= this.hi; p++) {
        if (isBlack(p)) continue;
        var isC = p % 12 === 0;
        if (!lab && p !== 60) continue;
        if (lab && !isC && this.whiteW < 20) continue;
        x = this.kx[p] + this.kw[p] / 2;
        g.fillStyle = kh[p] ? 'rgba(255,255,255,0.9)' : K.label;
        if (lab) g.fillText(isC ? noteName(p) : NOTE_NAMES[p % 12], x, H - 6 * S);
        else { g.beginPath(); g.arc(x, H - 9 * S, 2.2 * S, 0, Math.PI * 2); g.fillStyle = 'rgba(10,12,22,0.35)'; g.fill(); }
      }
      g.textAlign = 'left';
    }
  };

  Renderer.prototype._spawn = function (n) {
    if (this.particles.length > 700) return;
    var T = this.T, S = this.S, x = this.kx[n.pitch] + this.kw[n.pitch] / 2, w = this.kw[n.pitch];
    var r = mulberry32(n.i * 7919 + 17), k = T.fx === 'stars' ? 2 + Math.round(n.vel / 48) : 3 + Math.round(n.vel / 30);
    for (var i = 0; i < k; i++) {
      var life = T.fx === 'embers' ? 0.9 + r() * 0.9 : (T.fx === 'stars' ? 0.8 + r() * 0.8 : 0.45 + r() * 0.5);
      var pt = { x: x + (r() - 0.5) * w, y: this.hitY - 2 * S, life: life, max: life, h: n.hand, s: (1 + r() * 1.4) * S };
      if (T.fx === 'embers') { pt.vx = (r() - 0.5) * 30 * S; pt.vy = -(30 + r() * 70) * S; pt.gr = -8 * S; pt.s *= 1.3; }
      else if (T.fx === 'stars') { pt.vx = (r() - 0.5) * 40 * S; pt.vy = -(20 + r() * 60) * S; pt.gr = 0; pt.tw = r() * 6.28; }
      else { pt.vx = (r() - 0.5) * 90 * S; pt.vy = -(40 + r() * 140 * (0.4 + n.vel / 127)) * S; pt.gr = 120 * S; }
      this.particles.push(pt);
    }
  };

  Renderer.prototype._particles = function (dt) {
    var g = this.g, keep = [], st = this.T.fx === 'stars';
    g.globalCompositeOperation = 'lighter';
    for (var i = 0; i < this.particles.length; i++) {
      var pt = this.particles[i];
      pt.life -= dt;
      if (pt.life <= 0) continue;
      pt.x += pt.vx * dt; pt.y += pt.vy * dt; pt.vy += pt.gr * dt;
      var a = pt.life / pt.max;
      if (st) a *= 0.6 + 0.4 * Math.sin(pt.life * 14 + pt.tw);
      var sz = pt.s * (2.4 + 3.2 * a);
      g.globalAlpha = clamp(a * 0.95, 0, 1);
      g.drawImage(this.skin['dot' + pt.h].img, pt.x - sz, pt.y - sz, sz * 2, sz * 2);
      keep.push(pt);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';
    this.particles = keep;
  };

  // video-only overlays: title card, progress line, watermark
  Renderer.prototype._overlay = function (t, info) {
    var g = this.g, o = this.o, C = this.C, S = this.S, W = this.W, H = this.H;
    var vt = info.videoTime !== undefined ? info.videoTime : t;
    if (o.titleCard && o.title) {
      var a = clamp(vt / 0.6, 0, 1) * clamp((5.0 - vt) / 0.9, 0, 1);
      if (a > 0) {
        g.save();
        g.globalAlpha = a;
        g.textAlign = 'center'; g.textBaseline = 'middle';
        var fs = Math.min(64 * S, W * 0.9 / Math.max(8, o.title.length) * 1.7);
        g.font = '700 ' + fs.toFixed(1) + 'px ' + this.font;
        g.shadowColor = 'rgba(0,0,0,0.55)'; g.shadowBlur = 24 * S;
        g.fillStyle = rgba(C.text, 1);
        var cy = this.hitY * 0.36 - (1 - a) * 12 * S;
        // a soft dark pool behind the words: readable over any falling notes
        g.save();
        g.shadowBlur = 0;
        g.translate(W / 2, cy + fs * 0.25);
        g.scale(1, 0.34);
        var rw = Math.min(W * 0.62, fs * Math.max(8, o.title.length) * 0.42);
        var bg = g.createRadialGradient(0, 0, 0, 0, 0, rw);
        bg.addColorStop(0, rgba(parseColor(this.T.bg[0], [0, 0, 0]), this.T.light ? 0.55 : 0.78));
        bg.addColorStop(1, rgba(parseColor(this.T.bg[0], [0, 0, 0]), 0));
        g.fillStyle = bg;
        g.fillRect(-rw, -rw, rw * 2, rw * 2);
        g.restore();
        g.fillText(o.title, W / 2, cy);
        if (o.subtitle) {
          g.font = '500 ' + (fs * 0.42).toFixed(1) + 'px ' + this.font;
          g.fillStyle = rgba(C.muted, 1);
          g.fillText(o.subtitle, W / 2, cy + fs * 0.85);
        }
        var lw = Math.min(W * 0.28, 420 * S), ly = cy + fs * (o.subtitle ? 1.45 : 0.9);
        var lg = g.createLinearGradient(W / 2 - lw / 2, 0, W / 2 + lw / 2, 0);
        lg.addColorStop(0, rgba(C.h1, 0)); lg.addColorStop(0.5, rgba(mix(C.h1, C.h2, 0.5), 1)); lg.addColorStop(1, rgba(C.h2, 0));
        g.shadowBlur = 0; g.fillStyle = lg; g.fillRect(W / 2 - lw / 2, ly, lw, 2 * S);
        g.restore();
      }
    }
    if (o.progress && this.song.duration > 0) {
      var f = clamp(t / this.song.duration, 0, 1);
      g.fillStyle = 'rgba(255,255,255,0.08)'; g.fillRect(0, 0, W, 3 * S);
      g.fillStyle = this.gHit; g.fillRect(0, 0, W * f, 3 * S);
    }
    if (o.watermark) {
      g.save();
      g.font = '600 ' + (15 * S).toFixed(1) + 'px ' + this.font;
      g.textAlign = 'right'; g.textBaseline = 'top';
      g.fillStyle = rgba(C.text, 0.55);
      g.fillText(o.watermark, W - 18 * S, 16 * S);
      g.restore();
    }
  };

  // ======================================================================== lux renderer
  // Sunset and Cyberpunk. Per frame: the cached background, light from the pressed
  // keys, note halos (additive) then note bodies (3-slice atlas sprites), light
  // shafts, the keyboard (two cached layers + only the pressed keys), light spilling
  // onto the keys, then sparks, motes and mist. Everything static is rendered once
  // at device resolution, so 4K exports are as crisp as the screen.
  Renderer.prototype._buildLux = function () {
    var T = this.T, L = T.lux, C = this.C, W = this.W, H = this.H, pr = this.pr, S = this.S, hitY = this.hitY, kbH = this.kbH;
    var ww = this.whiteW, bw = ww * 0.62, G = this.g, p;
    var old = this.X && this.X.atlas && this.X.atlas.img;
    if (old && typeof old.close === 'function') old.close();   // free the previous size's ImageBitmap now
    var X = this.X = {};
    X.key = { R: parseColor(L.keyR, C.R), L: parseColor(L.keyL, C.L) };
    X.glow = { R: parseColor(L.glowR, C.R), L: parseColor(L.glowL, C.L) };
    X.spark = parseColor(L.spark, [255, 255, 255]);
    X.sparkCore = rgba(X.spark, 1);
    X.trail = { R: rgba(mix(X.glow.R, RGB_W, 0.35), 1), L: rgba(mix(X.glow.L, RGB_W, 0.35), 1) };
    X.label = L.label;
    X.gFall = 0.36 * T.glow; X.gOn = 0.78 * T.glow;
    this.stars = [];

    // ---------------------------------------------------------- background
    var bg = this.bgLayer = makeCanvas(W * pr, H * pr), b = bg.getContext('2d'), r0 = mulberry32(5150);
    b.setTransform(pr, 0, 0, pr, 0, 0);
    var lg = b.createLinearGradient(0, 0, 0, hitY);
    lg.addColorStop(0, T.bg[0]); lg.addColorStop(0.55, T.bg[1]); lg.addColorStop(1, T.bg[2]);
    b.fillStyle = lg; b.fillRect(0, 0, W, H);
    b.globalCompositeOperation = 'lighter';
    // a low, wide glow on the horizon just above the keys
    b.save(); b.translate(W / 2, hitY); b.scale(1, 0.36);
    var R0 = W * 0.68, hz = b.createRadialGradient(0, 0, 0, 0, 0, R0);
    hz.addColorStop(0, rgba(C.haze, T.haze[1])); hz.addColorStop(0.3, rgba(C.haze, T.haze[1] * 0.5));
    hz.addColorStop(0.62, rgba(C.haze, T.haze[1] * 0.14)); hz.addColorStop(1, rgba(C.haze, 0));
    b.fillStyle = hz; b.fillRect(-R0, -R0, 2 * R0, R0);
    b.restore();
    // two faint pools in the hands' colours
    [[0.18, 0.92, X.glow.L], [0.82, 0.88, X.glow.R]].forEach(function (pl) {
      var cx = pl[0] * W, cy = pl[1] * hitY, rad = Math.max(W, H) * 0.42;
      var pg = b.createRadialGradient(cx, cy, 0, cx, cy, rad);
      pg.addColorStop(0, rgba(pl[2], L.pools)); pg.addColorStop(0.5, rgba(pl[2], L.pools * 0.3)); pg.addColorStop(1, rgba(pl[2], 0));
      b.fillStyle = pg; b.fillRect(0, 0, W, hitY);
    });
    // smoke
    var smoke = luxSmoke(192, 108, 4242, parseColor(L.smoke[0]), parseColor(L.smoke[1]), L.smoke[2]);
    b.imageSmoothingEnabled = true; b.imageSmoothingQuality = 'high';
    b.drawImage(smoke, 0, 0, W, hitY);
    // a few faint, crisp stars high in the sky
    var ns = Math.round((L.stars || 0) * (W * H) / (1600 * 900));
    for (var i = 0; i < ns; i++) {
      var sy = Math.pow(r0(), 1.7) * hitY * 0.8, sx = r0() * W, sa = (0.06 + 0.5 * r0() * r0()) * (1 - sy / hitY);
      var sz = Math.max(1 / pr, (0.45 + r0() * r0() * 1.1) * S);
      b.fillStyle = rgba(X.spark, sa.toFixed(3)); b.fillRect(sx, sy, sz, sz);
    }
    b.globalCompositeOperation = 'source-over';
    // lanes at every C and F, fading out towards the top
    if (T.lanes) {
      var ln = b.createLinearGradient(0, 0, 0, hitY), lw = Math.max(1, Math.round(0.8 * S * pr)) / pr;
      ln.addColorStop(0, rgba(C.line, 0)); ln.addColorStop(1, rgba(C.line, T.lanes));
      b.fillStyle = ln;
      for (p = this.lo; p <= this.hi; p++) if (p % 12 === 0 || p % 12 === 5) b.fillRect(Math.round(this.kx[p] * pr) / pr, 0, lw, hitY);
    }
    var vg = b.createRadialGradient(W / 2, hitY * 0.62, Math.min(W, H) * 0.25, W / 2, hitY * 0.62, Math.max(W, H) * 0.82);
    vg.addColorStop(0, 'rgba(0,0,0,0)'); vg.addColorStop(1, 'rgba(0,0,0,' + T.vignette + ')');
    b.fillStyle = vg; b.fillRect(0, 0, W, hitY);
    var dt0 = ditherTile(777);
    if (dt0) {
      b.setTransform(1, 0, 0, 1, 0, 0);
      b.globalCompositeOperation = 'lighter';
      b.fillStyle = b.createPattern(dt0, 'repeat');
      b.fillRect(0, 0, Math.round(W * pr), Math.round(hitY * pr));
      b.globalCompositeOperation = 'source-over';
    }

    // ---------------------------------------------------------- sprites
    var items = {}, padW = X.padW = Math.max(1, ww * 0.1), padB = X.padB = Math.max(0.6, bw * 0.07);
    var gmS = Math.ceil((6 + 9 * T.glow) * S * pr), gmL = Math.ceil((12 + 18 * T.glow) * S * pr);
    ['R', 'L'].forEach(function (h) {
      [0, 1].forEach(function (blk) {
        var c = blk ? mix(C[h], RGB_K, 0.2) : C[h], w = blk ? bw - 2 * padB : ww - 2 * padW, rad = Math.min(T.radius * S, w * 0.42);
        items[h + blk + 'f'] = luxBody(c, w * pr, rad * pr, false, pr);
        items[h + blk + 'o'] = luxBody(c, w * pr, rad * pr, true, pr);
        items[h + blk + 'g'] = luxGlow(X.glow[h], w * pr, rad * pr, gmS);
        items[h + blk + 'G'] = luxGlow(mix(X.glow[h], RGB_W, 0.12), w * pr, rad * pr, gmL);
      });
      var gc = X.glow[h];
      items['dot' + h] = luxRadial(gc, 128, [[0, 0.8, 1], [0.08, 0.5, 0.85], [0.22, 0.15, 0.42], [0.42, 0, 0.15], [0.66, 0, 0.04], [1, 0, 0]]);
      items['soft' + h] = luxRadial(gc, 128, [[0, 0, 1], [0.12, 0, 0.86], [0.25, 0, 0.62], [0.38, 0, 0.38], [0.5, 0, 0.2], [0.62, 0, 0.09], [0.75, 0, 0.035], [0.88, 0, 0.01], [1, 0, 0]]);
      items['spark' + h] = luxRadial(gc, Math.max(16, Math.min(64, Math.round(14 * S * pr))), [[0, 0.9, 1], [0.1, 0.6, 0.8], [0.26, 0.2, 0.32], [0.5, 0, 0.08], [0.75, 0, 0.02], [1, 0, 0]]);
      items['beam' + h] = luxBeam(gc);
    });
    X.atlas = packAtlas(items);

    // ---------------------------------------------------------- keyboard
    var iv = L.ivory, eb = L.ebony;
    X.gap = Math.max(1 / pr, ww * 0.045); X.foot = Math.max(1, 1.6 * S); X.wr = Math.min(3.2 * S, ww / 5);
    X.bh = Math.round(kbH * 0.63); X.br = Math.min(2.6 * S, bw / 4.5); X.feltH = Math.max(2, 3 * S);
    X.lineH = Math.max(1 / pr, 1.1 * S);
    var IVP = [0, 0.05, 0.45, 0.87, 0.895, 0.912, 1];
    // white keys (+ the bed between them)
    var kw = X.kbW = makeCanvas(W * pr, kbH * pr), k = kw.getContext('2d');
    k.setTransform(pr, 0, 0, pr, 0, -hitY * pr);
    k.fillStyle = L.bed; k.fillRect(0, hitY, W, kbH);
    var gw = k.createLinearGradient(0, hitY, 0, H);
    for (i = 0; i < IVP.length; i++) gw.addColorStop(IVP[i], iv[i]);
    var side = Math.max(1 / pr, 0.7 * S);
    for (p = this.lo; p <= this.hi; p++) {
      if (isBlack(p)) continue;
      var x0 = this.kx[p] + X.gap / 2, w0 = this.kw[p] - X.gap;
      k.fillStyle = gw; k.beginPath(); rrBottom(k, x0, hitY, w0, kbH - X.foot, X.wr); k.fill();
      k.fillStyle = 'rgba(255,255,255,0.22)'; k.fillRect(x0, hitY, side, (kbH - X.foot) * 0.89);
      k.fillStyle = 'rgba(0,0,0,0.1)'; k.fillRect(x0 + w0 - side, hitY, side, (kbH - X.foot) * 0.89);
    }
    // light falls off towards both ends of the keyboard
    var fo = k.createLinearGradient(0, 0, W, 0);
    fo.addColorStop(0, 'rgba(0,0,0,0.26)'); fo.addColorStop(0.22, 'rgba(0,0,0,0.06)'); fo.addColorStop(0.5, 'rgba(0,0,0,0)');
    fo.addColorStop(0.78, 'rgba(0,0,0,0.06)'); fo.addColorStop(1, 'rgba(0,0,0,0.26)');
    k.fillStyle = fo; k.fillRect(0, hitY, W, kbH);
    // black keys with their soft shadows on the white ones
    var kb = X.kbB = makeCanvas(W * pr, kbH * pr), q = kb.getContext('2d');
    q.setTransform(pr, 0, 0, pr, 0, -hitY * pr);
    var gb = q.createLinearGradient(0, hitY, 0, hitY + X.bh);
    [[0, eb[0]], [0.79, eb[1]], [0.805, eb[2]], [0.9, eb[3]], [1, eb[4]]].forEach(function (s) { gb.addColorStop(s[0], s[1]); });
    for (p = this.lo; p <= this.hi; p++) {
      if (!isBlack(p)) continue;
      var bx = this.kx[p], bwid = this.kw[p];
      q.save();
      q.shadowColor = 'rgba(0,0,0,0.55)'; q.shadowBlur = 8 * S * pr; q.shadowOffsetX = 2 * S * pr; q.shadowOffsetY = 3.5 * S * pr;
      q.fillStyle = '#000'; q.beginPath(); rr(q, bx, hitY - 2, bwid, X.bh + 2, X.br); q.fill();
      q.restore();
      q.fillStyle = gb; q.beginPath(); rr(q, bx, hitY - 2, bwid, X.bh + 2, X.br); q.fill();
      var fg = q.createLinearGradient(bx, 0, bx + bwid, 0);
      fg.addColorStop(0, 'rgba(255,255,255,0)'); fg.addColorStop(0.22, 'rgba(255,255,255,0.075)');
      fg.addColorStop(0.5, 'rgba(255,255,255,0.03)'); fg.addColorStop(1, 'rgba(255,255,255,0)');
      q.fillStyle = fg; q.beginPath(); rr(q, bx + bwid * 0.1, hitY, bwid * 0.8, X.bh * 0.79, X.br * 0.8); q.fill();
      q.fillStyle = 'rgba(255,255,255,0.15)';
      q.fillRect(bx + bwid * 0.1, hitY + X.bh * 0.79, bwid * 0.8, Math.max(1 / pr, 0.8 * S));
    }
    // pressed keys, lit by their note's colour
    X.pw = {}; X.pb = {};
    ['R', 'L'].forEach(function (h) {
      var c = X.key[h], pw = G.createLinearGradient(0, hitY, 0, H);
      [[0, mix(c, RGB_K, 0.45)], [0.04, mix(c, RGB_W, 0.62)], [0.22, mix(c, RGB_W, 0.3)], [0.6, c], [0.87, mix(c, RGB_K, 0.16)],
       [0.895, mix(c, RGB_W, 0.3)], [0.912, mix(c, RGB_K, 0.28)], [1, mix(c, RGB_K, 0.55)]].forEach(function (s) { pw.addColorStop(s[0], rgba(s[1], 1)); });
      X.pw[h] = pw;
      var pb = G.createLinearGradient(0, hitY, 0, hitY + X.bh);
      [[0, mix(c, RGB_K, 0.74)], [0.5, mix(c, RGB_K, 0.5)], [0.79, mix(c, RGB_K, 0.28)], [0.805, mix(c, RGB_W, 0.12)],
       [0.9, mix(c, RGB_K, 0.35)], [1, mix(c, RGB_K, 0.6)]].forEach(function (s) { pb.addColorStop(s[0], rgba(s[1], 1)); });
      X.pb[h] = pb;
    });
    var fs = G.createLinearGradient(0, hitY + X.feltH, 0, hitY + X.feltH + 12 * S);
    fs.addColorStop(0, 'rgba(0,0,0,0.5)'); fs.addColorStop(1, 'rgba(0,0,0,0)');
    X.feltShade = fs;
    var hl = G.createLinearGradient(0, 0, W, 0);
    hl.addColorStop(0, rgba(C.h1, 0.9)); hl.addColorStop(1, rgba(C.h2, 0.9));
    this.gHit = hl;
  };

  // an atlas sprite stretched to a rectangle
  Renderer.prototype._spr = function (s, x, y, w, h) {
    this.g.drawImage(this.X.atlas.img, s.sx, s.sy, s.sw, s.sh, x, y, w, h);
  };

  // a note body: 3-slice sprite s, shape at x (left), y (top), height h (css px)
  Renderer.prototype._slice = function (s, x, y, h) {
    var g = this.g, img = this.X.atlas.img, k = 1 / this.pr;
    var dx = x - s.m * k, dw = s.sw * k, inner = (s.cap - s.m) * k, capC = s.cap * k, ov = s.ov * k, mid = s.sy + s.cap + 1;
    if (h >= 2 * inner) {
      var midT = y + inner, midB = y + h - inner;
      g.drawImage(img, s.sx, s.sy, s.sw, s.cap, dx, y - s.m * k, dw, capC);
      g.drawImage(img, s.sx, s.sy + s.sh - s.cap, s.sw, s.cap, dx, midB, dw, capC);
      g.drawImage(img, s.sx, mid, s.sw, 2, dx, midT - ov, dw, midB - midT + 2 * ov);
    } else {
      // shorter than its two rounded ends: squash the caps
      var f = h / (2 * inner), cf = capC * f, mf = s.m * k * f;
      g.drawImage(img, s.sx, s.sy, s.sw, s.cap, dx, y - mf, dw, cf);
      g.drawImage(img, s.sx, s.sy + s.sh - s.cap, s.sw, s.cap, dx, y + h + mf - cf, dw, cf);
      if (ov) g.drawImage(img, s.sx, mid, s.sw, 2, dx, y + h / 2 - ov, dw, 2 * ov);
    }
  };

  // a note halo (additive): long notes 3-slice, short ones the two caps cut at the middle
  Renderer.prototype._glow = function (s, x, y, h) {
    var g = this.g, img = this.X.atlas.img, pr = this.pr, k = 1 / pr;
    var dx = x - s.m * k, dw = s.sw * k, inner = (s.cap - s.m) * k;
    if (h >= 2 * inner) {
      var capC = s.cap * k, midT = y + inner, midB = y + h - inner;
      g.drawImage(img, s.sx, s.sy, s.sw, s.cap, dx, y - s.m * k, dw, capC);
      if (midB > midT) g.drawImage(img, s.sx, s.sy + s.cap + 1, s.sw, 2, dx, midT, dw, midB - midT);
      g.drawImage(img, s.sx, s.sy + s.sh - s.cap, s.sw, s.cap, dx, midB, dw, capC);
    } else {
      var rows = s.m + h / 2 * pr;
      g.drawImage(img, s.sx, s.sy, s.sw, rows, dx, y - s.m * k, dw, rows * k);
      g.drawImage(img, s.sx, s.sy + s.sh - rows, s.sw, rows, dx, y + h / 2, dw, rows * k);
    }
  };

  // pass 0: halo, pass 1: body (+ name)
  Renderer.prototype._luxNote = function (n, t, pass) {
    var X = this.X, A = X.atlas, p = n.pitch, b = isBlack(p) ? 1 : 0, pad = b ? X.padB : X.padW;
    var x = this.kx[p] + pad, w = this.kw[p] - 2 * pad;
    var yb = this.hitY - (n.start - t) * this.P, yt = this.hitY - (n.end - t) * this.P;
    var h = Math.max(this.minH, yb - yt), y = yb - h, on = n.start <= t, hk = n.hand === 'L' ? 'L' : 'R';
    if (y > this.hitY || yb < -80 * this.S) return;
    if (pass === 0) {
      var a = on ? X.gOn * (0.75 + 0.5 * Math.exp(-(t - n.start) / 0.22)) : X.gFall * (0.45 + 0.55 * n.vel / 127);
      this.g.globalAlpha = clamp(a, 0, 1);
      this._glow(A[hk + b + (on ? 'G' : 'g')], x, y, h);
      return;
    }
    this._slice(A[hk + b + (on ? 'o' : 'f')], x, y, h);
    if (this.o.labels === 'notes' || this.o.labels === 'both') {
      var g = this.g, fs = Math.min(w * 0.52, 13 * this.S);
      if (fs >= 7 && h > fs * 1.5) {
        g.font = '700 ' + fs.toFixed(1) + 'px ' + this.font;
        g.textAlign = 'center'; g.textBaseline = 'bottom';
        g.fillStyle = 'rgba(12,8,14,0.72)';
        var nm = NOTE_NAMES[p % 12];
        g.fillText(w > fs * 1.7 ? nm : nm.charAt(0), x + w / 2, yb - 3 * this.S);
        g.textAlign = 'left';
      }
    }
  };

  Renderer.prototype._drawLux = function (t, dt, info) {
    var g = this.g, T = this.T, C = this.C, X = this.X, A = X.atlas, S = this.S, W = this.W, H = this.H, P = this.P;
    var hitY = this.hitY, kbH = this.kbH, song = this.song, o = this.o, i, n, p, h;
    var spawn = o.particles && !o.reduced && (!info || info.spawn !== false) && dt > 0 && dt < 0.25;
    g.setTransform(this.pr, 0, 0, this.pr, 0, 0);
    g.globalCompositeOperation = 'source-over'; g.globalAlpha = 1;
    g.drawImage(this.bgLayer, 0, 0, W, H);
    var tTop = t + hitY / P;

    // visible notes and the keys they hold down
    var notes = song.notes, iEnd = upperBound(notes, tTop, 'start');
    var kh = this.keyHand, kst = this.keyStart, kv = this.keyVel, vis = this._vis || (this._vis = []), nOn = 0;
    vis.length = 0;
    for (p = 0; p < 128; p++) { kh[p] = null; kv[p] = 0; }
    for (i = iEnd - 1; i >= 0; i--) {
      n = notes[i];
      if (n.start < t - song.maxNoteLen - 0.01) break;
      if (n.end <= t || n.pitch < this.lo || n.pitch > this.hi) continue;
      if (n.start <= t) {
        if (!kh[n.pitch]) nOn++;
        if (!kh[n.pitch] || n.start > kst[n.pitch]) { kh[n.pitch] = n.hand === 'L' ? 'L' : 'R'; kst[n.pitch] = n.start; kv[n.pitch] = n.vel; }
        if (spawn && n.start > this.lastT) this._luxSpawn(n);
      }
      vis.push(n);
    }

    // the pressed keys light up the haze above the keyboard
    g.globalCompositeOperation = 'lighter';
    if (nOn) {
      var amb = 0.16 / Math.sqrt(nOn), aw = 420 * S, ah = 320 * S;
      for (p = this.lo; p <= this.hi; p++) {
        if (!(h = kh[p])) continue;
        g.globalAlpha = clamp(amb * (0.5 + 0.7 * Math.exp(-(t - kst[p]) / 0.4)) * (0.55 + kv[p] / 280), 0, 1);
        this._spr(A['soft' + h], this.kx[p] + this.kw[p] / 2 - aw / 2, hitY - ah * 0.5, aw, ah);
      }
      g.globalAlpha = 1;
    }
    g.globalCompositeOperation = 'source-over';

    // bar lines + numbers
    var ms = song.measures;
    if (o.bars && T.bars && ms.length) {
      g.font = '600 ' + Math.round(10 * S + 1) + 'px ' + this.font;
      g.textBaseline = 'bottom';
      var bh = Math.max(1 / this.pr, 0.8 * S);
      for (i = upperBound(ms, t - 0.01, 't'); i < ms.length && ms[i].t <= tTop; i++) {
        var my = hitY - (ms[i].t - t) * P;
        g.fillStyle = rgba(C.line, T.bars);
        g.fillRect(0, my, W, bh);
        var num = ms[i].n + (o.firstBar - 1);
        if (num >= 1) { g.fillStyle = rgba(C.muted, 0.45); g.fillText(String(num), 10 * S, my - 3 * S); }
      }
    }
    // pedal lane (right edge)
    var sp = song.pedalSpans;
    if (o.pedal && sp.length) {
      g.fillStyle = rgba(mix(C.h1, C.h2, 0.5), 0.4);
      for (i = 0; i < sp.length; i++) {
        if (sp[i].end < t || sp[i].start > tTop) continue;
        var y0 = Math.max(0, hitY - (sp[i].end - t) * P), y1 = Math.min(hitY, hitY - (sp[i].start - t) * P);
        if (y1 - y0 < 1) continue;
        g.beginPath(); rr(g, W - 6 * S, y0, 3 * S, y1 - y0, 1.5 * S); g.fill();
      }
    }

    // notes: every halo first (additive), then the falling bodies, then the sounding ones
    g.save();
    g.beginPath(); g.rect(0, 0, W, hitY); g.clip();
    g.globalCompositeOperation = 'lighter';
    for (i = 0; i < vis.length; i++) this._luxNote(vis[i], t, 0);
    g.globalCompositeOperation = 'source-over'; g.globalAlpha = 1;
    for (i = 0; i < vis.length; i++) if (vis[i].start > t) this._luxNote(vis[i], t, 1);
    for (i = 0; i < vis.length; i++) if (vis[i].start <= t) this._luxNote(vis[i], t, 1);
    g.restore();

    // shafts of light rising from the pressed keys
    g.globalCompositeOperation = 'lighter';
    for (p = this.lo; p <= this.hi; p++) {
      if (!(h = kh[p])) continue;
      var fl = Math.exp(-(t - kst[p]) / 0.16) * (0.4 + 0.6 * kv[p] / 127);
      var bwid = this.kw[p] * 1.5 + 4 * S, bht = 150 * S;
      g.globalAlpha = clamp(T.beam * (0.6 + 1.2 * fl), 0, 1);
      this._spr(A['beam' + h], this.kx[p] + this.kw[p] / 2 - bwid / 2, hitY - bht, bwid, bht);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';

    this._luxKeys(t);

    if (this.particles.length) this._luxParticles(dt);
    if (o.titleCard || o.progress || o.watermark) this._overlay(t, info || {});
    this.lastT = t;
  };

  Renderer.prototype._luxKeys = function (t) {
    var g = this.g, X = this.X, A = X.atlas, T = this.T, S = this.S, W = this.W, H = this.H, hitY = this.hitY, kbH = this.kbH;
    var kh = this.keyHand, kst = this.keyStart, kv = this.keyVel, p, x, w, h;
    g.drawImage(X.kbW, 0, hitY, W, kbH);
    for (p = this.lo; p <= this.hi; p++) {
      if (isBlack(p) || !(h = kh[p])) continue;
      x = this.kx[p]; w = this.kw[p];
      g.fillStyle = X.pw[h];
      g.beginPath(); rrBottom(g, x + X.gap / 2, hitY, w - X.gap, kbH - X.foot, X.wr); g.fill();
    }
    g.drawImage(X.kbB, 0, hitY, W, kbH);
    for (p = this.lo; p <= this.hi; p++) {
      if (!isBlack(p) || !(h = kh[p])) continue;
      x = this.kx[p]; w = this.kw[p];
      g.fillStyle = X.pb[h];
      g.beginPath(); rr(g, x, hitY - 2, w, X.bh + 2, X.br); g.fill();
      g.fillStyle = 'rgba(255,255,255,0.22)';
      g.fillRect(x + w * 0.1, hitY + X.bh * 0.79, w * 0.8, Math.max(1 / this.pr, 0.8 * S));
    }
    // felt strip and its shadow, the hit line on top
    g.fillStyle = this.T.lux.felt; g.fillRect(0, hitY, W, X.feltH);
    g.fillStyle = X.feltShade; g.fillRect(0, hitY + X.feltH, W, 12 * S);
    g.fillStyle = this.gHit; g.fillRect(0, hitY - X.lineH, W, X.lineH);

    // light spilling onto the keys + a bloom where each note lands
    g.globalCompositeOperation = 'lighter';
    for (p = this.lo; p <= this.hi; p++) {
      if (!(h = kh[p])) continue;
      var fl = Math.exp(-(t - kst[p]) / 0.16) * (0.4 + 0.6 * kv[p] / 127), cx = this.kx[p] + this.kw[p] / 2, kw = this.kw[p];
      var sw = kw * 4 + 26 * S, sh = kbH * 1.1;
      g.globalAlpha = clamp((0.2 + 0.35 * fl) * T.glow, 0, 1);
      this._spr(A['soft' + h], cx - sw / 2, hitY - sh * 0.32, sw, sh);
      var fw = kw * 3.6 + 46 * S, fh = 18 * S + 56 * S * fl;
      g.globalAlpha = clamp((0.28 + 0.8 * fl) * T.glow, 0, 1);
      this._spr(A['dot' + h], cx - fw / 2, hitY - fh / 2, fw, fh);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';

    // key names / middle C
    var lab = this.o.labels === 'keys' || this.o.labels === 'both';
    if (lab || this.whiteW > 9) {
      var fs = clamp(this.whiteW * 0.42, 7, 15 * S);
      g.font = '650 ' + fs.toFixed(1) + 'px ' + this.font;
      g.textAlign = 'center'; g.textBaseline = 'bottom';
      for (p = this.lo; p <= this.hi; p++) {
        if (isBlack(p)) continue;
        var isC = p % 12 === 0;
        if (!lab && p !== 60) continue;
        if (lab && !isC && this.whiteW < 20) continue;
        x = this.kx[p] + this.kw[p] / 2;
        if (lab) { g.fillStyle = kh[p] ? 'rgba(255,255,255,0.92)' : X.label; g.fillText(isC ? noteName(p) : NOTE_NAMES[p % 12], x, H - 7 * S); }
        else { g.beginPath(); g.arc(x, H - 10 * S, 2.1 * S, 0, Math.PI * 2); g.fillStyle = kh[p] ? 'rgba(255,255,255,0.5)' : 'rgba(20,14,12,0.28)'; g.fill(); }
      }
      g.textAlign = 'left';
    }
  };

  // particles when a note starts: k 0 = spark (crisp core, halo, motion trail),
  // 1 = mote (soft, slow), 2 = mist (a large faint puff). Seeded by the note: an
  // export renders the same particles every time.
  Renderer.prototype._luxSpawn = function (n) {
    var ps = this.particles;
    if (ps.length > 1600) return;
    var S = this.S, w = this.kw[n.pitch], x = this.kx[n.pitch] + w / 2, y = this.hitY - 1.5 * S;
    var r = mulberry32(n.i * 7919 + 17), kv = 0.35 + 0.65 * n.vel / 127, h = n.hand === 'L' ? 'L' : 'R', life, i;
    var k = 4 + Math.round(7 * kv);
    for (i = 0; i < k; i++) {
      life = 0.5 + r() * 1.0;
      ps.push({ k: 0, h: h, x: x + (r() - 0.5) * w * 0.9, y: y, vx: (r() - 0.5) * 80 * S, vy: -(50 + r() * r() * 280 * kv) * S,
                life: life, max: life, s: (0.75 + r() * 0.85) * S, drag: 1.3 + r() * 1.5, buoy: (12 + r() * 26) * S,
                ph: r() * 6.283, fq: 2.5 + r() * 5, sw: (r() - 0.5) * 30 * S, tw: 8 + r() * 16, a: 0 });
    }
    if (ps.length < 1400 && r() < 0.8) {
      life = 1.3 + r() * 1.5;
      ps.push({ k: 1, h: h, x: x + (r() - 0.5) * w * 1.4, y: y - r() * 8 * S, vx: (r() - 0.5) * 18 * S, vy: -(14 + r() * 36) * S,
                life: life, max: life, s: (1.6 + r() * 2.6) * S, drag: 0.5, buoy: 5 * S, ph: r() * 6.283, fq: 0.8 + r() * 1.6,
                sw: (r() - 0.5) * 16 * S, tw: 0, a: 0 });
    }
    if (ps.length < 1400 && n.vel > 28) {
      life = 1.2 + r() * 1.0;
      ps.push({ k: 2, h: h, x: x + (r() - 0.5) * w, y: y - 6 * S, vx: (r() - 0.5) * 12 * S, vy: -(12 + r() * 22) * S,
                life: life, max: life, s: (17 + r() * 15) * S * (0.7 + 0.3 * kv), drag: 0.7, buoy: 3 * S, ph: r() * 6.283,
                fq: 0.6 + r() * 0.8, sw: (r() - 0.5) * 10 * S, tw: 0, a: 0 });
    }
  };

  Renderer.prototype._luxParticles = function (dt) {
    var g = this.g, X = this.X, A = X.atlas, S = this.S, ps = this.particles, keep = [], i, pt, age, sz;
    for (i = 0; i < ps.length; i++) {
      pt = ps[i];
      pt.life -= dt;
      if (pt.life <= 0) continue;
      var dr = Math.exp(-pt.drag * dt);
      age = pt.max - pt.life;
      pt.vx *= dr; pt.vy = pt.vy * dr - pt.buoy * dt;
      pt.x += (pt.vx + Math.sin(pt.ph + age * pt.fq) * pt.sw) * dt; pt.y += pt.vy * dt;
      var fin = Math.min(1, age / (pt.k === 2 ? 0.3 : 0.05)), f = pt.life / pt.max;
      pt.a = fin * f * Math.sqrt(f);
      if (pt.k === 0) pt.a *= 0.74 + 0.26 * Math.sin(age * pt.tw + pt.ph);
      keep.push(pt);
    }
    this.particles = ps = keep;
    g.globalCompositeOperation = 'lighter';
    // mist and motes
    for (i = 0; i < ps.length; i++) {
      pt = ps[i];
      if (pt.k === 0) continue;
      age = pt.max - pt.life;
      if (pt.k === 2) { sz = pt.s * 2 * (1 + age * 0.55); g.globalAlpha = clamp(pt.a * 0.085, 0, 1); this._spr(A['soft' + pt.h], pt.x - sz / 2, pt.y - sz / 2, sz, sz); }
      else { sz = pt.s * 2.4; g.globalAlpha = clamp(pt.a * 0.32, 0, 1); this._spr(A['dot' + pt.h], pt.x - sz / 2, pt.y - sz / 2, sz, sz); }
    }
    // motion trails of the sparks
    g.lineCap = 'round';
    var hand = '';
    for (i = 0; i < ps.length; i++) {
      pt = ps[i];
      if (pt.k !== 0) continue;
      var tx = pt.vx * 0.045, ty = pt.vy * 0.045;
      if (tx * tx + ty * ty < 4 * S * S) continue;
      if (pt.h !== hand) { hand = pt.h; g.strokeStyle = X.trail[hand]; }
      g.lineWidth = pt.s * 0.8;
      g.globalAlpha = clamp(pt.a * 0.3, 0, 1);
      g.beginPath(); g.moveTo(pt.x, pt.y); g.lineTo(pt.x - tx, pt.y - ty); g.stroke();
    }
    // halos, then the crisp cores
    for (i = 0; i < ps.length; i++) {
      pt = ps[i];
      if (pt.k !== 0) continue;
      sz = pt.s * 8;
      g.globalAlpha = clamp(pt.a * 0.7, 0, 1);
      this._spr(A['spark' + pt.h], pt.x - sz / 2, pt.y - sz / 2, sz, sz);
    }
    g.fillStyle = X.sparkCore;
    for (i = 0; i < ps.length; i++) {
      pt = ps[i];
      if (pt.k !== 0) continue;
      sz = pt.s * 1.15;
      g.globalAlpha = clamp(pt.a, 0, 1);
      g.fillRect(pt.x - sz / 2, pt.y - sz / 2, sz, sz);
    }
    g.globalAlpha = 1;
    g.globalCompositeOperation = 'source-over';
  };

  // ======================================================================== video export
  // Renders a song to an H.264 stream with the player's own Renderer, one frame
  // at a time (no frame is ever dropped, unlike a screen capture), encoded by
  // WebCodecs (the GPU's encoder when there is one), plus the piano audio rendered
  // offline by the player's own Engine (it sounds exactly like Play). The bytes go
  // to a sink, which writes the file (the desktop app muxes them into an MP4):
  //   sink.begin(info) -> Promise    {width, height, fps, codec, description (avcC
  //                                    Uint8Array), frames, duration, preroll, sampleRate}
  //   sink.audio(Int16Array interleaved stereo, sampleRate) -> Promise   (audio: 'piano')
  //   sink.video(Uint8Array) -> Promise   frames packed as [u32 size][u8 key][u32 index]
  //                                       + data, little endian, in decode order
  // Video time v shows song time v - preroll.
  function avcCodec(w, h, fps) {
    var fs = Math.ceil(w / 16) * Math.ceil(h / 16), mbs = fs * fps;
    var L = [[245760, 8192, '28'], [522240, 8704, '2a'], [589824, 22080, '32'], [983040, 36864, '33'],
             [2073600, 36864, '34'], [4177920, 139264, '3c'], [8355840, 139264, '3d']];
    for (var i = 0; i < L.length; i++) if (mbs <= L[i][0] && fs <= L[i][1]) return 'avc1.6400' + L[i][2];
    return 'avc1.64003d';
  }

  function interleave16(buf, gain) {
    var n = buf.length, a = buf.getChannelData(0), b = buf.numberOfChannels > 1 ? buf.getChannelData(1) : a;
    var out = new Int16Array(n * 2), x, y, gn = gain || 1;
    for (var i = 0; i < n; i++) {
      x = a[i] * gn; y = b[i] * gn;
      out[2 * i] = x <= -1 ? -32768 : (x >= 1 ? 32767 : Math.round(x * 32767));
      out[2 * i + 1] = y <= -1 ? -32768 : (y >= 1 ? 32767 : Math.round(y * 32767));
    }
    return out;
  }


  // Loudness for a video: the loud half of the music at about -18 dBFS RMS (piano
  // on YouTube), peaks kept under -1 dBFS. Returns the gain to apply.
  function loudnessGain(buf) {
    var n = buf.length, sr = buf.sampleRate || 48000, a = buf.getChannelData(0),
        b = buf.numberOfChannels > 1 ? buf.getChannelData(1) : a;
    var blk = Math.max(1, Math.round(sr * 0.4)), ms = [], peak = 0;
    for (var i = 0; i < n; i += blk) {
      var e = Math.min(n, i + blk), acc = 0;
      for (var j = i; j < e; j++) {
        var x = a[j], y = b[j];
        acc += x * x + y * y;
        if (x > peak) peak = x; else if (-x > peak) peak = -x;
        if (y > peak) peak = y; else if (-y > peak) peak = -y;
      }
      ms.push(acc / (2 * (e - i)));
    }
    ms.sort(function (p, q) { return q - p; });
    var top = ms.slice(0, Math.max(1, Math.ceil(ms.length / 2))), m = 0;
    for (i = 0; i < top.length; i++) m += top[i];
    var rms = Math.sqrt(m / top.length);
    if (!(rms > 1e-6) || !(peak > 1e-6)) return 1;
    return clamp(Math.min(0.126 / rms, 0.891 / peak), 0.25, 12);
  }

  // The piano for an export, as fast as the machine allows: the notes are split
  // into groups rendered by several OfflineAudioContexts at once (each on its own
  // audio thread), without the master compressor; their sum then goes through the
  // compressor once. Everything before the compressor is linear (voices, filters,
  // reverb), so this equals one long render up to float rounding.
  function renderPiano(song, bank, pre, dur, SR, o) {
    var OAC = root.OfflineAudioContext || root.webkitOfflineAudioContext;
    if (!OAC) return Promise.reject(new Error('no OfflineAudioContext'));
    var total = Math.ceil(dur * SR), notes = song.notes, prog = o.onProgress || function () {};
    var cores = (root.navigator && root.navigator.hardwareConcurrency) || 4;
    var K = o.groups || clamp(Math.min(cores - 1, Math.ceil(song.duration / 12)), 1, 8);
    var per = Math.max(1, Math.ceil(notes.length / K)), groups = [], i, k;
    for (k = 0; k * per < notes.length; k++) {
      var i0 = k * per, i1 = Math.min(notes.length, i0 + per), end = 0;
      for (i = i0; i < i1; i++) if (notes[i].soundEnd > end) end = notes[i].soundEnd;
      groups.push({ i0: i0, i1: i1, a: notes[i0].start, end: end });
    }
    var mix = [new Float32Array(total), new Float32Array(total)], done = 0;
    return Promise.all(groups.map(function (gr) {
      var idx0 = Math.max(0, Math.floor((pre + gr.a - 0.05) * SR)), G = idx0 / SR;
      // voices end <= 3.6 s after their release; + the reverb's 2.4 s tail
      var len = Math.max(128, Math.min(total - idx0, Math.ceil((pre + gr.end + 6.5 - G) * SR)));
      var oac = new OAC(2, len, SR);
      var sub = Object.create(song);
      sub.events = song.events.filter(function (e) { return e.n >= gr.i0 && e.n < gr.i1; });
      var eng = new Engine(sub, { audioContext: oac, manualTick: true, reverb: o.reverb, dry: true });
      eng.bank = bank;
      eng.renderOffline(gr.a, pre + gr.a - G, { held: false });
      return oac.startRendering().then(function (buf) {
        if (o.check) o.check();
        for (var ch = 0; ch < 2; ch++) {
          var src = buf.getChannelData(Math.min(ch, buf.numberOfChannels - 1)), dst = mix[ch];
          var m = Math.min(src.length, total - idx0);
          for (var j = 0; j < m; j++) dst[idx0 + j] += src[j];
        }
        done++;
        prog(0.85 * done / groups.length);
      });
    })).then(function () {
      var oac = new OAC(2, total, SR), b = oac.createBuffer(2, total, SR);
      b.copyToChannel(mix[0], 0); b.copyToChannel(mix[1], 1);
      mix = null;
      var srcNode = oac.createBufferSource(), m = masterChain(oac);
      srcNode.buffer = b;
      srcNode.connect(m.input); m.output.connect(oac.destination);
      srcNode.start(0);
      return oac.startRendering();
    });
  }

  function exportVideo(opts, sink) {
    opts = opts || {};
    var VE = root.VideoEncoder, VF = root.VideoFrame;
    if (!VE || !VF) return Promise.reject(new Error('this browser cannot encode video (no WebCodecs)'));
    var song = opts.song || loadSong(opts.midi);
    if (!opts.song && typeof opts.firstBar === 'number' && opts.firstBar !== 1) {
      song.measures.forEach(function (m) { m.n += opts.firstBar - 1; });
    }
    var W = Math.max(64, Math.round(opts.width || 1920) & ~1), H = Math.max(64, Math.round(opts.height || 1080) & ~1);
    var fps = opts.fps || 60, SR = 48000;
    var pre = opts.preroll != null ? +opts.preroll : 2, tail = opts.tail != null ? +opts.tail : 3;
    var dur = pre + song.duration + tail, frames = Math.ceil(dur * fps);
    var signal = opts.signal || {}, prog = typeof opts.onProgress === 'function' ? opts.onProgress : function () {};
    var view = opts.view || {};
    var codec = avcCodec(W, H, fps);
    var bitrate = opts.bitrate || Math.round(clamp(W * H * fps * 0.13, 4e6, 120e6));
    var enc = null, audioPcm = null;

    function check() {
      if (signal.aborted) { var e = new Error('cancelled'); e.cancelled = true; throw e; }
    }

    function renderAudio() {
      if (opts.audio !== 'piano') return Promise.resolve(null);
      prog('audio', 0);
      return renderPiano(song, opts.bank || null, pre, dur, SR, {
        reverb: opts.reverb !== false, groups: opts.audioGroups, check: check,
        onProgress: function (f) { prog('audio', f); }
      }).then(function (buf) {
        check();
        prog('audio', 1);
        return interleave16(buf, opts.normalize === false ? 1 : loudnessGain(buf));
      });
    }

    var canvas = opts.canvas || makeCanvas(W, H);
    var base = W >= H ? 1920 : 1080, cssW = base, cssH = base * H / W;
    var r = new Renderer(canvas, song, {
      theme: view.theme, fall: view.fall, labels: view.labels, range: view.range,
      particles: view.particles !== false, bars: view.bars !== false, pedal: false, firstBar: 1,
      title: opts.title || '', subtitle: opts.subtitle || '', titleCard: !!opts.titleCard,
      progress: !!opts.progress, watermark: opts.watermark || ''
    });
    r.setSize(cssW, cssH, W / cssW);

    var pending = [], pendingBytes = 0, desc = null, encErr = null, begun = false;
    function drain(force) {
      if (encErr) return Promise.reject(encErr);
      if (!pending.length || (!force && pendingBytes < 4e6)) return Promise.resolve();
      var p0 = Promise.resolve();
      if (!begun) {
        if (!desc) return force ? Promise.reject(new Error('the video encoder gave no stream header')) : p0;
        begun = true;
        p0 = Promise.resolve(sink.begin({ width: W, height: H, fps: fps, codec: codec, description: desc,
                                          frames: frames, duration: dur, preroll: pre, sampleRate: SR,
                                          audio: !!audioPcm }))
          .then(function () { if (audioPcm) { var a = audioPcm; audioPcm = null; return sink.audio(a, SR); } });
      }
      var batch = pending, size = pendingBytes;
      pending = []; pendingBytes = 0;
      return p0.then(function () {
        var out = new Uint8Array(size), dv = new DataView(out.buffer), o = 0;
        batch.forEach(function (c) {
          dv.setUint32(o, c.data.length, true); dv.setUint8(o + 4, c.key ? 1 : 0); dv.setUint32(o + 5, c.idx, true);
          out.set(c.data, o + 9); o += 9 + c.data.length;
        });
        return sink.video(out);
      });
    }
    function dequeued() {
      return new Promise(function (res) {
        if (enc.encodeQueueSize <= 4) { res(); return; }
        if ('ondequeue' in enc) enc.addEventListener('dequeue', function () { res(); }, { once: true });
        else setTimeout(res, 2);
      });
    }

    function configure() {
      var cfg = { codec: codec, width: W, height: H, framerate: fps, bitrate: bitrate, bitrateMode: 'variable',
                  hardwareAcceleration: 'prefer-hardware', avc: { format: 'avc' } };
      return VE.isConfigSupported(cfg).then(function (s) {
        if (s.supported) return cfg;
        cfg.hardwareAcceleration = 'no-preference';
        return VE.isConfigSupported(cfg).then(function (s2) {
          if (!s2.supported) throw new Error('this computer cannot encode ' + W + 'x' + H + ' at ' + fps + ' fps (' + codec + ')');
          return cfg;
        });
      });
    }

    var t0 = 0, i = 0;
    function loop() {
      for (;;) {
        check();
        if (encErr) throw encErr;
        if (i >= frames) return Promise.resolve();
        var vt = i / fps;
        r.draw(vt - pre, 1 / fps, { videoTime: vt, spawn: true });
        var vf = new VF(canvas, { timestamp: Math.round(i * 1e6 / fps), duration: Math.round(1e6 / fps) });
        enc.encode(vf, { keyFrame: i % (fps * 2) === 0 });
        vf.close();
        if (i % 8 === 0) prog('video', i / frames, canvas, { fps: i / Math.max(1e-3, (perfNow() - t0) / 1000), frame: i, frames: frames });
        i++;
        if (enc.encodeQueueSize > 4 || pendingBytes >= 4e6) return dequeued().then(function () { return drain(false); }).then(loop);
      }
    }

    return renderAudio().then(function (pcm) {
      audioPcm = pcm;
      check();
      return configure();
    }).then(function (cfg) {
      enc = new VE({
        output: function (chunk, meta) {
          var d = meta && meta.decoderConfig && meta.decoderConfig.description;
          if (d && !desc) desc = ArrayBuffer.isView(d) ? new Uint8Array(d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength)) : new Uint8Array(d.slice(0));
          var b = new Uint8Array(chunk.byteLength);
          chunk.copyTo(b);
          pending.push({ key: chunk.type === 'key', idx: Math.round(chunk.timestamp * fps / 1e6), data: b });
          pendingBytes += b.length + 9;
        },
        error: function (e) { encErr = e instanceof Error ? e : new Error(String(e && e.message || e)); }
      });
      enc.configure(cfg);
      t0 = perfNow();
      prog('video', 0, canvas, { fps: 0, frame: 0, frames: frames });
      return loop();
    }).then(function () {
      return enc.flush();
    }).then(function () {
      return drain(true);
    }).then(function () {
      prog('video', 1, canvas, { fps: frames / Math.max(1e-3, (perfNow() - t0) / 1000), frame: frames, frames: frames });
      return { frames: frames, duration: dur, width: W, height: H, fps: fps, codec: codec, bitrate: bitrate, preroll: pre };
    }).finally(function () {
      if (enc && enc.state !== 'closed') { try { enc.close(); } catch (e) { /* closed */ } }
    });
  }

  function create(container, opts) {
    if (!container || !container.appendChild) throw new Error('S2SPlayer.create: a container element is required');
    opts = opts || {};
    var song = loadSong(opts.midi);
    // number shown for the first MIDI bar: an aligned synthesia.mid opens with a
    // lead-in bar before the sheet's bar 1, so the host passes firstBar: 0 and the
    // bar numbers match the printed sheet (bars before 1 are labelled "Lead-in")
    if (typeof opts.firstBar === 'number' && opts.firstBar !== 1) {
      song.measures.forEach(function (m) { m.n += opts.firstBar - 1; });
    }
    var engine = new Engine(song, opts);
    var duration = song.duration;
    var reduced = !!(root.matchMedia && root.matchMedia('(prefers-reduced-motion: reduce)').matches);
    var mode = 'midi', destroyed = false, hasAudio = false, audio = null;
    var audioOffset = +opts.audioOffset || 0;
    var loopA = null, loopB = null;
    var zoom = 1;

    // ------------------------------------------------------------ DOM
    var rootEl = el('div', 's2s-player');
    rootEl.setAttribute('tabindex', '0');
    rootEl.setAttribute('data-theme', opts.theme || 'dark');
    rootEl.setAttribute('role', 'application');
    rootEl.setAttribute('aria-label', 'Piano player' + (opts.title ? ': ' + opts.title : ''));
    rootEl.innerHTML =
      '<div class="s2s-stage">' +
        '<canvas class="s2s-canvas"></canvas>' +
        '<div class="s2s-hud">' +
          '<div class="s2s-titlebox"><div class="s2s-title"></div><div class="s2s-sub"></div></div>' +
          '<div class="s2s-chips">' +
            '<button type="button" class="s2s-chip s2s-hand" data-hand="R" title="Mute / unmute right hand"><i></i>Right</button>' +
            '<button type="button" class="s2s-chip s2s-hand" data-hand="L" title="Mute / unmute left hand"><i></i>Left</button>' +
            '<div class="s2s-chip s2s-pedal" title="Sustain pedal">' + ICONS.pedal + '<span>Pedal</span></div>' +
          '</div>' +
        '</div>' +
        '<div class="s2s-center"><div class="s2s-bigplay">' + ICONS.play + '</div>' +
          '<div class="s2s-hint"><span class="s2s-kbd">Space</span> play &nbsp;·&nbsp; <span class="s2s-kbd">&larr;</span><span class="s2s-kbd">&rarr;</span> seek &nbsp;·&nbsp; <span class="s2s-kbd">&uarr;</span><span class="s2s-kbd">&darr;</span> speed &nbsp;·&nbsp; <span class="s2s-kbd">L</span> loop</div></div>' +
        '<div class="s2s-loading"><span>Loading piano</span><div class="s2s-loadbar"><i></i></div></div>' +
      '</div>' +
      '<div class="s2s-bar">' +
        '<div class="s2s-seek" role="slider" aria-label="Seek" tabindex="-1">' +
          '<canvas class="s2s-mini"></canvas>' +
          '<div class="s2s-seek-played"><canvas class="s2s-mini s2s-mini-hot"></canvas></div>' +
          '<div class="s2s-seek-loop"><b>A</b><b>B</b></div>' +
          '<div class="s2s-seek-line"><div class="s2s-seek-fill"></div></div>' +
          '<div class="s2s-seek-thumb"></div>' +
          '<div class="s2s-seek-tip"></div>' +
        '</div>' +
        '<div class="s2s-row">' +
          '<button type="button" class="s2s-btn s2s-play" title="Play / pause (Space)">' + ICONS.play + '</button>' +
          '<button type="button" class="s2s-btn s2s-back" title="Back 5 s (&larr;)">' + ICONS.back + '</button>' +
          '<button type="button" class="s2s-btn s2s-fwd" title="Forward 5 s (&rarr;)">' + ICONS.fwd + '</button>' +
          '<div class="s2s-time"><b class="s2s-tcur">0:00</b><span> / </span><span class="s2s-tdur">0:00</span></div>' +
          '<div class="s2s-spacer"></div>' +
          '<div class="s2s-group s2s-rate" title="Speed (&uarr;/&darr;, double-click to reset)">' +
            '<button type="button" class="s2s-btn s2s-mini-btn s2s-slower" aria-label="Slower">' + ICONS.minus + '</button>' +
            '<input class="s2s-range" type="range" min="0.5" max="2" step="0.05" value="1" aria-label="Speed">' +
            '<button type="button" class="s2s-btn s2s-mini-btn s2s-faster" aria-label="Faster">' + ICONS.plus + '</button>' +
            '<output class="s2s-rateval">1.00&times;</output>' +
          '</div>' +
          '<div class="s2s-seg s2s-mode" role="radiogroup" aria-label="Sound">' +
            '<div class="s2s-seg-pill"></div>' +
            '<button type="button" data-mode="midi" role="radio" title="Play the MIDI on the piano">MIDI</button>' +
            '<button type="button" data-mode="original" role="radio" title="Play the original recording">Original</button>' +
            '<button type="button" data-mode="both" role="radio" title="Play both together">Both</button>' +
          '</div>' +
          '<button type="button" class="s2s-btn s2s-loop" title="Loop A–B (L)">' + ICONS.loop + '<span class="s2s-loop-label"></span></button>' +
          '<button type="button" class="s2s-btn s2s-design" title="Design and view (D)" aria-haspopup="dialog">' + ICONS.palette + '</button>' +
          '<button type="button" class="s2s-btn s2s-full" title="Full screen (F)">' + ICONS.expand + '</button>' +
        '</div>' +
      '</div>' +
      '<div class="s2s-panel" role="dialog" aria-label="Design and view">' +
        '<div class="s2s-panel-head">Design</div>' +
        '<div class="s2s-themes"></div>' +
        '<div class="s2s-field"><span>Note speed</span><input class="s2s-range s2s-fall" type="range" min="0" max="1" step="0.01" aria-label="Note speed"><output class="s2s-fallval"></output></div>' +
        '<div class="s2s-field"><span>Note names</span><div class="s2s-opts" data-opt="labels"><button type="button" data-v="off">Off</button><button type="button" data-v="notes">On notes</button><button type="button" data-v="keys">On keys</button><button type="button" data-v="both">Both</button></div></div>' +
        '<div class="s2s-field"><span>Keyboard</span><div class="s2s-opts" data-opt="range"><button type="button" data-v="full">88 keys</button><button type="button" data-v="fit">Fit the song</button></div></div>' +
        '<div class="s2s-field"><span>Effects</span><div class="s2s-opts s2s-toggles"><button type="button" data-t="particles">Particles</button><button type="button" data-t="bars">Bar lines</button><button type="button" data-t="clean">Clean view</button></div></div>' +
        '<div class="s2s-panel-foot">Clean view hides the controls while playing; move the mouse to bring them back. <span class="s2s-kbd">D</span> next design &nbsp;<span class="s2s-kbd">F</span> full screen</div>' +
      '</div>';
    container.appendChild(rootEl);

    function q(sel) { return rootEl.querySelector(sel); }
    var stage = q('.s2s-stage'), canvas = q('.s2s-canvas');
    var titleEl = q('.s2s-title'), subEl = q('.s2s-sub'), pedalEl = q('.s2s-pedal');
    var centerEl = q('.s2s-center'), loadingEl = q('.s2s-loading'), loadBarEl = q('.s2s-loadbar i');
    var playBtn = q('.s2s-play'), tcur = q('.s2s-tcur'), tdur = q('.s2s-tdur');
    var seekEl = q('.s2s-seek'), miniCold = seekEl.querySelector('canvas'), playedEl = q('.s2s-seek-played'),
        miniHot = q('.s2s-mini-hot'), fillEl = q('.s2s-seek-fill'), thumbEl = q('.s2s-seek-thumb'),
        tipEl = q('.s2s-seek-tip'), loopRegion = q('.s2s-seek-loop');
    var rangeEl = q('.s2s-range'), rateVal = q('.s2s-rateval');
    var modeEl = q('.s2s-mode'), pillEl = q('.s2s-seg-pill'), loopBtn = q('.s2s-loop'), loopLabel = q('.s2s-loop-label');
    var handBtns = rootEl.querySelectorAll('.s2s-hand');
    var designBtn = q('.s2s-design'), fullBtn = q('.s2s-full'), panelEl = q('.s2s-panel'), themesEl = q('.s2s-themes'),
        fallEl = q('.s2s-fall'), fallVal = q('.s2s-fallval');

    var title = opts.title || '';
    titleEl.textContent = title || 'Sheet2Synth';
    tdur.textContent = fmtTime(duration);

    // ------------------------------------------------------------ view: renderer + design
    var PREF_KEY = 's2s-player-view';
    function loadPrefs() {
      try { var v = root.localStorage && root.localStorage.getItem(PREF_KEY); return v ? JSON.parse(v) : {}; } catch (e) { return {}; }
    }
    var view = { theme: 'recital', fall: 3.0, labels: 'off', range: 'full', particles: true, bars: true, clean: false };
    (function (pr) {
      for (var k in pr) if (Object.prototype.hasOwnProperty.call(view, k) && pr[k] !== undefined && pr[k] !== null) view[k] = pr[k];
    }(Object.assign({}, loadPrefs(), opts.view || {})));
    if (!THEMES.some(function (th) { return th.id === view.theme; })) view.theme = 'recital';
    view.fall = clamp(+view.fall || 3, 0.8, 8);
    function savePrefs() {
      try { if (root.localStorage) root.localStorage.setItem(PREF_KEY, JSON.stringify(view)); } catch (e) { /* private mode */ }
      if (typeof opts.onView === 'function') { try { opts.onView(Object.assign({}, view)); } catch (e2) { /* host */ } }
    }
    var renderer = new Renderer(canvas, song, { reduced: reduced });
    var dirty = true;
    // redraw on demand: the frame loop runs while playing or while something
    // changed, then stops (a paused, unchanged player costs nothing)
    function kick() {
      dirty = true;
      if (!raf && !destroyed) { lastFrame = perfNow(); raf = requestAnimationFrame(frame); }
    }
    function applyView() {
      renderer.set({ theme: view.theme, fall: view.fall / zoom, labels: view.labels, range: view.range,
                     particles: view.particles, bars: view.bars });
      var T = renderer.T;
      rootEl.style.setProperty('--s2s-rh', T.R);
      rootEl.style.setProperty('--s2s-lh', T.L);
      rootEl.style.setProperty('--s2s-accent-1', T.hit[0]);
      rootEl.style.setProperty('--s2s-accent-2', T.hit[1]);
      if (T.light) rootEl.style.removeProperty('--s2s-bg'); else rootEl.style.setProperty('--s2s-bg', T.bg[0]);
      rootEl.setAttribute('data-design', T.id);
      rootEl.classList.toggle('s2s-clean', !!view.clean);
      drawMini();
      updatePanel();
      kick();
    }
    function setView(patch, persist) {
      var relayout = false;
      for (var k in patch) {
        if (!Object.prototype.hasOwnProperty.call(view, k)) continue;
        if (k === 'clean' && view.clean !== !!patch[k]) relayout = true;
        view[k] = k === 'fall' ? clamp(+patch[k] || 3, 0.8, 8) : (k === 'clean' || k === 'particles' || k === 'bars' ? !!patch[k] : patch[k]);
      }
      applyView();
      if (relayout) layout();
      if (persist !== false) savePrefs();
    }

    // ------------------------------------------------------------ geometry
    var W = 0, H = 0, dpr = 1;
    function layout() {
      var r = stage.getBoundingClientRect();
      W = Math.max(50, Math.round(r.width)); H = Math.max(50, Math.round(r.height));
      dpr = Math.min(root.devicePixelRatio || 1, 3);
      renderer.setSize(W, H, dpr);
      drawMini();
      kick();
    }
    function pps() { return renderer.pps(); }

    // ------------------------------------------------------------ seek bar minimap
    function drawMini() {
      var r = seekEl.getBoundingClientRect(), w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
      var cR = parseColor(renderer.T.R, [245, 165, 36]), cL = parseColor(renderer.T.L, [34, 211, 238]);
      [miniCold, miniHot].forEach(function (cv, hot) {
        cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
        cv.style.width = w + 'px'; cv.style.height = h + 'px';
        var x = cv.getContext('2d');
        x.setTransform(dpr, 0, 0, dpr, 0, 0);
        x.clearRect(0, 0, w, h);
        if (!duration) return;
        var bins = Math.max(1, Math.floor(w / 3)), R = new Float32Array(bins), Lh = new Float32Array(bins), mx = 0, i;
        song.notes.forEach(function (n) {
          var b0 = Math.floor(n.start / duration * bins), b1 = Math.floor(Math.min(n.end, n.start + 0.4) / duration * bins);
          for (var b = Math.max(0, b0); b <= Math.min(bins - 1, b1); b++) { if (n.hand === 'L') Lh[b] += n.vel / 127; else R[b] += n.vel / 127; }
        });
        for (i = 0; i < bins; i++) mx = Math.max(mx, R[i], Lh[i]);
        if (!mx) return;
        var mid = h / 2 - 2, bwid = w / bins;
        for (i = 0; i < bins; i++) {
          var hr = Math.sqrt(R[i] / mx) * (mid - 3), hl = Math.sqrt(Lh[i] / mx) * (mid - 3);
          x.fillStyle = rgba(cR, hot ? 0.85 : 0.22);
          if (hr > 0.5) { x.beginPath(); rr(x, i * bwid + 0.5, mid - hr, bwid - 1, hr, 1); x.fill(); }
          x.fillStyle = rgba(cL, hot ? 0.85 : 0.22);
          if (hl > 0.5) { x.beginPath(); rr(x, i * bwid + 0.5, mid + 1, bwid - 1, hl, 1); x.fill(); }
        }
      });
    }

    // ------------------------------------------------------------ design panel
    themesEl.innerHTML = THEMES.map(function (th) {
      return '<button type="button" class="s2s-theme" data-theme-id="' + th.id + '" title="' + esc(th.name) + '">' +
        '<i style="background:linear-gradient(180deg,' + th.bg[0] + ',' + th.bg[2] + ')">' +
        '<b style="background:' + th.R + ';left:24%;top:12%;height:44%"></b>' +
        '<b style="background:' + th.L + ';left:54%;top:34%;height:30%"></b>' +
        '<u style="background:linear-gradient(90deg,' + th.hit[0] + ',' + th.hit[1] + ')"></u></i>' +
        '<span>' + esc(th.name) + '</span></button>';
    }).join('');
    // note speed: 0 = slow (8 s from top to keys) .. 1 = fast (0.8 s), logarithmic
    function fallToSlider(f) { return clamp(Math.log(8 / f) / Math.log(10), 0, 1); }
    function sliderToFall(x) { return 8 / Math.pow(10, x); }
    function updatePanel() {
      var bs = themesEl.querySelectorAll('.s2s-theme'), i;
      for (i = 0; i < bs.length; i++) bs[i].classList.toggle('is-on', bs[i].getAttribute('data-theme-id') === view.theme);
      var groups = panelEl.querySelectorAll('.s2s-opts[data-opt]');
      for (i = 0; i < groups.length; i++) {
        var key = groups[i].getAttribute('data-opt'), btn = groups[i].querySelectorAll('button');
        for (var j = 0; j < btn.length; j++) btn[j].classList.toggle('is-on', btn[j].getAttribute('data-v') === view[key]);
      }
      var tg = panelEl.querySelectorAll('[data-t]');
      for (i = 0; i < tg.length; i++) tg[i].classList.toggle('is-on', !!view[tg[i].getAttribute('data-t')]);
      var sv = fallToSlider(view.fall);
      fallEl.value = String(sv);
      fallEl.style.setProperty('--fill', (sv * 100) + '%');
      fallVal.textContent = (3 / view.fall).toFixed(1) + '×';
    }
    function openPanel(on) {
      var show = on === undefined ? !panelEl.classList.contains('is-open') : !!on;
      panelEl.classList.toggle('is-open', show);
      designBtn.classList.toggle('is-on', show);
      if (show) updatePanel();
    }
    panelEl.addEventListener('click', function (e) {
      var b = e.target.closest ? e.target.closest('button') : null;
      if (!b) return;
      if (b.hasAttribute('data-theme-id')) setView({ theme: b.getAttribute('data-theme-id') });
      else if (b.hasAttribute('data-t')) { var k = b.getAttribute('data-t'), pt = {}; pt[k] = !view[k]; setView(pt); }
      else if (b.hasAttribute('data-v')) { var o = {}; o[b.parentNode.getAttribute('data-opt')] = b.getAttribute('data-v'); setView(o); }
    });
    fallEl.addEventListener('input', function () { setView({ fall: sliderToFall(+fallEl.value) }); });
    designBtn.addEventListener('click', function (e) { e.stopPropagation(); openPanel(); });
    function outsidePanel(e) {
      if (panelEl.classList.contains('is-open') && !panelEl.contains(e.target) && !designBtn.contains(e.target)) openPanel(false);
    }
    if (root.document) root.document.addEventListener('pointerdown', outsidePanel, true);
    function nextTheme(dir) {
      var i = 0;
      for (var k = 0; k < THEMES.length; k++) if (THEMES[k].id === view.theme) i = k;
      setView({ theme: THEMES[(i + (dir || 1) + THEMES.length) % THEMES.length].id });
    }
    function toggleFull() {
      var d = root.document;
      if (!d) return;
      if (d.fullscreenElement) { if (d.exitFullscreen) d.exitFullscreen(); }
      else if (rootEl.requestFullscreen) {
        var pr = rootEl.requestFullscreen();
        if (pr && pr.catch) pr.catch(function () { /* not allowed */ });
      }
    }
    fullBtn.addEventListener('click', toggleFull);
    // clean view: the controls fade out while playing and come back on mouse movement
    var idleTimer = 0;
    function poke() {
      rootEl.classList.add('s2s-awake');
      clearTimeout(idleTimer);
      idleTimer = setTimeout(function () { rootEl.classList.remove('s2s-awake'); }, 2200);
    }
    rootEl.addEventListener('pointermove', poke);

    // ------------------------------------------------------------ smooth display clock
    // The audio clock advances one audio callback at a time and its output timestamp
    // jitters; notes drawn straight from it shimmer. The display clock runs on
    // performance.now() and is slewed towards the audio clock (it only jumps on a
    // seek, a loop wrap or a stall).
    var clk = { on: false, t: 0, at: 0 };
    function displayTime() {
      var target = engine.time();
      if (!engine.playing) { clk.on = false; return target; }
      var now = perfNow();
      if (!clk.on) { clk.on = true; clk.t = target; clk.at = now; return target; }
      var pred = clk.t + (now - clk.at) / 1000 * engine.rate, err = target - pred;
      if (Math.abs(err) > 0.06) pred = target;
      else pred += err * 0.06;
      clk.t = pred; clk.at = now;
      return clamp(pred, 0, duration);
    }

    // ------------------------------------------------------------ rendering
    var lastT = -1, lastFrame = perfNow(), raf = 0;

    // ------------------------------------------------------------ HUD / transport
    var dragging = false, previewT = null, hud = {};
    function setText(node, key, val) { if (hud[key] !== val) { hud[key] = val; node.textContent = val; } }
    function updateHud(t) {
      setText(tcur, 'tcur', fmtTime(t));
      var frac = duration ? clamp(t / duration, 0, 1) : 0, pct = (frac * 100).toFixed(3) + '%';
      if (hud.pct !== pct) { hud.pct = pct; fillEl.style.width = pct; playedEl.style.width = pct; thumbEl.style.left = pct; }
      var ms = song.measures, bi = upperBound(ms, t + 1e-6, 't') - 1, sub = '';
      if (bi >= 0) sub = (ms[bi].n < 1 ? 'Lead-in' : 'Bar ' + ms[bi].n + ' / ' + ms[ms.length - 1].n) + '  ·  ' + ms[bi].num + '/' + ms[bi].den;
      setText(subEl, 'sub', sub);
      var ped = false, sp = song.pedalSpans;
      var pi = upperBound(sp, t, 'start') - 1;
      if (pi >= 0 && sp[pi].end > t) ped = true;
      if (hud.ped !== ped) { hud.ped = ped; pedalEl.classList.toggle('is-on', ped); }
      var pl = engine.playing || pending;
      if (hud.pl !== pl) {
        hud.pl = pl;
        playBtn.innerHTML = pl ? ICONS.pause : ICONS.play;
        playBtn.setAttribute('aria-label', pl ? 'Pause' : 'Play');
        rootEl.classList.toggle('is-playing', pl);
        centerEl.classList.toggle('is-show', !pl);
      }
    }

    function updateLoopUi() {
      loopBtn.classList.toggle('is-a', loopA !== null && loopB === null);
      loopBtn.classList.toggle('is-on', loopB !== null);
      loopLabel.textContent = loopB !== null ? 'A–B' : (loopA !== null ? 'A…' : '');
      if (loopA !== null && duration) {
        var a = loopA / duration * 100, b = (loopB !== null ? loopB : loopA) / duration * 100;
        loopRegion.style.display = 'block';
        loopRegion.style.left = a + '%';
        loopRegion.style.width = Math.max(0.2, b - a) + '%';
        loopRegion.classList.toggle('is-open', loopB === null);
      } else loopRegion.style.display = 'none';
    }

    function setRateUi(r) {
      rangeEl.value = String(r);
      rangeEl.style.setProperty('--fill', ((r - MIN_RATE) / (MAX_RATE - MIN_RATE) * 100) + '%');
      rateVal.textContent = r.toFixed(2) + '×';
    }

    function updateModeUi() {
      var btns = modeEl.querySelectorAll('button');
      for (var i = 0; i < btns.length; i++) {
        var m = btns[i].getAttribute('data-mode'), on = m === mode;
        btns[i].classList.toggle('is-on', on);
        btns[i].setAttribute('aria-checked', on ? 'true' : 'false');
        btns[i].style.display = (m === 'midi' || hasAudio) ? '' : 'none';
        if (on) { pillEl.style.left = btns[i].offsetLeft + 'px'; pillEl.style.width = btns[i].offsetWidth + 'px'; }
      }
      modeEl.classList.toggle('is-single', !hasAudio);
    }

    // ------------------------------------------------------------ state callback
    var lastEmit = 0, lastSig = '';
    function getState() {
      return { playing: engine.playing || pending, time: engine.time(), duration: duration, mode: mode, rate: engine.rate };
    }
    function emit(force) {
      if (typeof opts.onState !== 'function') return;
      var s = getState(), sig = s.playing + '|' + s.mode + '|' + s.rate + '|' + s.time.toFixed(2), now = perfNow();
      if (!force && (sig === lastSig || (s.playing && now - lastEmit < 100))) return;
      lastSig = sig; lastEmit = now;
      try { opts.onState(s); } catch (e) { if (root.console) console.error(e); }
    }

    // ------------------------------------------------------------ original audio
    if (opts.audioUrl) {
      audio = document.createElement('audio');
      audio.preload = 'auto';
      audio.className = 's2s-audio';
      try { audio.preservesPitch = true; audio.mozPreservesPitch = true; audio.webkitPreservesPitch = true; } catch (e) { /* ignore */ }
      audio.addEventListener('loadedmetadata', function () { hasAudio = true; updateModeUi(); });
      audio.addEventListener('canplay', function () { if (!hasAudio) { hasAudio = true; updateModeUi(); } });
      audio.addEventListener('error', function () {
        hasAudio = false;
        if (mode !== 'midi') api.setMode('midi');
        updateModeUi();
      });
      audio.src = opts.audioUrl;
      rootEl.appendChild(audio);
    }
    // The recording is also decoded and played by the engine on the piano's own clock
    // (sample-exact at 1x). Until that is ready, and at other speeds (pitch), the
    // media element plays it, nudged towards the clock.
    var origState = null;   // null | 'loading' | 'ready' | 'failed'
    function loadOriginal() {
      if (origState || !opts.audioUrl || typeof fetch !== 'function') return;
      var c = engine.ensureCtx();
      if (!c || !c.decodeAudioData) return;
      origState = 'loading';
      fetch(opts.audioUrl).then(function (r) {
        if (!r.ok) throw new Error('HTTP ' + r.status);
        return r.arrayBuffer();
      }).then(function (ab) { return decodeAudio(c, ab); }).then(function (buf) {
        if (destroyed) return;
        origState = 'ready';
        engine.setOriginal(buf, audioOffset);
      }).catch(function () { origState = 'failed'; });
    }
    var lastHardSeek = 0, lastNudge = 0, driftEma = 0;
    function syncAudio(t) {
      if (!audio || !hasAudio) return;
      var want = engine.playing && mode !== 'midi' && !engine.origActive();
      if (!want) { if (!audio.paused) audio.pause(); return; }
      var target = t + audioOffset, now = perfNow(), r = engine.rate;
      if (target < 0) return;
      if (audio.paused) {
        try { audio.currentTime = target; } catch (e) { /* not seekable yet */ }
        audio.playbackRate = r;
        var pr = audio.play();
        if (pr && pr.catch) pr.catch(function () { /* autoplay blocked */ });
        lastHardSeek = now; driftEma = 0;
        return;
      }
      // media currentTime is jittery: smooth it, and touch playbackRate only a few times a second
      var drift = audio.currentTime - target;
      if (Math.abs(drift) > 0.25 && now - lastHardSeek > 400) {
        try { audio.currentTime = target + 0.03 * r; } catch (e) { /* ignore */ }
        audio.playbackRate = r; driftEma = 0; lastHardSeek = now; lastNudge = now;
        return;
      }
      if (now - lastHardSeek < 250) return;            // let the element settle after a seek
      driftEma += (drift - driftEma) * 0.08;
      if (now - lastNudge < 250) return;
      lastNudge = now;
      if (Math.abs(driftEma) > 0.12) {
        try { audio.currentTime = target + 0.03 * r; } catch (e) { /* ignore */ }
        audio.playbackRate = r; driftEma = 0; lastHardSeek = now;
      } else {
        var wantRate = Math.abs(driftEma) > 0.008 ? r * (1 - clamp(driftEma * 1.5, -0.04, 0.04)) : r;
        if (Math.abs(audio.playbackRate - wantRate) > 1e-4) audio.playbackRate = wantRate;
      }
    }

    // ------------------------------------------------------------ samples
    var ready = null, pending = false;
    function ensureBank() {
      if (!ready) {
        loadingEl.classList.add('is-show');
        ready = loadBank(opts, function (f) { loadBarEl.style.width = (f * 100).toFixed(1) + '%'; })
          .catch(function () { return null; })
          .then(function (bank) {
            engine.bank = bank;
            loadingEl.classList.remove('is-show');
            if (!bank) rootEl.classList.add('s2s-nosamples');
            return bank;
          });
      }
      return ready;
    }
    ensureBank();

    // ------------------------------------------------------------ public API
    var api = {
      version: VERSION,
      song: song,
      engine: engine,
      play: function () {
        if (destroyed || engine.playing || pending) return Promise.resolve();
        pending = true;
        var c = engine.ensureCtx();
        if (!c) { pending = false; return Promise.resolve(); }
        var resumed = c.state === 'suspended' && c.resume ? c.resume() : Promise.resolve();
        kick();
        return Promise.all([resumed, ensureBank()]).then(function () {
          if (destroyed || !pending) return;
          pending = false;
          engine.start(engine.pos);
          kick();
          emit(true);
        }, function () { pending = false; emit(true); });
      },
      pause: function () {
        pending = false;
        if (engine.playing) engine.stop(false);
        if (audio && !audio.paused) audio.pause();
        kick(); emit(true);
      },
      toggle: function () { if (engine.playing || pending) api.pause(); else api.play(); },
      seek: function (sec) {
        engine.seek(+sec || 0);
        if (audio && engine.playing && mode !== 'midi' && hasAudio) {
          try { audio.currentTime = engine.pos + audioOffset; } catch (e) { /* ignore */ }
          lastHardSeek = perfNow();
        }
        renderer.reset(); clk.on = false; kick(); emit(true);
      },
      setRate: function (r) {
        engine.setRate(r);
        setRateUi(engine.rate);
        if (audio) audio.playbackRate = engine.rate;
        kick(); emit(true);
      },
      setMode: function (m) {
        if (m !== 'midi' && m !== 'original' && m !== 'both') return;
        if (m !== 'midi' && audio === null) m = 'midi';
        mode = m;
        engine.setMidiLevel(m === 'original' ? 0 : (m === 'both' ? 0.85 : 1));
        engine.setOriginalLevel(m === 'original' ? 1 : (m === 'both' ? 0.85 : 0));
        if (m !== 'midi') loadOriginal();
        if (audio) audio.muted = (m === 'midi');
        updateModeUi(); emit(true);
      },
      setLoop: function (a, b) {
        if (a === null || a === undefined) { loopA = loopB = null; engine.setLoop(null); }
        else {
          loopA = clamp(+a, 0, duration);
          loopB = (b === null || b === undefined) ? null : clamp(+b, 0, duration);
          if (loopB !== null && loopB < loopA) { var tmp = loopA; loopA = loopB; loopB = tmp; }
          if (loopB !== null && loopB - loopA < 0.05) loopB = null;
          engine.setLoop(loopA, loopB);
        }
        updateLoopUi(); kick();
      },
      setHandMuted: function (hand, muted) {
        engine.setHandMuted(hand, muted);
        for (var i = 0; i < handBtns.length; i++) {
          if (handBtns[i].getAttribute('data-hand') === hand) handBtns[i].classList.toggle('is-off', !!muted);
        }
      },
      setZoom: function (z) { zoom = clamp(+z || 1, 0.35, 4); renderer.set({ fall: view.fall / zoom }); kick(); },
      setView: function (patch) { setView(patch || {}); },
      getView: function () { return Object.assign({}, view); },
      renderer: renderer,
      getState: getState,
      focus: function () { try { rootEl.focus({ preventScroll: true }); } catch (e) { rootEl.focus(); } },
      destroy: function () {
        if (destroyed) return;
        destroyed = true;
        cancelAnimationFrame(raf);
        root.removeEventListener('keydown', onKey);
        if (ro) ro.disconnect(); else root.removeEventListener('resize', layout);
        engine.destroy();
        if (audio) { audio.pause(); audio.removeAttribute('src'); try { audio.load(); } catch (e) { /* ignore */ } }
        if (rootEl.parentNode) rootEl.parentNode.removeChild(rootEl);
      }
    };
    engine.onEnded = function () { if (audio && !audio.paused) audio.pause(); kick(); emit(true); };

    // ------------------------------------------------------------ interaction
    playBtn.addEventListener('click', function () { api.toggle(); });
    q('.s2s-back').addEventListener('click', function () { api.seek(engine.time() - 5); });
    q('.s2s-fwd').addEventListener('click', function () { api.seek(engine.time() + 5); });
    q('.s2s-slower').addEventListener('click', function () { api.setRate(Math.round((engine.rate - 0.05) * 20) / 20); });
    q('.s2s-faster').addEventListener('click', function () { api.setRate(Math.round((engine.rate + 0.05) * 20) / 20); });
    rangeEl.addEventListener('input', function () { api.setRate(+rangeEl.value); });
    q('.s2s-rate').addEventListener('dblclick', function () { api.setRate(1); });
    modeEl.addEventListener('click', function (e) {
      var b = e.target.closest ? e.target.closest('button') : null;
      if (b) api.setMode(b.getAttribute('data-mode'));
    });
    loopBtn.addEventListener('click', function () { cycleLoop(); });
    for (var hb = 0; hb < handBtns.length; hb++) {
      handBtns[hb].addEventListener('click', function (e) {
        var h = e.currentTarget.getAttribute('data-hand');
        api.setHandMuted(h, !engine.mute[h]);
      });
    }
    function cycleLoop() {
      var t = engine.time();
      if (loopA === null) api.setLoop(t, null);
      else if (loopB === null) {
        if (t > loopA + 0.05) api.setLoop(loopA, t); else api.setLoop(null);
      } else api.setLoop(null);
    }

    // seek bar
    function fracAt(e) { var r = seekEl.getBoundingClientRect(); return clamp((e.clientX - r.left) / Math.max(1, r.width), 0, 1); }
    function showTip(f) {
      tipEl.textContent = fmtTime(f * duration);
      tipEl.style.left = (f * 100) + '%';
    }
    seekEl.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) return;
      dragging = true; seekEl.classList.add('is-drag');
      try { seekEl.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      var f = fracAt(e); previewT = f * duration; showTip(f);
      if (!engine.playing) api.seek(previewT);
      kick();
      e.preventDefault();
    });
    seekEl.addEventListener('pointermove', function (e) {
      var f = fracAt(e); showTip(f);
      if (dragging) { previewT = f * duration; if (!engine.playing) api.seek(previewT); kick(); }
    });
    function endDrag(e) {
      if (!dragging) return;
      dragging = false; seekEl.classList.remove('is-drag');
      if (e && e.type === 'pointerup') api.seek(fracAt(e) * duration);
      previewT = null; kick();
    }
    seekEl.addEventListener('pointerup', endDrag);
    seekEl.addEventListener('pointercancel', endDrag);

    // stage: click toggles, drag scrubs, wheel scrolls (ctrl+wheel zooms)
    var stageDrag = null;
    canvas.addEventListener('pointerdown', function (e) {
      if (e.button !== 0) return;
      stageDrag = { y: e.clientY, t: engine.time(), moved: false, wasPlaying: engine.playing };
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      api.focus();
    });
    canvas.addEventListener('pointermove', function (e) {
      if (!stageDrag) return;
      var dy = e.clientY - stageDrag.y;
      if (!stageDrag.moved && Math.abs(dy) > 5) { stageDrag.moved = true; if (stageDrag.wasPlaying) api.pause(); }
      if (stageDrag.moved) api.seek(stageDrag.t + dy / pps());
    });
    function stageUp() {
      if (!stageDrag) return;
      var d = stageDrag; stageDrag = null;
      if (!d.moved) api.toggle();
      else if (d.wasPlaying) api.play();
    }
    canvas.addEventListener('pointerup', stageUp);
    canvas.addEventListener('pointercancel', function () { stageDrag = null; });
    canvas.addEventListener('wheel', function (e) {
      e.preventDefault();
      if (e.ctrlKey) { api.setZoom(zoom * Math.pow(1.0015, -e.deltaY)); return; }
      var dt = (e.deltaY || e.deltaX) / pps();
      if (!engine.playing) api.seek(engine.time() - dt);
    }, { passive: false });

    function onKey(e) {
      if (destroyed || e.defaultPrevented || e.altKey || e.metaKey || (e.ctrlKey && e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
      // a player on a hidden tab (still alive, paused) must not react to keys
      // typed elsewhere in the app: Space would start invisible playback
      if (rootEl.getClientRects && !rootEl.getClientRects().length) return;
      if (typeof opts.keyboard === 'function' && !opts.keyboard()) return;   // host says: not now
      var tg = e.target, tag = tg && tg.tagName;
      var inside = tg && rootEl.contains(tg);
      var bodyish = !tg || tg === document.body || tg === document.documentElement;
      if (!inside && !bodyish) return;
      if (tg && (tag === 'TEXTAREA' || tag === 'SELECT' || tg.isContentEditable || (tag === 'INPUT' && tg.type !== 'range'))) return;
      var t = engine.time(), step = e.shiftKey ? 1 : 5;
      switch (e.key) {
        case ' ': case 'Spacebar': case 'k': case 'K': api.toggle(); break;
        case 'ArrowLeft': api.seek(t - step); break;
        case 'ArrowRight': api.seek(t + step); break;
        case 'ArrowUp': api.setRate(Math.round((engine.rate + 0.05) * 20) / 20); break;
        case 'ArrowDown': api.setRate(Math.round((engine.rate - 0.05) * 20) / 20); break;
        case 'Home': api.seek(loopA !== null && loopB !== null ? loopA : 0); break;
        case 'End': api.seek(duration); break;
        case 'l': case 'L': cycleLoop(); break;
        case 'm': case 'M':
          if (hasAudio) api.setMode(mode === 'midi' ? 'original' : (mode === 'original' ? 'both' : 'midi'));
          break;
        case '0': api.setRate(1); break;
        case 'd': case 'D': nextTheme(e.shiftKey ? -1 : 1); break;
        case 'f': case 'F': toggleFull(); break;
        case 'n': case 'N': setView({ labels: { off: 'notes', notes: 'keys', keys: 'both', both: 'off' }[view.labels] || 'off' }); break;
        case 'c': case 'C': setView({ clean: !view.clean }); break;
        case 'Escape': if (panelEl.classList.contains('is-open')) { openPanel(false); break; } return;
        case '+': case '=': api.setZoom(zoom * 1.15); break;
        case '-': case '_': api.setZoom(zoom / 1.15); break;
        default: return;
      }
      e.preventDefault();
    }
    root.addEventListener('keydown', onKey);

    // ------------------------------------------------------------ sizing + frame loop
    var ro = null;
    if (root.ResizeObserver) { ro = new root.ResizeObserver(function () { layout(); updateModeUi(); }); ro.observe(rootEl); }
    else root.addEventListener('resize', layout);

    function frame() {
      raf = 0;
      if (destroyed) return;
      var now = perfNow(), dt = Math.min(0.1, (now - lastFrame) / 1000);
      lastFrame = now;
      engine.update();
      var t = previewT !== null ? previewT : displayTime();
      syncAudio(engine.time());
      if (!dirty && !engine.playing && !pending && !renderer.particles.length && t === lastT) return;   // idle: stop
      raf = requestAnimationFrame(frame);
      dirty = false;
      renderer.draw(t, dt, { spawn: engine.playing && previewT === null });
      lastT = t;
      updateHud(t);
      emit(false);
    }

    layout();
    applyView();
    setRateUi(1);
    updateLoopUi();
    api.setMode('midi');
    updateHud(0);
    if (opts.autoplay) api.play();
    raf = requestAnimationFrame(frame);
    return api;
  }

  return {
    version: VERSION,
    create: create,
    exportVideo: exportVideo,
    themes: THEMES.map(function (t) { return { id: t.id, name: t.name, light: !!t.light, R: t.R, L: t.L, bg: t.bg.slice(), hit: t.hit.slice() }; }),
    core: {
      Renderer: Renderer, THEMES: THEMES, avcCodec: avcCodec, interleave16: interleave16, noteName: noteName,
      renderPiano: renderPiano, loudnessGain: loudnessGain, masterChain: masterChain,
      parseMidi: parseMidi, buildSong: buildSong, loadSong: loadSong, Engine: Engine, Bank: Bank,
      loadBank: loadBank, detectOnset: detectOnset, velGain: velGain, releaseTau: releaseTau,
      SAMPLE_NAMES: SAMPLE_NAMES,
      LOOKAHEAD: LOOKAHEAD, START_DELAY: START_DELAY, SEEK_DELAY: SEEK_DELAY, ONSET_BACKOFF: ONSET_BACKOFF,
      DAMP_TAU: DAMP_TAU, LOOP_TAU: LOOP_TAU, KILL_TAU: KILL_TAU
    }
  };
}));
