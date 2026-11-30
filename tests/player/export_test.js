// node tests/player/export_test.js <file.mid>
// Drives S2SPlayer.exportVideo with fake WebCodecs / canvas / OfflineAudioContext and
// checks what the exporter hands to its sink: every frame once, in order, at the
// right timestamp, key frames every 2 s, the documented packing, audio before video,
// and the piano audio scheduled exactly like live playback (every note's sample attack
// at preroll + its MIDI time). Prints a JSON report; exit code 1 when a check fails.
'use strict';
const fs = require('fs');
const path = require('path');

// ------------------------------------------------------------------ fakes
const gradient = () => ({ addColorStop() {} });
function fakeCtx2d(canvas) {
  const calls = { drawImage: 0, fill: 0, fillRect: 0 };
  return new Proxy({ canvas, calls }, {
    get(t, k) {
      if (k in t) return t[k];
      if (k === 'createLinearGradient' || k === 'createRadialGradient') return gradient;
      if (k === 'measureText') return () => ({ width: 10 });
      if (typeof k === 'string' && k in calls) return () => { calls[k]++; };
      return () => {};
    },
    set(t, k, v) { t[k] = v; return true; },
  });
}
class FakeCanvas {
  constructor(w, h) { this.width = w; this.height = h; this._g = null; }
  getContext() { return this._g || (this._g = fakeCtx2d(this)); }
}
global.OffscreenCanvas = FakeCanvas;

const encoded = [];
let configured = null;
class FakeVideoFrame {
  constructor(src, init) { this.timestamp = init.timestamp; this.duration = init.duration; this.closed = false; }
  close() { this.closed = true; }
}
class FakeVideoEncoder {
  static isConfigSupported(cfg) { return Promise.resolve({ supported: true, config: cfg }); }
  constructor(init) { this.output = init.output; this.error = init.error; this.encodeQueueSize = 0; this.state = 'unconfigured'; this.n = 0; }
  configure(cfg) { configured = cfg; this.state = 'configured'; }
  encode(frame, o) {
    const key = !!(o && o.keyFrame);
    const data = new Uint8Array([0, 0, 0, 2, key ? 0x65 : 0x41, this.n & 255]);
    const chunk = { type: key ? 'key' : 'delta', timestamp: frame.timestamp, byteLength: data.length, copyTo(b) { b.set(data); } };
    const meta = this.n === 0 ? { decoderConfig: { description: new Uint8Array([1, 0x64, 0, 0x2a, 0xff, 0xe1]).buffer } } : undefined;
    this.n++;
    this.output(chunk, meta);
  }
  flush() { return Promise.resolve(); }
  close() { this.state = 'closed'; }
}
global.VideoEncoder = FakeVideoEncoder;
global.VideoFrame = FakeVideoFrame;

class Param { constructor(v) { this.value = v; } setValueAtTime() {} linearRampToValueAtTime() {} setTargetAtTime() {} cancelScheduledValues() {} }
class Node { connect(n) { return n; } disconnect() {} }
const starts = [];
class FakeOAC {
  constructor(ch, length, rate) { this.length = length; this.sampleRate = rate; this.currentTime = 0; this.destination = new Node(); this.sus = []; }
  createGain() { const n = new Node(); n.gain = new Param(1); return n; }
  createBiquadFilter() { const n = new Node(); n.frequency = new Param(1); n.Q = new Param(1); return n; }
  createDynamicsCompressor() { const n = new Node(); ['threshold', 'knee', 'ratio', 'attack', 'release'].forEach((k) => { n[k] = new Param(0); }); return n; }
  createConvolver() { return new Node(); }
  createBuffer(ch, len) { const d = [new Float32Array(len), new Float32Array(len)]; return { length: len, getChannelData: (c) => d[c], copyToChannel: (src, c) => d[c].set(src) }; }
  createBufferSource() {
    const s = new Node(); s.playbackRate = new Param(1);
    s.start = (when, off) => starts.push({ ctx: this, when, off, buffer: s.buffer, rate: s.playbackRate.value });
    s.stop = () => {}; return s;
  }
  suspend(t) { this.sus.push(t); return Promise.resolve(); }
  resume() { return Promise.resolve(); }
  startRendering() {
    const n = this.length, a = new Float32Array(n), b = new Float32Array(n);
    a[0] = 2; b[1] = -2;               // clipping must saturate, not wrap
    return Promise.resolve({ length: n, numberOfChannels: 2, getChannelData: (c) => (c ? b : a) });
  }
}
global.OfflineAudioContext = FakeOAC;

const S2S = require(path.join(__dirname, '..', '..', 'sheet2synth', 'web', 'player', 'player.js'));
const core = S2S.core;

// ------------------------------------------------------------------ run
const bytes = fs.readFileSync(process.argv[2]);
const ONSET = 0.0137;
const bank = new core.Bank();
core.SAMPLE_NAMES.forEach((s) => bank.add(s.midi, { duration: 40, sampleRate: 48000, numberOfChannels: 1, midi: s.midi }, ONSET));
bank.finish();

const FPS = 30, PRE = 1.5, TAIL = 2;
const GROUPS = +(process.argv[3] || 1);
const sink = { order: [], videoBytes: [], audio: null, info: null };
sink.begin = (info) => { sink.order.push('begin'); sink.info = info; return Promise.resolve(); };
sink.audio = (pcm, sr) => { sink.order.push('audio'); sink.audio = { pcm, sr }; return Promise.resolve(); };
sink.video = (u8) => { sink.order.push('video'); sink.videoBytes.push(u8); return Promise.resolve(); };
const progress = [];

S2S.exportVideo({
  midi: bytes, width: 640, height: 360, fps: FPS, preroll: PRE, tail: TAIL, audio: 'piano', bank, audioGroups: GROUPS, normalize: false,
  view: { theme: 'galaxy', labels: 'both', range: 'fit' }, title: 'Test', titleCard: true, progress: true, watermark: 'ch',
  onProgress: (st, f) => progress.push([st, f]),
}, sink).then((res) => {
  const song = core.loadSong(bytes);
  const fails = [];
  const expectFrames = Math.ceil((PRE + song.duration + TAIL) * FPS);
  if (res.frames !== expectFrames) fails.push(`frames ${res.frames} != ${expectFrames}`);
  // unpack the stream
  const frames = [];
  for (const u8 of sink.videoBytes) {
    const dv = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
    let o = 0;
    while (o < u8.length) {
      const size = dv.getUint32(o, true), key = dv.getUint8(o + 4), idx = dv.getUint32(o + 5, true);
      frames.push({ size, key, idx, nal: u8[o + 9 + 4] });
      o += 9 + size;
    }
  }
  if (frames.length !== expectFrames) fails.push(`unpacked ${frames.length} frames`);
  frames.forEach((f, i) => {
    if (f.idx !== i) fails.push(`frame ${i} has index ${f.idx}`);
    if ((i % (FPS * 2) === 0) !== !!f.key) fails.push(`frame ${i} key=${f.key}`);
    if (f.key && f.nal !== 0x65) fails.push(`frame ${i} payload`);
  });
  if (sink.order[0] !== 'begin' || sink.order[1] !== 'audio' || sink.order.slice(2).some((x) => x !== 'video')) fails.push('sink order ' + sink.order.slice(0, 4));
  if (!sink.info || sink.info.preroll !== PRE || sink.info.width !== 640 || !(sink.info.description instanceof Uint8Array)) fails.push('begin info');
  if (configured.codec !== core.avcCodec(640, 360, FPS)) fails.push('codec ' + configured.codec);
  // audio: length, saturation, every note attack at PRE + note.start
  const n = sink.audio && sink.audio.pcm.length / 2;
  if (!sink.audio || sink.audio.sr !== 48000 || n !== Math.ceil((PRE + song.duration + TAIL) * 48000)) fails.push('audio length');
  if (sink.audio && (sink.audio.pcm[0] !== 32767 || sink.audio.pcm[3] !== -32768)) fails.push('audio clipping');
  let worst = 0, missing = 0;
  const voices = starts.filter((s) => s.buffer && s.buffer.midi);
  const G = GROUPS === 1 ? Math.floor((PRE + song.notes[0].start - 0.05) * 48000) / 48000 : 0;
  const attacks = voices.map((s) => G + s.when + Math.min(core.ONSET_BACKOFF, ONSET) / s.rate).sort((a, b) => a - b);
  for (const note of song.notes) {
    const want = PRE + note.start;
    let lo = 0, hi = attacks.length;
    while (lo < hi) { const m = (lo + hi) >> 1; if (attacks[m] < want) lo = m + 1; else hi = m; }
    const d = Math.min(Math.abs((attacks[lo] ?? 1e9) - want), Math.abs((attacks[lo - 1] ?? 1e9) - want));
    if (d > 1e-6) missing++;
    worst = Math.max(worst, d);
  }
  if (GROUPS === 1 && missing) fails.push(`${missing} notes without an attack at preroll + start (worst ${worst})`);
  if (voices.length !== song.notes.length) fails.push(`${voices.length} voices for ${song.notes.length} notes`);
  const ctxs = new Set(voices.map((v) => v.ctx));
  if (ctxs.size !== GROUPS) fails.push(`${ctxs.size} offline contexts for ${GROUPS} groups`);
  // loudness: a quiet render is brought up, a hot one held under -1 dBFS
  const mk = (amp) => { const n = 48000 * 4, d = new Float32Array(n); for (let i = 0; i < n; i++) d[i] = amp * Math.sin(i / 7); return { length: n, sampleRate: 48000, numberOfChannels: 1, getChannelData: () => d }; };
  const gq = core.loudnessGain(mk(0.02)), gh = core.loudnessGain(mk(0.99));
  if (!(Math.abs(0.02 * gq / Math.SQRT2 - 0.126) < 0.01)) fails.push('loudness quiet ' + gq);
  if (!(0.99 * gh <= 0.8911)) fails.push('loudness peak ' + gh);
  if (!progress.some((p) => p[0] === 'audio') || !progress.some((p) => p[0] === 'video' && p[1] === 1)) fails.push('progress');
  const report = { ok: !fails.length, fails: fails.slice(0, 10), frames: frames.length, notes: song.notes.length, voices: voices.length, groups: ctxs.size, worstAttackErr: GROUPS === 1 ? worst : null };
  console.log(JSON.stringify(report));
  process.exit(fails.length ? 1 : 0);
}).catch((e) => { console.log(JSON.stringify({ ok: false, fails: [String(e && e.stack || e)] })); process.exit(1); });
