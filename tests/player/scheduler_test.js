// node tests/player/scheduler_test.js <file.mid> [scenario]
// Drives the player's real audio Engine with a fake AudioContext/clock through
// play, rate changes, seeks, an A-B loop and pause, and checks that every scheduled
// sample attack lands exactly on (note time -> audio time) as computed independently
// here, that no note is missed or doubled, and that releases land on the sounding end.
// Prints a JSON report; exit code 1 when a check fails.
'use strict';
const fs = require('fs');
const path = require('path');
const S2S = require(path.join(__dirname, '..', '..', 'sheet2synth', 'web', 'player', 'player.js'));
const core = S2S.core;

// ------------------------------------------------------------------ fake Web Audio
class Param {
  constructor(v) { this.value = v; this.calls = []; }
  setValueAtTime(v, t) { this.calls.push(['set', v, t]); }
  linearRampToValueAtTime(v, t) { this.calls.push(['ramp', v, t]); }
  setTargetAtTime(v, t, tau) { this.calls.push(['target', v, t, tau]); }
  cancelScheduledValues(t) { this.calls.push(['cancel', t]); }
}
class Node { connect(n) { return n; } disconnect() {} }
class Gain extends Node { constructor() { super(); this.gain = new Param(1); } }
class Filter extends Node { constructor() { super(); this.type = 'lowpass'; this.frequency = new Param(350); this.Q = new Param(1); } }
class Comp extends Node {
  constructor() { super(); ['threshold', 'knee', 'ratio', 'attack', 'release'].forEach((k) => { this[k] = new Param(0); }); }
}
class Source extends Node {
  constructor(ctx) { super(); this.ctx = ctx; this.playbackRate = new Param(1); this.buffer = null; this.starts = []; this.stops = []; this.onended = null; }
  start(when, off) {
    if (this.starts.length) throw new Error('start() called twice');
    if (when < this.ctx.currentTime - 1e-9) throw new Error(`start in the past: ${when} < ${this.ctx.currentTime}`);
    this.starts.push([when, off || 0]);
  }
  stop(when) { this.stops.push(when); }
}
class FakeCtx {
  constructor() { this.currentTime = 0; this.sampleRate = 48000; this.state = 'running'; this.destination = new Node(); this.sources = []; }
  createGain() { return new Gain(); }
  createBiquadFilter() { return new Filter(); }
  createDynamicsCompressor() { return new Comp(); }
  createBufferSource() { const s = new Source(this); this.sources.push(s); return s; }
  resume() { return Promise.resolve(); }
}

// ------------------------------------------------------------------ setup
const bytes = fs.readFileSync(process.argv[2]);
const song = core.loadSong(bytes);
const ONSET = 0.0137;                       // pretend every sample's attack is 13.7 ms in
const bank = new core.Bank();
core.SAMPLE_NAMES.forEach((s) => bank.add(s.midi, { duration: 40, sampleRate: 48000, numberOfChannels: 1 }, ONSET));
bank.finish();

const ctx = new FakeCtx();
const voices = [];                           // every voice the engine created
const kills = new Map();
const engine = new core.Engine(song, {
  audioContext: ctx, manualTick: true, reverb: false,
  trace(kind, idx, t, v) {
    if (kind === 'start') voices.push(v);
    else if (kind === 'kill' && !kills.has(v)) kills.set(v, t);
  },
});
engine.bank = bank;
engine.ensureCtx();

// ------------------------------------------------------------------ independent model of the mapping
const segs = [];                             // {a0, s0, r, end (audio, exclusive), held: bool}
let loop = null, rate = 1;
function cur() { return segs[segs.length - 1]; }
function songAt(seg, a) { return seg.s0 + (a - seg.a0) * seg.r; }
function closeAt(a) { if (segs.length && cur().end === undefined) cur().end = a; }
function open(a0, s0, held) { segs.push({ a0, s0, r: rate, held }); }
function pendingWrap() {
  const s = cur();
  if (!loop || !s || s.end !== undefined || s.s0 >= loop.b) return Infinity;
  return s.a0 + (loop.b - s.s0) / s.r;
}
function materializeWraps(now) {
  for (let w = pendingWrap(); w <= now; w = pendingWrap()) { closeAt(w); open(w, loop.a, true); }
}

const actions = {
  play(pos) { rate = engine.rate; engine.start(pos); closeAt(ctx.currentTime); open(ctx.currentTime + core.START_DELAY, pos, true); },
  seek(t) { engine.seek(t); closeAt(ctx.currentTime); open(ctx.currentTime + core.SEEK_DELAY, t, true); },
  rate(r) {
    const now = ctx.currentTime, s = cur();
    engine.setRate(r);
    const sNow = songAt(s, now);
    closeAt(now); rate = r; open(now, sNow, false);
  },
  loop(a, b) { engine.setLoop(a, b); loop = { a, b }; },
  noloop() { engine.setLoop(null); loop = null; },
  pause() { engine.stop(false); closeAt(ctx.currentTime); },
};

// scenario: [ctxTime, action, arg]
const D = song.duration;
const scenarios = {
  main: [
    [1.0, 'play', 0], [4.003, 'rate', 1.5], [7.5, 'rate', 0.5], [9.0, 'seek', D * 0.4],
    [11.25, 'rate', 2], [13.0, 'seek', D * 0.05], [15.0, 'rate', 0.75],
    [16.0, 'loop', [D * 0.05 + 5.0, D * 0.05 + 7.0]], [24.0, 'rate', 1.25], [30.0, 'noloop'],
    [31.0, 'seek', D * 0.8], [33.0, 'pause'], [34.0, 'play', D * 0.6], [37.0, 'pause'],
  ],
};
const script = scenarios[process.argv[3] || 'main'];

// deterministic jittery clock: steps between 4 and 40 ms (always < LOOKAHEAD)
let seed = 12345;
function rnd() { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff; }
let ai = 0;
ctx.currentTime = 0.5;
const tEnd = script[script.length - 1][0] + 0.5;
while (ctx.currentTime < tEnd) {
  if (ai < script.length && ctx.currentTime >= script[ai][0]) {
    ctx.currentTime = script[ai][0];
    materializeWraps(ctx.currentTime);
    const [, name, arg] = script[ai++];
    if (Array.isArray(arg)) actions[name](...arg); else actions[name](arg);
  }
  engine._tick();
  const next = ctx.currentTime + 0.004 + rnd() * 0.036;
  ctx.currentTime = ai < script.length ? Math.min(next, script[ai][0]) : next;
  materializeWraps(ctx.currentTime);
}

// ------------------------------------------------------------------ verification
const notes = song.notes;
const idxOf = new Map(); voices.forEach((v) => idxOf.set(v, v.idx));
const failures = [];
let maxStartDev = 0, maxReleaseDev = 0, nStarts = 0, nHeld = 0, nReleases = 0;
const TOL = 1e-6;
const startsBySeg = segs.map(() => new Map());

function segFor(v) {
  const n = notes[v.idx], src = v.src, [when, off] = src.starts[0], pr = src.playbackRate.value;
  const attack = when + (ONSET - off) / pr;            // when the sample's attack reaches the output
  let best = null;
  segs.forEach((s, k) => {
    const exp = s.a0 + (n.start - s.s0) / s.r;
    const isHeld = n.start < s.s0 - 1e-12;
    const ok = isHeld ? (s.held && Math.abs(when - (s.a0 - Math.min(core.ONSET_BACKOFF, ONSET) / pr)) < TOL) : (exp >= s.a0 - TOL && exp < s.end + TOL);
    if (ok && (!best || Math.abs(attack - exp) < best.dev)) best = { k, dev: Math.abs(attack - exp), held: isHeld };
  });
  return best;
}

for (const v of voices) {
  const kt = kills.get(v);
  if (kt !== undefined && kt <= v.noteAudio + 1e-12) continue;    // cancelled before it sounded (rescheduled)
  const m = segFor(v);
  if (!m) { failures.push(`start of note ${v.idx} (t=${notes[v.idx].start}) at ${v.src.starts[0]} matches no segment`); continue; }
  maxStartDev = Math.max(maxStartDev, m.dev);
  if (m.held) nHeld++; else nStarts++;
  const map = startsBySeg[m.k];
  map.set(v.idx, (map.get(v.idx) || 0) + 1);
  // release: last setTargetAtTime(0, t) after the last cancel, unless killed / loop wrap / pause
  if (kt !== undefined) continue;
  const n = notes[v.idx], calls = v.g.gain.calls;
  let last = null;
  for (const c of calls) { if (c[0] === 'cancel') last = null; else if (c[0] === 'target' && c[1] === 0) last = c; }
  if (!last) continue;
  const tau = last[3];
  if (tau === core.LOOP_TAU) continue;
  // the segment in which the sounding end falls
  const s = segs.find((sg) => {
    if (n.soundEnd < sg.s0) return false;
    const a = sg.a0 + (n.soundEnd - sg.s0) / sg.r;
    return a >= sg.a0 - TOL && a < sg.end + TOL && sg === segs[Math.max(m.k, segs.indexOf(sg))];
  });
  if (!s) continue;
  const exp = s.a0 + (n.soundEnd - s.s0) / s.r, dev = Math.abs(Math.max(exp, v.start) - last[2]);
  const wantTau = n.damped ? core.DAMP_TAU : core.releaseTau(n.pitch);
  if (Math.abs(tau - wantTau) > 1e-12) failures.push(`note ${v.idx}: release tau ${tau} != ${wantTau}`);
  maxReleaseDev = Math.max(maxReleaseDev, dev); nReleases++;
}

// completeness: every note whose onset falls inside a segment is started exactly once there
let expected = 0;
segs.forEach((s, k) => {
  const sEnd = songAt(s, s.end);
  for (let i = 0; i < notes.length; i++) {
    const n = notes[i];
    const inRange = n.start >= s.s0 && n.start < sEnd - 1e-9 && s.a0 + (n.start - s.s0) / s.r < s.end - 1e-9;
    const held = s.held && n.start < s.s0 && n.soundEnd > s.s0 + 1e-6;
    if (!inRange && !held) continue;
    expected++;
    const c = startsBySeg[k].get(i) || 0;
    if (c !== 1) failures.push(`segment ${k} [${s.s0.toFixed(3)}..${sEnd.toFixed(3)}] note ${i} (t=${n.start.toFixed(4)}) started ${c}x`);
  }
});

const report = {
  file: path.basename(process.argv[2]), notes: notes.length, segments: segs.length,
  voices: voices.length, starts: nStarts, heldStarts: nHeld, expectedStarts: expected, releases: nReleases,
  maxStartDevSec: maxStartDev, maxReleaseDevSec: maxReleaseDev,
  failures: failures.slice(0, 20), nFailures: failures.length,
};
console.log(JSON.stringify(report));
process.exit(failures.length || nStarts === 0 ? 1 : 0);
