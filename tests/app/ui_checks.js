// Front-end checks in headless Edge/Chrome (CDP), app in mock mode:
//   - guitar tab is off by default, also for a profile that stored the old default (true)
//   - while a conversion runs, the progress display moves steadily, never backwards, never
//     claims a stage before the backend reports it, and ends at 100 % (the mock reports like the
//     real pipeline with ?coarse=1, and answers every bridge call late with ?lat=)
//   - nothing animates when nothing changes, and the old visual effects are gone
//   node tests/app/ui_checks.js <index.html>     -> JSON on the last line, exit 1 on failure
'use strict';
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const page = path.resolve(process.argv[2] || '');
const exe = [process.env.S2S_BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe'].filter(Boolean).find((p) => fs.existsSync(p));
if (!exe) { console.log(JSON.stringify({ skipped: 'no browser' })); process.exit(0); }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const port = 9650 + Math.floor(Math.random() * 150);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 's2s-ui-'));
const proc = spawn(exe, ['--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`, '--window-size=1500,950', 'about:blank'],
{ stdio: 'ignore' });

async function main() {
  let targets = null;
  for (let i = 0; i < 100 && !targets; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch (e) { await sleep(100); }
  }
  const ws = new WebSocket(targets.find((t) => t.type === 'page').webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r));
  let id = 0; const pending = new Map(); const errors = [];
  ws.addEventListener('message', (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
  });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const js = async (e) => (await send('Runtime.evaluate', { expression: e, awaitPromise: true, returnByValue: true })).result?.result?.value;
  const until = async (e, ms) => { for (let t = 0; t < ms; t += 50) { if (await js(e)) return true; await sleep(50); } return false; };
  const url = (q) => 'file:///' + page.replace(/\\/g, '/') + '?mock=1' + (q || '');
  const load = async (q) => {
    await send('Page.navigate', { url: url(q) });
    await sleep(100);
    await until("document.readyState === 'complete' && window.S2S && S2S.state.loaded", 8000);
  };
  await send('Runtime.enable'); await send('Page.enable');
  const out = { errors };

  /* ---------------------------------------------------------- guitar default */
  await load();
  await js("localStorage.clear(); true");
  await load('&r=1');
  out.guitarFresh = await js("document.querySelector('#opt-guitar').checked");
  await js("localStorage.setItem('s2s.guitar', 'true'); true");     // what the old default stored
  await load('&r=2');
  out.guitarOldStoredTrue = await js("document.querySelector('#opt-guitar').checked");
  await js("document.querySelector('#opt-guitar').click(); true");   // the user turns it on: remembered
  await load('&r=3');
  out.guitarRemembered = await js("document.querySelector('#opt-guitar').checked");
  await js("localStorage.clear(); true");

  /* ------------------------------------------------- idle: nothing animates */
  await load('&r=4');
  await sleep(600);
  out.idleAnimations = await js("document.getAnimations().length");
  out.fxGone = await js("typeof window.FX === 'undefined' && !document.querySelector('script[src*=\"fx.js\"], canvas#confetti, canvas#rain, .aurora')");

  /* ------------------------------------------------------------- progress */
  // coarse reports + late bridge answers, like the real backend under load
  await load('&r=5&coarse=1&lat=150&speed=1.6');
  await js(`(function(){ const a = MockApi.start_convert; MockApi.start_convert = (o) => { window.__opts = o; return a(o); }; return true; })()`);
  await js(`document.querySelector('#source').value = 'https://youtu.be/dQw4w9WgXcQ';
    document.querySelector('#source').dispatchEvent(new Event('input')); true`);
  await sleep(300);
  const t0 = Date.now();
  await js("document.querySelector('#convert-btn').click(); true");
  out.runShownAtOnce = await js("!document.querySelector('#convert-run').hidden");   // optimistic: before the backend answered
  out.submittedGuitar = null;
  const samples = [];
  let switched = 0;
  for (let i = 0; i < 400; i++) {
    const s = await js(`(function(){
      const j = S2S.state.job || {}, st = j.stages || {}, W = { download: 8, frames: 14, omr: 30, transcribe: 20, align: 18, write: 10 };
      const order = ['download', 'frames', 'omr', 'transcribe', 'align', 'write'];
      const cur = order.indexOf(j.stage);
      let upper = 0, tot = 0;   // the most the display may claim: every stage up to the current one complete
      for (let k = 0; k < order.length; k++) { tot += W[order[k]]; if (j.state === 'done' || k <= cur) upper += W[order[k]]; }
      const tr = getComputedStyle(document.querySelector('#overall-fill')).transform;
      const m = /matrix\\(([-\\d.e]+)/.exec(tr);
      const pill = document.querySelector('#job-pill');
      return { t: performance.now(), state: j.state, stage: j.stage, pct: +document.querySelector('#overall-pct').textContent,
        fill: m ? +m[1] : 0, upper: upper / tot * 100, tab: S2S.state.tab,
        pill: pill.hidden ? null : parseInt(document.querySelector('#job-pill-pct').textContent, 10) };
    })()`);
    samples.push(s);
    if (out.submittedGuitar === null) out.submittedGuitar = await js("window.__opts ? window.__opts.guitar : null");
    // look away mid-run and come back, like the user did when the bar seemed stuck
    if (!switched && s.pct >= 30) { switched = 1; await js("S2S.setTab('library'); true"); }
    if (switched === 1 && s.tab === 'library' && samples.filter((x) => x.tab === 'library').length > 12) { switched = 2; await js("S2S.setTab('convert'); true"); }
    if (s.state === 'done' && s.pct === 100) break;
    await sleep(100);
  }
  out.runSeconds = (Date.now() - t0) / 1000;
  const run = samples.filter((s) => s.state === 'running' && s.tab === 'convert');
  let back = 0, maxStall = 0, last = null, overclaim = 0, pillBack = 0, lastPill = null;
  for (const s of samples) {
    if (s.tab === 'convert' && last) {
      if (s.pct < last.pct || s.fill < last.fill - 1e-6) back++;
    }
    if (s.pill !== null) { if (lastPill !== null && s.pill < lastPill) pillBack++; lastPill = s.pill; }
    if (s.state === 'running' && s.pct > s.upper + 0.5) overclaim++;
    if (s.tab === 'convert') last = s;
  }
  // longest time the bar stood still while the job ran (the bug: "it seems to get stuck")
  let since = null;
  for (let i = 1; i < run.length; i++) {
    if (run[i].fill > run[i - 1].fill + 1e-5) since = run[i].t;
    else if (since !== null) maxStall = Math.max(maxStall, run[i].t - since);
    if (since === null) since = run[i].t;
  }
  const pills = samples.filter((s) => s.pill !== null);
  out.progress = { samples: samples.length, backwards: back, pillBackwards: pillBack, overclaims: overclaim,
    maxStallMs: Math.round(maxStall), final: samples.length ? samples[samples.length - 1].pct : null,
    finalState: samples.length ? samples[samples.length - 1].state : null, pillSamples: pills.length,
    pillRange: pills.length ? [pills[0].pill, pills[pills.length - 1].pill] : null,
    distinctPct: new Set(run.map((s) => s.pct)).size };
  await sleep(1500);   // the bar glides the last stretch to 100 % in about a second
  out.doneAnimations = await js("document.getAnimations().filter(a => a.playState === 'running').length");
  out.doneAnimList = await js("document.getAnimations().map(a => (a.animationName || a.transitionProperty) + '@' + (a.effect.target.id || a.effect.target.className) + ':' + a.playState + ':' + a.effect.getComputedTiming().endTime)");

  const p = out.progress;
  out.ok = out.guitarFresh === false && out.guitarOldStoredTrue === false && out.guitarRemembered === true &&
    out.submittedGuitar === false && out.idleAnimations === 0 && out.fxGone && out.runShownAtOnce &&
    p.backwards === 0 && p.pillBackwards === 0 && p.overclaims === 0 && p.final === 100 && p.finalState === 'done' &&
    p.maxStallMs < 1500 && p.distinctPct >= 25 && p.pillSamples > 3 && p.pillRange[1] > p.pillRange[0] &&
    out.doneAnimations === 0 && !errors.length;
  console.log(JSON.stringify(out));
  ws.close();
  return out.ok ? 0 : 1;
}
main().then((c) => { proc.kill(); setTimeout(() => process.exit(c), 300); })
  .catch((e) => { console.error(e); proc.kill(); process.exit(2); });
