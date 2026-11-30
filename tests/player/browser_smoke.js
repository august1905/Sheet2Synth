// Real-browser smoke test for a generated player.html (headless Edge/Chrome via CDP).
//   node tests/player/browser_smoke.js <player.html> [screenshot.png] [browser.exe]
// Loads the page, waits for the samples, presses play (autoplay allowed), lets it
// run in real time, and prints JSON: console errors, sample bank, transport clock
// vs wall clock, voices, plus a screenshot taken while playing. Exit code 1 on errors.
'use strict';
const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const page = path.resolve(process.argv[2] || '');
const shot = process.argv[3] ? path.resolve(process.argv[3]) : null;
const candidates = [
  process.argv[4],
  process.env.S2S_BROWSER,
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
].filter(Boolean);
const exe = candidates.find((p) => fs.existsSync(p));
if (!exe) { console.log(JSON.stringify({ skipped: 'no browser' })); process.exit(0); }

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const port = 9300 + Math.floor(Math.random() * 500);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 's2s-edge-'));
const proc = spawn(exe, [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--autoplay-policy=no-user-gesture-required', `--remote-debugging-port=${port}`,
  `--user-data-dir=${profile}`, '--window-size=1600,900', 'about:blank',
], { stdio: 'ignore' });

async function main() {
  let targets = null;
  for (let i = 0; i < 100 && !targets; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); } catch (e) { await sleep(100); }
  }
  const tgt = targets.find((t) => t.type === 'page');
  const ws = new WebSocket(tgt.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r));
  let id = 0; const pending = new Map(); const errors = []; const logs = [];
  ws.addEventListener('message', (m) => {
    const msg = JSON.parse(m.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
    if (msg.method === 'Runtime.exceptionThrown') errors.push(msg.params.exceptionDetails.exception?.description || msg.params.exceptionDetails.text);
    if (msg.method === 'Runtime.consoleAPICalled') {
      const text = msg.params.args.map((a) => a.value ?? a.description).join(' ');
      if (msg.params.type === 'error') errors.push(text); else logs.push(msg.params.type + ': ' + text);
    }
    if (msg.method === 'Log.entryAdded' && msg.params.entry.level === 'error') errors.push(msg.params.entry.text);
  });
  const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
  const evalJs = async (expr) => (await send('Runtime.evaluate', { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;

  await send('Runtime.enable'); await send('Log.enable'); await send('Page.enable');
  await send('Page.navigate', { url: 'file:///' + page.replace(/\\/g, '/') });
  for (let i = 0; i < 100; i++) { if (await evalJs('!!(window.player && window.player.engine)')) break; await sleep(100); }
  const bankMs = Date.now();
  for (let i = 0; i < 100; i++) { if (await evalJs('!!window.player.engine.bank')) break; await sleep(100); }
  const loadMs = Date.now() - bankMs;
  await evalJs('player.seek(20), player.play()');
  const w0 = Date.now(); const t0 = await evalJs('player.getState().time');
  await sleep(2500);
  const t1 = await evalJs('player.getState().time'); const w1 = Date.now();
  await evalJs('player.setRate(1.5)');
  await sleep(1500);
  const t2 = await evalJs('player.getState().time'); const w2 = Date.now();
  const info = await evalJs(`(function(){var e=player.engine;return {state:player.getState(),voices:e.voices.size,
    ctx:e.ctx&&e.ctx.state, sampleRate:e.ctx&&e.ctx.sampleRate, baseLatency:e.ctx&&e.ctx.baseLatency, outputLatency:e.ctx&&e.ctx.outputLatency,
    samples:e.bank?e.bank.samples.length:0, onsetsMs:e.bank?e.bank.samples.map(function(s){return +(s.onset*1000).toFixed(2)}):[],
    modes:[].map.call(document.querySelectorAll('.s2s-mode button'),function(b){return b.dataset.mode+':'+(b.style.display!=='none')})}})()`);
  if (shot) {
    const img = await send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(shot, Buffer.from(img.result.data, 'base64'));
  }
  await evalJs('player.pause()');
  // original-audio sync ("both" mode), when the page has audio
  let audioSync = null;
  if (await evalJs('!!document.querySelector(".s2s-audio")')) {
    await evalJs('player.setRate(1), player.setMode("both"), player.seek(30), player.play()');
    await sleep(4000);
    const drifts = [];
    for (let i = 0; i < 10; i++) {
      drifts.push(await evalJs('(function(){var a=document.querySelector(".s2s-audio");return a.currentTime-player.getState().time})()'));
      await sleep(200);
    }
    await evalJs('player.setRate(0.75)');
    await sleep(4000);
    const drifts75 = [];
    for (let i = 0; i < 10; i++) {
      drifts75.push(await evalJs('(function(){var a=document.querySelector(".s2s-audio");return a.currentTime-player.getState().time})()'));
      await sleep(200);
    }
    audioSync = {
      mode: await evalJs('player.getState().mode'),
      paused: await evalJs('document.querySelector(".s2s-audio").paused'),
      driftMs: drifts.map((d) => +(d * 1000).toFixed(1)),
      driftMsRate075: drifts75.map((d) => +(d * 1000).toFixed(1)),
    };
    await evalJs('player.pause()');
  }
  const out = {
    audioSync,
    errors, logs: logs.slice(0, 20), sampleLoadMs: loadMs,
    rate1: { songAdvance: t1 - t0, wallSeconds: (w1 - w0) / 1000 },
    rate15: { songAdvance: t2 - t1, wallSeconds: (w2 - w1) / 1000 },
    ...info,
  };
  console.log(JSON.stringify(out, null, 1));
  ws.close();
  return errors.length ? 1 : 0;
}

main().then((code) => { proc.kill(); setTimeout(() => process.exit(code), 300); })
  .catch((e) => { console.error(e); proc.kill(); process.exit(2); });
