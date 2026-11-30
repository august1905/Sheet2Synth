// Front-end regression (headless Edge/Chrome via CDP, app in mock mode):
// a finished re-align must hand the Convert tab back to the form, and a
// cancelled re-align must say so and "Try again" must re-align, not convert.
//   node tests/app/realign_flow.js <index.html>     -> JSON, exit 1 on failure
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
const port = 9800 + Math.floor(Math.random() * 150);
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 's2s-edge-'));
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
  const until = async (e, ms) => { for (let t = 0; t < ms; t += 100) { if (await js(e)) return true; await sleep(100); } return false; };
  await send('Runtime.enable'); await send('Page.enable');
  await send('Page.navigate', { url: 'file:///' + page.replace(/\\/g, '/') + '?speed=10' });
  await until("document.body && !document.body.classList.contains('booting')", 8000);
  const vis = (sel) => `(function(){const e=document.querySelector('${sel}');return !!e && !e.hidden && e.offsetParent!==null})()`;
  const startRealign = `(async function(){ S2S.setTab('library'); await new Promise(r=>setTimeout(r,400));
    const card=[...document.querySelectorAll('.card')].find(c=>{const s=S2S.state.songs.find(x=>x.id===c.dataset.id);return s&&s.can_realign&&!s.missing});
    card.querySelector('.more-btn').click(); await new Promise(r=>setTimeout(r,100));
    const b=[...document.querySelectorAll('#menu button')].find(x=>x.textContent.includes('Re-align')); b.click(); return card.dataset.id; })()`;
  const out = { errors };
  out.song = await js(startRealign);
  out.done = await until("S2S.state.job && S2S.state.job.state==='done'", 15000);
  await sleep(400);
  await js("S2S.setTab('convert')"); await sleep(500);
  out.composeAfterDone = await js(vis('#convert-compose'));
  out.runAfterDone = await js(vis('#convert-run'));
  await js(startRealign); await sleep(300);
  await js("document.querySelector('#cancel-btn').click()");
  out.cancelled = await until("S2S.state.job && S2S.state.job.state==='cancelled'", 8000);
  await sleep(300); await js("S2S.setTab('convert')"); await sleep(500);
  out.errorTitle = await js("document.querySelector('#error-title').textContent");
  out.errorMsg = await js("document.querySelector('#error-msg').textContent");
  await js("document.querySelector('#error-retry').click()"); await sleep(400);
  out.retryKind = await js("S2S.state.job && S2S.state.job.kind");
  out.retryState = await js("S2S.state.job && S2S.state.job.state");
  out.ok = out.done && out.composeAfterDone && !out.runAfterDone && out.cancelled &&
    out.errorTitle === 'Re-alignment cancelled' && out.retryKind === 'realign' &&
    out.retryState === 'running' && !errors.length;
  console.log(JSON.stringify(out));
  ws.close();
  return out.ok ? 0 : 1;
}
main().then((c) => { proc.kill(); setTimeout(() => process.exit(c), 300); })
  .catch((e) => { console.error(e); proc.kill(); process.exit(2); });
