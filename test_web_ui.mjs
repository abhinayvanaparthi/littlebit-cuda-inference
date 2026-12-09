// test_web_ui.mjs - drives the real chat UI of a running server_littlebit.py in headless Chrome/Edge (DevTools
// protocol over Node's built-in WebSocket, no npm packages): page init, a streamed non-thinking turn with a code
// block, the thinking toggle presets, a thinking turn with the collapsible reasoning box, then a screenshot.
// Run:  node test_web_ui.mjs [--url http://127.0.0.1:8000] [--shot logs/web_ui.png]
import { spawn } from 'node:child_process';
import { existsSync, mkdtempSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const arg = (k, d) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : d; };
const URL = arg('--url', 'http://127.0.0.1:8000'), SHOT = arg('--shot', 'logs/web_ui.png');
const BROWSERS = ['C:/Program Files/Google/Chrome/Application/chrome.exe',
                  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'];
const sleep = (ms) => new Promise(r => setTimeout(r, ms));
const port = 9300 + Math.floor(Math.random() * 500);
const proc = spawn(BROWSERS.find(existsSync) || BROWSERS[0],
  ['--headless=new', `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(join(tmpdir(), 'lbui-'))}`,
   '--window-size=1280,1600', '--no-first-run', 'about:blank'], { stdio: 'ignore' });

let ws, id = 0; const pending = new Map();
function cdp(method, params = {}) {
  return new Promise((res, rej) => { const i = ++id; pending.set(i, { res, rej }); ws.send(JSON.stringify({ id: i, method, params })); });
}
const js = async (expr) => {
  const r = await cdp('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
};
async function waitFor(expr, ms, what) {
  const t0 = Date.now();
  while (Date.now() - t0 < ms) { if (await js(expr)) return Date.now() - t0; await sleep(250); }
  throw new Error('timeout waiting for ' + what);
}
let ok = true;
const check = (c, m) => { ok &&= !!c; console.log((c ? '  PASS ' : '  FAIL ') + m); };

try {
  let targets;
  for (let i = 0; i < 40; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json(); if (targets.length) break; } catch {}
    await sleep(250);
  }
  ws = new WebSocket(targets.find(t => t.type === 'page').webSocketDebuggerUrl);
  await new Promise(r => ws.addEventListener('open', r));
  ws.addEventListener('message', (m) => {
    const d = JSON.parse(m.data);
    if (d.id && pending.has(d.id)) { const p = pending.get(d.id); pending.delete(d.id); d.error ? p.rej(new Error(d.error.message)) : p.res(d.result); }
  });
  await cdp('Page.enable'); await cdp('Runtime.enable');
  await cdp('Page.navigate', { url: URL + '/' });
  await waitFor(`document.getElementById('status')?.textContent.includes('ready')`, 15000, 'page init');
  const init = await js(`({detail: document.getElementById('detail').textContent,
    opts: [...document.querySelectorAll('#backend option')].map(o => o.textContent), ctx: document.getElementById('m-ctx').textContent,
    maxNew: +document.getElementById('max').max})`);
  console.log('[init]', JSON.stringify(init));
  check(init.detail.includes('Q8 KV cache 16384 (pinned RAM') && init.opts.length === 2 && init.ctx.includes('16,384') &&
        init.maxNew === 8192, 'page initialised from /api/info (16,384-token pinned-RAM context, max new tokens up to 8,192)');

  const send = (text) => js(`(() => { const i = document.getElementById('input'); i.value = ${JSON.stringify(text)};
    document.getElementById('send').click(); return true; })()`);
  const idle = `!document.querySelector('.cursor') && !document.getElementById('send').disabled`;

  await send('Write a one-line Python hello world program in a fenced code block, nothing else.');
  await waitFor(`document.querySelector('.msg.assistant .answer')?.textContent.length > 5`, 20000, 'first streamed text');
  const midStream = await js(`!!document.querySelector('.cursor')`);
  const ms1 = await waitFor(idle, 120000, 'turn 1');
  const t1 = await js(`(() => { const a = document.querySelectorAll('.msg.assistant')[0];
    return {pre: a.querySelector('pre')?.textContent, foot: a.querySelector('.foot').textContent,
            tps: document.getElementById('m-tps').textContent, prefill: document.getElementById('m-prefill').textContent,
            ctx: document.getElementById('m-ctx').textContent, vram: document.getElementById('m-vram').textContent}; })()`);
  console.log('[turn 1]', JSON.stringify(t1), `${ms1} ms`);
  check(midStream, 'text streams in while the cursor is shown');
  check(t1.pre && t1.pre.includes('print'), 'code block rendered as <pre>');
  check(/tok\/s/.test(t1.foot) && /tok\/s/.test(t1.tps) && /ms/.test(t1.prefill) && /MiB/.test(t1.vram), 'live stats shown');

  await js(`document.getElementById('thinking').click(); true`);
  const pre = await js(`['temp','topp','topk','max'].map(k => document.getElementById(k).value)`);
  console.log('[thinking presets]', pre.join(' / '));
  check(pre.join() === '0.6,0.95,20,1536', 'thinking toggle applies T 0.6 / top-p 0.95 / top-k 20');

  await send('What is 12 * 12? Reply with just the number.');
  await waitFor(`document.querySelectorAll('.msg.assistant')[1]?.querySelector('details.think')?.style.display === ''`, 30000, 'reasoning box');
  const openWhileThinking = await js(`document.querySelectorAll('.msg.assistant')[1].querySelector('details.think').open`);
  await waitFor(idle, 240000, 'turn 2');
  const t2 = await js(`(() => { const a = document.querySelectorAll('.msg.assistant')[1]; const d = a.querySelector('details.think');
    return {summary: d.querySelector('summary').textContent, open: d.open, think: d.querySelector('.body').textContent.length,
            answer: a.querySelector('.answer').textContent, foot: a.querySelector('.foot').textContent,
            prefill: document.getElementById('m-prefill-s').textContent}; })()`);
  console.log('[turn 2]', JSON.stringify(t2));
  check(openWhileThinking && !t2.open && t2.summary.startsWith('Reasoning (') && t2.think > 20, 'reasoning streamed into an open box, collapsed when done');
  check(t2.answer.includes('144') && !t2.answer.includes('<think>'), 'answer outside the reasoning box');
  check(/reused/.test(t2.prefill) && !/^0 new/.test(t2.prefill), 'turn 2 reused the cached prefix');

  const shot = await cdp('Page.captureScreenshot', { format: 'png', captureBeyondViewport: true });
  writeFileSync(SHOT, Buffer.from(shot.data, 'base64'));
  console.log('[screenshot]', SHOT);
} catch (e) { ok = false; console.log('  FAIL', e.message); }
finally { try { ws?.close(); } catch {} proc.kill(); }
console.log(ok ? 'ALL PASS' : 'SOME CHECKS FAILED');
process.exit(ok ? 0 : 1);
