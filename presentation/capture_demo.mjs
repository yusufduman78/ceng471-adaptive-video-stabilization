// Screenshot the demo web app after a real run, for the slides.
//
// Start the app first (python -m webapp.server), then:
//   node presentation/capture_demo.mjs [outputs/presentation-media/demo_app.png] [sample-key]
//
// Drives headless Google Chrome over the DevTools protocol with Node's built-in
// WebSocket: picks a sample, clicks Stabilize, waits for the result, pauses both
// videos at the same frame, and saves the viewport.
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";

const target = process.argv[2] || "outputs/presentation-media/demo_app.png";
const sample = process.argv[3] || "nus_running_0";
const app = "http://127.0.0.1:8472/";
const port = 9333;
const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${mkdtempSync(path.join(tmpdir(), "cdp-"))}`,
  "--hide-scrollbars", "--autoplay-policy=no-user-gesture-required", "about:blank",
], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function connect() {
  for (let i = 0; i < 50; i++) {
    try {
      const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
      const page = pages.find((p) => p.type === "page");
      if (page) return new WebSocket(page.webSocketDebuggerUrl);
    } catch { /* not up yet */ }
    await sleep(200);
  }
  throw new Error("Chrome did not start");
}

const socket = await connect();
await new Promise((r) => socket.addEventListener("open", r, { once: true }));
let next = 0;
const waiting = new Map();
socket.addEventListener("message", (event) => {
  const message = JSON.parse(event.data);
  if (waiting.has(message.id)) { waiting.get(message.id)(message); waiting.delete(message.id); }
});
function send(method, params = {}) {
  const id = ++next;
  socket.send(JSON.stringify({ id, method, params }));
  return new Promise((resolve) => waiting.set(id, resolve));
}
async function evaluate(expression) {
  const reply = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
  return reply.result?.result?.value;
}
async function until(expression, timeout = 120000) {
  const end = Date.now() + timeout;
  while (Date.now() < end) {
    if (await evaluate(expression)) return;
    await sleep(300);
  }
  throw new Error(`Timed out waiting for ${expression}`);
}

try {
  await send("Emulation.setDeviceMetricsOverride", { width: 1500, height: 930, deviceScaleFactor: 2, mobile: false });
  await send("Page.enable");
  await send("Page.navigate", { url: app });
  await until(`document.querySelector('#samples .chip[data-key="${sample}"]') !== null`);
  await evaluate(`document.querySelector('#samples .chip[data-key="${sample}"]').click()`);
  await until(`!document.getElementById('go').disabled`);
  await evaluate(`document.getElementById('go').click()`);
  await until(`!document.getElementById('results').hidden && document.getElementById('vStable').readyState >= 2`);
  await evaluate(`(async () => {
    const videos = [document.getElementById('vOriginal'), document.getElementById('vStable')];
    videos.forEach((v) => { v.pause(); v.currentTime = 3.2; });
    await Promise.all(videos.map((v) => new Promise((r) => v.addEventListener('seeked', r, { once: true }))));
    window.scrollTo(0, 0);
    return true;
  })()`);
  await sleep(800);
  const shot = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(target, Buffer.from(shot.result.data, "base64"));
  console.log(`Wrote ${target}`);
} finally {
  socket.close();
  chrome.kill();
}
