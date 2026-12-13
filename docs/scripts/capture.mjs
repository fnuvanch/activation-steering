// Capture README visuals from a running demo (`make mock`: UI :3000, API :8000).
//
//   cd /path/to/dir/with/playwright && node docs/scripts/capture.mjs
//
// Outputs (into docs/assets): hud-screenshot.png, steering-pad.png and a raw
// webm in $RAW_DIR used by docs/scripts/make_gif.sh to build demo.gif.
import { chromium } from "playwright";
import { mkdirSync, copyFileSync, readdirSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const ASSETS = resolve(here, "..", "assets");
const RAW_DIR = process.env.RAW_DIR ?? "/tmp/steering-raw";
const URL = process.env.HUD_URL ?? "http://localhost:3000";
const VIEWPORT = { width: 1440, height: 900 };

const PROMPT = "Write a short scene that begins in an ordinary kitchen and slowly turns uncanny.";

mkdirSync(RAW_DIR, { recursive: true });

// Visible cursor that follows the mouse without intercepting clicks.
const CURSOR_INIT = `
  window.addEventListener("DOMContentLoaded", () => {
    const c = document.createElement("div");
    c.style.cssText = "position:fixed;z-index:99999;pointer-events:none;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;border:2px solid #F0C14A;background:rgba(240,193,74,.18);box-shadow:0 0 14px rgba(240,193,74,.7);left:-50px;top:-50px;transition:transform .08s";
    document.body.appendChild(c);
    window.addEventListener("mousemove", (e) => { c.style.left = e.clientX + "px"; c.style.top = e.clientY + "px"; }, true);
    window.addEventListener("mousedown", () => { c.style.transform = "scale(.7)"; }, true);
    window.addEventListener("mouseup", () => { c.style.transform = "scale(1)"; }, true);
  });
`;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function move(page, from, to, steps, delay = 16) {
  for (let i = 1; i <= steps; i++) {
    const t = i / steps;
    const e = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    await page.mouse.move(from.x + (to.x - from.x) * e, from.y + (to.y - from.y) * e);
    await sleep(delay);
  }
}

const browser = await chromium.launch();

// ---------- Pass 1: crisp stills (2x DPR) ----------
{
  const ctx = await browser.newContext({ viewport: VIEWPORT, deviceScaleFactor: 2 });
  const page = await ctx.newPage();
  await page.addInitScript(CURSOR_INIT);
  await page.goto(URL, { waitUntil: "networkidle" });
  await page.getByText("model ready", { exact: false }).first().waitFor({ timeout: 20000 });

  const pad = page.locator('svg[role="application"]');
  const box = await pad.boundingBox();
  const at = (fx, fy) => ({ x: box.x + box.width * fx, y: box.y + box.height * fy });

  // press on the pad (start generation concurrently so tokens stream while steering)
  await move(page, { x: 700, y: 450 }, at(0.5, 0.5), 10);
  await page.mouse.down();
  await move(page, at(0.5, 0.5), at(0.78, 0.22), 24);
  await page.getByRole("button", { name: /generate/i }).dispatchEvent("click");
  await sleep(1400);
  await move(page, at(0.78, 0.22), at(0.2, 0.2), 40);
  await sleep(700);
  await move(page, at(0.2, 0.2), at(0.35, 0.8), 30);
  await sleep(500);

  await page.screenshot({ path: join(ASSETS, "hud-screenshot.png") });

  // pad + sliders crop: the bottom control row
  const row = page.locator("main > div").last();
  await page.screenshot({ path: join(ASSETS, "steering-pad.png"), clip: await row.boundingBox() });

  await page.mouse.up();
  await ctx.close();
}

// ---------- Pass 2: video for the GIF (1x DPR) ----------
{
  const ctx = await browser.newContext({
    viewport: VIEWPORT,
    recordVideo: { dir: RAW_DIR, size: VIEWPORT },
  });
  const page = await ctx.newPage();
  await page.addInitScript(CURSOR_INIT);
  await page.goto(URL, { waitUntil: "networkidle" });
  await page.getByText("model ready", { exact: false }).first().waitFor({ timeout: 20000 });
  await sleep(800);

  const pad = page.locator('svg[role="application"]');
  const box = await pad.boundingBox();
  const at = (fx, fy) => ({ x: box.x + box.width * fx, y: box.y + box.height * fy });
  const gen = page.getByRole("button", { name: /generate/i });

  await move(page, { x: 900, y: 120 }, at(0.5, 0.5), 30);
  await page.mouse.down();
  await gen.dispatchEvent("click");
  const route = [
    [0.5, 0.5], [0.85, 0.15], [0.9, 0.5], [0.5, 0.85], [0.12, 0.8], [0.1, 0.2], [0.5, 0.1], [0.5, 0.5],
  ];
  let cur = at(...route[0]);
  for (const r of route.slice(1)) {
    const nxt = at(...r);
    await move(page, cur, nxt, 38);
    await sleep(350);
    cur = nxt;
  }
  await sleep(1500);
  await page.mouse.up();
  await ctx.close();
}
await browser.close();

const vids = readdirSync(RAW_DIR).filter((f) => f.endsWith(".webm")).sort();
console.log("raw video:", join(RAW_DIR, vids[vids.length - 1]));
