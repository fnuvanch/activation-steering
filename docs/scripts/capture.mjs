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
const HUD = process.env.HUD_URL ?? "http://localhost:3000";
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

const HIDE_DEV_OVERLAY = "nextjs-portal, [data-nextjs-toast] { display: none !important; }";
const READY = /demo mode|model ready/i;

// Drag a range input's thumb to a fraction of its track.
async function dragSlider(page, concept, frac, steps = 20) {
  const box = await page.getByLabel(`${concept} steering strength`).boundingBox();
  const y = box.y + box.height / 2;
  const to = { x: box.x + box.width * frac, y };
  await move(page, { x: to.x, y: y + 40 }, { x: to.x - 40, y }, 6);
  await page.mouse.down();
  await move(page, { x: to.x - 40, y }, to, steps);
  await page.mouse.up();
}

async function dismissBanner(page) {
  const btn = page.getByRole("button", { name: "Dismiss" });
  if (await btn.count()) {
    const b = await btn.first().boundingBox();
    await move(page, { x: 700, y: 300 }, { x: b.x + b.width / 2, y: b.y + b.height / 2 }, 20);
    await sleep(250);
    await btn.first().click();
    await sleep(300);
  }
}

const resetServer = () => fetch(new URL("/api/reset", HUD), { method: "POST" });

const browser = await chromium.launch();

// ---------- Pass 1: crisp stills (2x DPR) ----------
{
  const ctx = await browser.newContext({ viewport: VIEWPORT, deviceScaleFactor: 2 });
  await resetServer();
  const page = await ctx.newPage();
  await page.addInitScript(CURSOR_INIT);
  await page.goto(HUD, { waitUntil: "networkidle" });
  await page.getByText(READY).first().waitFor({ timeout: 20000 });
  await page.addStyleTag({ content: HIDE_DEV_OVERLAY });

  const pad = page.locator('svg[role="application"]');
  let box = await pad.boundingBox();
  const at = (fx, fy) => ({ x: box.x + box.width * fx, y: box.y + box.height * fy });

  await dismissBanner(page);
  box = await pad.boundingBox();
  await page.getByRole("button", { name: /generate/i }).dispatchEvent("click");
  await dragSlider(page, "action", 0.72);
  await dragSlider(page, "mystery", 0.3);
  await move(page, { x: 700, y: 450 }, at(0.5, 0.5), 10);
  await page.mouse.down();
  await move(page, at(0.5, 0.5), at(0.78, 0.22), 24);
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
  await resetServer();
  const page = await ctx.newPage();
  await page.addInitScript(CURSOR_INIT);
  await page.goto(HUD, { waitUntil: "networkidle" });
  await page.getByText(READY).first().waitFor({ timeout: 20000 });
  await page.addStyleTag({ content: HIDE_DEV_OVERLAY });
  await sleep(800);

  const pad = page.locator('svg[role="application"]');
  let box = await pad.boundingBox();
  const at = (fx, fy) => ({ x: box.x + box.width * fx, y: box.y + box.height * fy });
  const gen = page.getByRole("button", { name: /generate/i });

  await dismissBanner(page);
  box = await pad.boundingBox();
  await gen.dispatchEvent("click");
  await sleep(600);
  await move(page, { x: 900, y: 300 }, at(0.5, 0.5), 30);
  await page.mouse.down();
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
