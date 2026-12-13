// Rasterize an SVG to PNG for visual QA: node render_svg.mjs in.svg out.png [scale]
import { chromium } from "playwright";
import { readFileSync } from "node:fs";

const [, , input, output, scaleArg] = process.argv;
const svg = readFileSync(input, "utf8");
const m = svg.match(/viewBox="0 0 (\d+) (\d+)"/);
const w = Number(m[1]);
const h = Number(m[2]);
const browser = await chromium.launch();
const page = await browser.newPage({
  viewport: { width: w, height: h },
  deviceScaleFactor: Number(scaleArg ?? 1),
});
await page.goto(`file://${new URL(input, `file://${process.cwd()}/`).pathname}`);
await page.screenshot({ path: output });
await browser.close();
