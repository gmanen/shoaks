// @ts-check
/**
 * Render benchmark (roadmap task 13): how much of a browser frame goes to drawing, against the simulation step,
 * at 200, 2,000 and 10,000 agents.
 *
 *   yarn bench:render                              # uses your installed Google Chrome
 *   yarn bench:render --executable /path/to/chrome # or any Chromium build
 *   yarn bench:render --headed                     # watch it (real GPU drawing, closer to normal use)
 *
 * It builds the page, serves the build, opens it once per case with the settings preset in sessionStorage (the
 * page reads them from there, like after a reload), waits for the frame timings under the canvas to settle, and
 * prints them. Headless browsers often draw on the CPU, so their draw times are an upper bound.
 *
 * The page measures JavaScript time around world.step() and around the p5 calls (src/render/timing.js). The
 * canvas is rasterised later by the browser, so "frame" (time between two frames) is the number to watch when
 * the step is small.
 */
// The callbacks passed to page.addInitScript / waitForFunction run inside the page, where these exist.
/* global window, document */
import {parseArgs} from 'node:util'
import {mkdtempSync, rmSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {build, preview} from 'vite'
import {chromium} from 'playwright-core'

const {values} = parseArgs({
    options: {
        executable: {type: 'string', default: process.env.CHROME_PATH ?? ''},
        headed: {type: 'boolean', default: false},
        filter: {type: 'string', default: ''},
    },
})

/**
 * Agent counts are shoaks + foishes. A tenth are shoaks with brains; foishes flock (no brain), so the step
 * stays the cost of a normal run scaled up rather than a brain benchmark. Sizes past the page's sliders are
 * fine: the page takes any value from sessionStorage.
 * @type {[string, Record<string, unknown>][]}
 */
const cases = [
    ['200 agents (20 shoaks, 180 foishes)', {frenzySize: 20, schoolSize: 9}],
    ['2,000 agents (200 shoaks, 1,800 foishes)', {frenzySize: 200, schoolSize: 9}],
    ['10,000 agents (1,000 shoaks, 9,000 foishes)', {frenzySize: 1000, schoolSize: 9}],
]

const common = {foishMode: 'flock', seed: 1, displayPov: true, displayStats: false, debug: false}

const outDir = mkdtempSync(join(tmpdir(), 'shoaks-render-bench-'))
await build({logLevel: 'warn', build: {outDir, emptyOutDir: true}})
const server = await preview({logLevel: 'warn', build: {outDir}, preview: {port: 0, strictPort: false}})
const url = server.resolvedUrls?.local[0]
if (!url) throw new Error('vite preview did not report a URL')

const browser = await chromium.launch({
    headless: !values.headed,
    ...(values.executable ? {executablePath: values.executable} : {channel: 'chrome'}),
})

console.log(`${'case'.padEnd(46)} ${'step ms'.padStart(8)} ${'draw ms'.padStart(8)} ${'draw %'.padStart(7)} ${'frame ms'.padStart(9)}`)

try {
    for (const [label, params] of cases) {
        if (values.filter && !label.includes(values.filter)) continue

        const page = await browser.newPage({viewport: {width: 1400, height: 1100}})
        await page.addInitScript(settings => {
            for (const [name, value] of Object.entries(settings)) window.sessionStorage.setItem(name, JSON.stringify(value))
        }, {...common, ...params})
        await page.goto(url)

        // The timings cover the last 60 frames; wait until they do, then twice as long again for the JIT to settle.
        await page.waitForFunction(() => document.getElementById('timings')?.dataset.frames === '60', null, {timeout: 600_000, polling: 500})
        const frameMs = Number(await page.locator('#timings').getAttribute('data-frame-ms'))
        await page.waitForTimeout(Math.max(2000, 120 * frameMs))

        const t = await page.locator('#timings').evaluate(element => ({...element.dataset}))
        const n = (/** @type {string} */ key) => Number(t[key])
        console.log(`${label.padEnd(46)} ${n('stepMs').toFixed(1).padStart(8)} ${n('drawMs').toFixed(1).padStart(8)}` +
            ` ${(n('drawShare') * 100).toFixed(0).padStart(6)}% ${n('frameMs').toFixed(1).padStart(9)}`)
        await page.close()
    }
} finally {
    await browser.close()
    await new Promise(resolve => server.httpServer.close(resolve))
    rmSync(outDir, {recursive: true, force: true})
}
