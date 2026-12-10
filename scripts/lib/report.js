// @ts-check
/**
 * Learning report: turns the JSON files written by `yarn sim --out` into one static HTML page of
 * per-generation curves. Everything here is a pure function of the run files, so the same inputs
 * always give the same page (no timestamps), and the tests can check it without a browser.
 *
 * The charts are hand-drawn SVG: a line chart is only a linear map from data space to pixel space,
 *
 *     px = left + (x - xMin) / (xMax - xMin) * width
 *     py = top + height - (y - yMin) / (yMax - yMin) * height     (SVG's y axis points down)
 *
 * plus "nice" tick values on each axis. That is small enough to write by hand, in the spirit of the
 * project, and keeps the page free of any charting library or CDN.
 */

/**
 * One row of `world.history` (see src/sim/world.js `recordGeneration`).
 * @typedef {object} GenerationStats
 * @property {string} species 'shoak' or 'foish'
 * @property {number} generation
 * @property {number} endTick
 * @property {number} individuals
 * @property {number} bestScore
 * @property {number} meanScore
 * @property {number} medianScore
 * @property {number} meanFitness mean fitness (score × spinning factor)
 * @property {number} meanLifespan in ticks
 * @property {number | null} [meanReacquireTicks] shoaks only, see src/sim/world.js
 * @property {number | null} [reacquireRate] shoaks only
 * @property {number | null} [blindShare] shoaks only
 * @property {number | null} [meanBlindTurnSD] shoaks only
 * @property {number | null} [meanNeighbourDistance] see src/sim/world.js
 */

/**
 * One seed's run, as written by scripts/sim.js.
 * @typedef {object} Run
 * @property {number} seed
 * @property {number} ticks
 * @property {number} msPerTick
 * @property {number} shoakGenerations
 * @property {number} allTimeBestScore
 * @property {number} meanBestScoreLast5
 * @property {number} meanScoreLast5
 * @property {number | null} [meanReacquireTicksLast10]
 * @property {number | null} [reacquireRateLast10]
 * @property {number | null} [blindShareLast10]
 * @property {number | null} [meanBlindTurnSDLast10]
 * @property {number | null} [shoakNeighbourDistanceLast10]
 * @property {number | null} [foishNeighbourDistanceLast10]
 * @property {import('./probe.js').ProbeResult} [searchProbe] with `yarn sim --probe`
 * @property {GenerationStats[]} generations
 */

/**
 * @typedef {object} RunFile
 * @property {string} name label shown in the report, usually the file name
 * @property {Record<string, unknown>} params
 * @property {Run[]} runs
 */

/** @typedef {[number, number]} Point [generation, value] */

/**
 * @typedef {object} Series
 * @property {string} label
 * @property {Point[]} points sorted by generation
 */

/**
 * @typedef {object} Metric
 * @property {keyof GenerationStats} key
 * @property {string} title
 * @property {string} description
 */

/** @type {Record<string, Metric[]>} */
export const METRICS = {
    shoak: [
        {key: 'bestScore', title: 'Best score', description: 'Score of the best shoak of each generation.'},
        {key: 'meanScore', title: 'Mean score', description: 'Mean score over every shoak of the generation.'},
        {key: 'medianScore', title: 'Median score', description: 'Half the generation scored less than this.'},
        {key: 'meanFitness', title: 'Mean fitness', description: 'Score × spinning factor: the score, scaled down to as little as a tenth for a shoak whose turn barely varies.'},
        {key: 'meanLifespan', title: 'Mean lifespan (ticks)', description: 'How long shoaks lived before starving.'},
        {key: 'meanReacquireTicks', title: 'Time to reacquire (ticks)', description: 'Mean length of a stretch of seeing no foish for 10 ticks or more; a stretch that ended in death counts until death. Lower is better.'},
        {key: 'reacquireRate', title: 'Share of blind stretches that found prey', description: 'Share of those stretches that ended with a foish in sight rather than in death. Higher is better.'},
        {key: 'blindShare', title: 'Share of life spent blind', description: 'Fraction of the ticks in which a shoak saw no foish at all. Lower is better.'},
        {key: 'meanBlindTurnSD', title: 'Turn SD while blind (rad)', description: 'How much the turn varies while a shoak sees nothing. 0 means a blind shoak always turns the same way: it circles.'},
        {key: 'meanNeighbourDistance', title: 'Distance to nearest shoak (px)', description: 'Mean distance from a shoak to the nearest other shoak. Falls if shoaks learn to follow each other, rises if they learn to spread out.'},
    ],
    foish: [
        {key: 'meanLifespan', title: 'Mean lifespan (ticks)', description: 'How long foishes survived.'},
        {key: 'meanScore', title: 'Mean score', description: 'Mean score over every foish of the generation.'},
        {key: 'meanNeighbourDistance', title: 'Distance to nearest foish (px)', description: 'Mean distance from a foish to its nearest schoolmate: lower means a tighter school.'},
    ],
}

/**
 * Check that parsed JSON looks like `yarn sim --out` output, so a wrong file fails with a clear
 * message instead of a blank chart.
 * @param {unknown} data
 * @param {string} name
 * @returns {RunFile}
 */
export const toRunFile = (data, name) => {
    const object = /** @type {{params?: unknown, runs?: unknown}} */ (data)
    if (!object || typeof object !== 'object' || !Array.isArray(object.runs)) {
        throw new Error(`${name}: expected the output of \`yarn sim --out\` (an object with a "runs" array)`)
    }
    for (const run of object.runs) {
        if (!run || typeof run.seed !== 'number' || !Array.isArray(run.generations)) {
            throw new Error(`${name}: every run needs a numeric "seed" and a "generations" array`)
        }
    }
    const params = object.params && typeof object.params === 'object'
        ? /** @type {Record<string, unknown>} */ (object.params)
        : {}
    return {name, params, runs: /** @type {Run[]} */ (object.runs)}
}

/**
 * One series per seed: the raw value of `metric` at each generation.
 * @param {RunFile} file
 * @param {string} species
 * @param {keyof GenerationStats} metric
 * @returns {Series[]}
 */
export const seriesBySeed = (file, species, metric) => file.runs.map(run => ({
    label: `seed ${run.seed}`,
    points: run.generations
        .filter(g => g.species === species && Number.isFinite(Number(g[metric])))
        .map(g => /** @type {Point} */ ([g.generation, Number(g[metric])]))
        .sort((a, b) => a[0] - b[0]),
}))

/**
 * Mean over seeds at each generation. Seeds reach different generation counts in the same number
 * of ticks, so we stop at the last generation that *every* seed reached: past that point the mean
 * would be over fewer and fewer seeds and jump for reasons that have nothing to do with learning.
 * @param {Series[]} perSeed
 * @returns {Point[]}
 */
export const meanAcrossSeeds = (perSeed) => {
    const withData = perSeed.filter(s => s.points.length > 0)
    if (withData.length === 0) return []
    const byGeneration = withData.map(s => new Map(s.points))
    const generations = [...byGeneration[0].keys()]
        .filter(g => byGeneration.every(m => m.has(g)))
        .sort((a, b) => a - b)
    return generations.map(g => {
        const values = byGeneration.map(m => /** @type {number} */ (m.get(g)))
        return /** @type {Point} */ ([g, values.reduce((a, b) => a + b, 0) / values.length])
    })
}

/**
 * Trailing moving average: each point becomes the mean of itself and the `window - 1` points
 * before it. A GA's per-generation numbers are noisy (one lucky shoak moves the best score a lot);
 * averaging a few generations shows the trend. Trailing rather than centred, so a point never
 * depends on generations that came after it. `window` 1 returns the points unchanged.
 * @param {Point[]} points
 * @param {number} window
 * @returns {Point[]}
 */
export const movingAverage = (points, window) => {
    if (window <= 1) return points
    let sum = 0
    return points.map(([x, y], i) => {
        sum += y
        if (i >= window) sum -= points[i - window][1]
        return /** @type {Point} */ ([x, sum / Math.min(i + 1, window)])
    })
}

/**
 * "Nice" axis ticks: steps of 1, 2 or 5 times a power of ten, so labels read 0, 20, 40 rather
 * than 0, 17.3, 34.6. The raw step is range / count; its power of ten is 10^floor(log10(step)),
 * and we round the remaining mantissa (between 1 and 10) up to 1, 2, 5 or 10.
 * @param {number} min
 * @param {number} max
 * @param {number} [count] roughly how many ticks we want
 * @returns {number[]}
 */
export const niceTicks = (min, max, count = 5) => {
    if (!Number.isFinite(min) || !Number.isFinite(max)) return []
    if (min === max) {
        // A flat line still needs an axis: pad by 1, or by 10% when the value is far from 0
        const pad = min === 0 ? 1 : Math.abs(min) * 0.1
        return niceTicks(min - pad, max + pad, count)
    }
    const rawStep = (max - min) / count
    const magnitude = Math.pow(10, Math.floor(Math.log10(rawStep)))
    const mantissa = rawStep / magnitude
    const step = (mantissa <= 1 ? 1 : mantissa <= 2 ? 2 : mantissa <= 5 ? 5 : 10) * magnitude
    const first = Math.floor(min / step) * step
    const ticks = []
    // The small epsilon absorbs floating point drift (0.1 + 0.2 !== 0.3)
    for (let value = first; value <= max + step * 1e-9; value += step) {
        ticks.push(Number(value.toPrecision(12)))
    }
    if (ticks[ticks.length - 1] < max) ticks.push(Number((ticks[ticks.length - 1] + step).toPrecision(12)))
    return ticks
}

/**
 * Short labels: 3 significant digits, exponent notation for very small or large numbers (fitness
 * is about 1e-13 today).
 * @param {number} value
 * @returns {string}
 */
export const formatNumber = (value) => {
    if (!Number.isFinite(value)) return String(value)
    if (value === 0) return '0'
    const abs = Math.abs(value)
    if (abs >= 1e5 || abs < 1e-3) return value.toExponential(2)
    return String(Number(value.toPrecision(3)))
}

/**
 * @param {unknown} text
 * @returns {string}
 */
export const escapeHtml = (text) => String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;')

/**
 * Parameters whose values differ between files. Comparing runs only means something when you know
 * what changed, so the comparison section lists exactly these.
 * @param {RunFile[]} files
 * @returns {string[]}
 */
export const differingParams = (files) => {
    const keys = new Set(files.flatMap(f => Object.keys(f.params)))
    return [...keys].sort().filter(key => {
        const values = files.map(f => JSON.stringify(f.params[key]))
        return values.some(v => v !== values[0])
    })
}

/** Number of categorical colours (see the CSS); series past this are drawn grey, never recycled. */
const PALETTE_SIZE = 8

const CHART = {width: 640, height: 260, left: 60, right: 90, top: 14, bottom: 40}

/**
 * @param {number} index
 * @returns {string}
 */
const seriesColor = (index) => index < PALETTE_SIZE ? `var(--s${index + 1})` : 'var(--text-muted)'

/**
 * Line chart as an SVG inside a <figure>, with a legend, direct labels at the line ends (when there
 * are few lines), the data for the hover script, and a table view of the same numbers.
 * @param {object} options
 * @param {string} options.title
 * @param {string} [options.description]
 * @param {Series[]} options.series
 * @param {string} [options.xLabel]
 * @returns {string}
 */
export const lineChart = ({title, description = '', series, xLabel = 'generation'}) => {
    const drawn = series.filter(s => s.points.length > 0)
    const allPoints = drawn.flatMap(s => s.points)
    const head = `<figcaption><h4>${escapeHtml(title)}</h4>${description ? `<p>${escapeHtml(description)}</p>` : ''}</figcaption>`
    if (allPoints.length === 0) {
        return `<figure class="chart">${head}<p class="empty">No generations recorded.</p></figure>`
    }

    const {width, height, left, right, top, bottom} = CHART
    const plotWidth = width - left - right
    const plotHeight = height - top - bottom

    const xs = allPoints.map(p => p[0])
    const ys = allPoints.map(p => p[1])
    const xTicks = niceTicks(Math.min(...xs), Math.max(...xs), 6).filter(Number.isInteger)
    // Scores and lifespans are never negative: anchor the y axis at 0 so line heights compare honestly
    const yTicks = niceTicks(Math.min(0, ...ys), Math.max(...ys), 5)
    const [xMin, xMax] = [Math.min(...xs, ...xTicks), Math.max(...xs, ...xTicks)]
    const [yMin, yMax] = [yTicks[0], yTicks[yTicks.length - 1]]

    /** @param {number} x */
    const px = (x) => left + (xMax === xMin ? plotWidth / 2 : (x - xMin) / (xMax - xMin) * plotWidth)
    /** @param {number} y */
    const py = (y) => top + plotHeight - (y - yMin) / (yMax - yMin) * plotHeight
    /** @param {number} n */
    const r = (n) => Number(n.toFixed(2))

    const grid = yTicks.map(t => `<line class="grid" x1="${left}" x2="${left + plotWidth}" y1="${r(py(t))}" y2="${r(py(t))}"/>`
        + `<text class="tick" x="${left - 8}" y="${r(py(t))}" text-anchor="end" dominant-baseline="middle">${formatNumber(t)}</text>`).join('')
    const xAxis = `<line class="axis" x1="${left}" x2="${left + plotWidth}" y1="${top + plotHeight}" y2="${top + plotHeight}"/>`
        + xTicks.map(t => `<text class="tick" x="${r(px(t))}" y="${top + plotHeight + 16}" text-anchor="middle">${formatNumber(t)}</text>`).join('')
        + `<text class="axis-label" x="${left + plotWidth / 2}" y="${height - 6}" text-anchor="middle">${escapeHtml(xLabel)}</text>`

    const lines = series.map((s, i) => {
        if (s.points.length === 0) return ''
        const color = seriesColor(i)
        if (s.points.length === 1) {
            const [x, y] = s.points[0]
            return `<circle cx="${r(px(x))}" cy="${r(py(y))}" r="4" fill="${color}"/>`
        }
        const d = s.points.map(([x, y], j) => `${j ? 'L' : 'M'}${r(px(x))},${r(py(y))}`).join('')
        return `<path class="line" d="${d}" stroke="${color}"/>`
    }).join('')

    // Name lines at their right end when there are few of them, nudging labels apart so they
    // don't overlap (sorted by height, each at least 13px below the previous one)
    let endLabels = ''
    if (drawn.length >= 2 && drawn.length <= 4) {
        const ends = series
            .map((s, i) => ({s, i}))
            .filter(({s}) => s.points.length > 0)
            .map(({s, i}) => {
                const [x, y] = s.points[s.points.length - 1]
                return {label: s.label, i, x: px(x), y: py(y)}
            })
            .sort((a, b) => a.y - b.y)
        for (let k = 1; k < ends.length; k++) {
            ends[k].y = Math.max(ends[k].y, ends[k - 1].y + 13)
        }
        endLabels = ends.map(e => `<text class="end-label" x="${r(e.x + 6)}" y="${r(e.y)}" dominant-baseline="middle">`
            + `<tspan fill="${seriesColor(e.i)}">■</tspan> ${escapeHtml(e.label)}</text>`).join('')
    }

    const legend = series.length >= 2
        ? `<ul class="legend">${series.map((s, i) => `<li><span class="swatch" style="background:${seriesColor(i)}"></span>${escapeHtml(s.label)}</li>`).join('')}</ul>`
        : ''

    const hoverData = escapeHtml(JSON.stringify({
        frame: {left, top, plotWidth, plotHeight, xMin, xMax},
        series: series.map((s, i) => ({label: s.label, color: seriesColor(i), points: s.points})),
    }))

    const generations = [...new Set(xs)].sort((a, b) => a - b)
    const lookups = series.map(s => new Map(s.points))
    const table = `<details><summary>Table</summary><table><thead><tr><th>${escapeHtml(xLabel)}</th>`
        + series.map(s => `<th>${escapeHtml(s.label)}</th>`).join('') + '</tr></thead><tbody>'
        + generations.map(g => `<tr><td>${g}</td>` + lookups.map(m => {
            const value = m.get(g)
            return `<td>${value === undefined ? '' : formatNumber(value)}</td>`
        }).join('') + '</tr>').join('')
        + '</tbody></table></details>'

    return `<figure class="chart">${head}${legend}`
        + `<div class="plot" data-chart="${hoverData}">`
        + `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${escapeHtml(title)}">`
        + `${grid}${xAxis}${lines}${endLabels}`
        + `<line class="crosshair" x1="0" x2="0" y1="${top}" y2="${top + plotHeight}" visibility="hidden"/>`
        + '</svg><div class="tooltip" hidden></div></div>'
        + `${table}</figure>`
}

/** @param {number[]} values */
const mean = (values) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : NaN

/**
 * Summary table of one file: one row per seed, then the mean over seeds.
 * @param {RunFile} file
 * @returns {string}
 */
const summaryTable = (file) => {
    /** @type {[string, (run: Run) => number][]} */
    const columns = [
        ['ticks', run => run.ticks],
        ['ms / tick', run => run.msPerTick],
        ['shoak generations', run => run.generations.filter(g => g.species === 'shoak').length],
        ['all-time best score', run => run.allTimeBestScore],
        ['best score, last 5 gens', run => run.meanBestScoreLast5],
        ['mean score, last 5 gens', run => run.meanScoreLast5],
        ['time to reacquire, last 10 gens', run => run.meanReacquireTicksLast10 ?? NaN],
        ['blind stretches that found prey, last 10 gens', run => run.reacquireRateLast10 ?? NaN],
        ['distance to nearest shoak, last 10 gens', run => run.shoakNeighbourDistanceLast10 ?? NaN],
        ['distance to nearest foish, last 10 gens', run => run.foishNeighbourDistanceLast10 ?? NaN],
        ['probe: share that found unseen prey', run => run.searchProbe?.foundShare ?? NaN],
        ['probe: ticks to find', run => run.searchProbe?.meanTicksToFind ?? NaN],
    ]
    /** @param {number} v */
    const cell = (v) => `<td>${Number.isFinite(v) ? formatNumber(v) : ''}</td>`
    const rows = file.runs.map(run => `<tr><td>${run.seed}</td>${columns.map(([, get]) => cell(get(run))).join('')}</tr>`)
    const meanRow = file.runs.length > 1
        ? `<tr class="mean"><td>mean</td>${columns.map(([, get]) => cell(mean(file.runs.map(get)))).join('')}</tr>`
        : ''
    return `<table class="summary"><thead><tr><th>seed</th>${columns.map(([name]) => `<th>${name}</th>`).join('')}</tr></thead>`
        + `<tbody>${rows.join('')}${meanRow}</tbody></table>`
}

/**
 * @param {RunFile} file
 * @returns {string}
 */
const paramsList = (file) => {
    const entries = Object.entries(file.params)
    if (entries.length === 0) return ''
    return `<details><summary>Parameters</summary><dl class="params">${entries
        .map(([k, v]) => `<dt>${escapeHtml(k)}</dt><dd>${escapeHtml(JSON.stringify(v))}</dd>`).join('')}</dl></details>`
}

/**
 * Comparison across files: for each metric, one line per file, the mean over that file's seeds.
 * This is the chart a before/after PR needs.
 * @param {RunFile[]} files
 * @param {number} smooth
 * @returns {string}
 */
const comparisonSection = (files, smooth) => {
    const diff = differingParams(files)
    const diffTable = diff.length
        ? `<table class="summary"><thead><tr><th>param</th>${files.map(f => `<th>${escapeHtml(f.name)}</th>`).join('')}</tr></thead><tbody>`
            + diff.map(key => `<tr><td>${escapeHtml(key)}</td>${files.map(f => `<td>${escapeHtml(JSON.stringify(f.params[key]))}</td>`).join('')}</tr>`).join('')
            + '</tbody></table>'
        : '<p>Every file has the same parameters, so differences come from the code (or the seeds).</p>'

    const seedNote = files.map(f => `${escapeHtml(f.name)}: seeds ${f.runs.map(r => r.seed).join(', ')}`).join('; ')
    const smoothNote = smooth > 1 ? ` Smoothed with a trailing mean over ${smooth} generations.` : ''
    const charts = Object.entries(METRICS).flatMap(([species, metrics]) => metrics.map(metric => {
        const series = files.map(f => ({
            label: f.name,
            points: movingAverage(meanAcrossSeeds(seriesBySeed(f, species, metric.key)), smooth),
        }))
        if (series.every(s => s.points.length === 0)) return ''
        return lineChart({
            title: `${species}: ${metric.title}`,
            description: `Mean over seeds, up to the last generation every seed reached.${smoothNote}`,
            series,
        })
    })).join('')

    return `<section><h2>Comparison</h2><p class="note">${seedNote}</p><h3>Parameters that differ</h3>${diffTable}`
        + `<h3>Curves</h3><div class="grid-charts">${charts}</div></section>`
}

/**
 * @param {RunFile} file
 * @param {number} smooth
 * @returns {string}
 */
const fileSection = (file, smooth) => {
    const smoothNote = smooth > 1 ? ` Smoothed with a trailing mean over ${smooth} generations.` : ''
    const charts = Object.entries(METRICS).map(([species, metrics]) => {
        const perMetric = metrics.map(metric => {
            const series = seriesBySeed(file, species, metric.key)
                .map(s => ({...s, points: movingAverage(s.points, smooth)}))
            if (series.every(s => s.points.length === 0)) return ''
            return lineChart({title: `${species}: ${metric.title}`, description: metric.description + smoothNote, series})
        }).join('')
        return perMetric ? `<h3>${species === 'shoak' ? 'Shoaks' : 'Foishes'}</h3><div class="grid-charts">${perMetric}</div>` : ''
    }).join('')
    return `<section><h2>${escapeHtml(file.name)}</h2>${summaryTable(file)}${paramsList(file)}${charts}</section>`
}

const STYLE = `
.viz-root {
  color-scheme: light;
  --surface: #ffffff; --surface-2: #f5f5f5; --text: #191919; --text-secondary: #666666; --text-muted: #9c9c9c;
  --grid: #e6e6e6; --axis: #b3b3b3;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --s5: #ee7fac; --s6: #008a17; --s7: #6a4ce2; --s8: #ec4647;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface: #191919; --surface-2: #232323; --text: #efefef; --text-secondary: #9c9c9c; --text-muted: #6b6b6b;
    --grid: #2e2e2e; --axis: #4a4a4a;
    --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --s5: #e24d8b; --s6: #0aac23; --s7: #9887ef; --s8: #eb6263;
  }
}
* { box-sizing: border-box; }
body { margin: 0; font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
.viz-root { background: var(--surface); color: var(--text); min-height: 100vh; padding: 24px 32px 64px; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 18px; margin: 40px 0 12px; padding-top: 16px; border-top: 1px solid var(--grid); }
h3 { font-size: 15px; margin: 24px 0 8px; }
h4 { font-size: 14px; margin: 0; }
p, .note { color: var(--text-secondary); margin: 4px 0; }
.grid-charts { display: grid; grid-template-columns: repeat(auto-fill, minmax(460px, 1fr)); gap: 20px; }
figure.chart { margin: 0; padding: 12px; background: var(--surface-2); border-radius: 8px; }
figcaption p { font-size: 12px; }
.plot { position: relative; }
svg { width: 100%; height: auto; display: block; overflow: visible; }
.grid { stroke: var(--grid); stroke-width: 1; }
.axis { stroke: var(--axis); stroke-width: 1; }
.tick, .axis-label { fill: var(--text-secondary); font-size: 11px; }
.end-label { fill: var(--text); font-size: 11px; }
.line { fill: none; stroke-width: 2; stroke-linejoin: round; stroke-linecap: round; }
.crosshair { stroke: var(--text-muted); stroke-width: 1; }
.legend { list-style: none; padding: 0; margin: 6px 0; display: flex; flex-wrap: wrap; gap: 4px 14px; font-size: 12px; color: var(--text-secondary); }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
.tooltip { position: absolute; pointer-events: none; background: var(--surface); color: var(--text); border: 1px solid var(--grid);
  border-radius: 6px; padding: 6px 8px; font-size: 12px; box-shadow: 0 2px 8px rgba(0,0,0,.15); white-space: nowrap; }
.tooltip b { display: block; margin-bottom: 2px; }
table { border-collapse: collapse; font-size: 12px; margin: 8px 0; font-variant-numeric: tabular-nums; }
th, td { padding: 3px 10px; text-align: right; border-bottom: 1px solid var(--grid); }
th:first-child, td:first-child { text-align: left; }
th { color: var(--text-secondary); font-weight: 600; }
tr.mean td { font-weight: 600; }
details { margin: 6px 0; } summary { cursor: pointer; color: var(--text-secondary); font-size: 12px; }
details table { max-height: 300px; }
dl.params { display: grid; grid-template-columns: max-content auto; gap: 2px 16px; font-size: 12px; margin: 6px 0; }
dl.params dt { color: var(--text-secondary); } dl.params dd { margin: 0; font-family: ui-monospace, monospace; }
.empty { font-style: italic; }
`

/**
 * Crosshair + tooltip on hover. Plain browser JS, inlined so the page works from file://. It reads
 * the frame and data each chart stores in data-chart, finds the generation nearest the pointer and
 * lists every series' value there.
 */
const HOVER_SCRIPT = `
(() => {
  const fmt = v => v === 0 ? '0' : (Math.abs(v) >= 1e5 || Math.abs(v) < 1e-3) ? v.toExponential(2) : String(Number(v.toPrecision(3)))
  for (const plot of document.querySelectorAll('.plot[data-chart]')) {
    const {frame, series} = JSON.parse(plot.dataset.chart)
    const svg = plot.querySelector('svg'), tip = plot.querySelector('.tooltip'), cross = svg.querySelector('.crosshair')
    const xs = [...new Set(series.flatMap(s => s.points.map(p => p[0])))].sort((a, b) => a - b)
    const lookups = series.map(s => new Map(s.points))
    const toPx = x => frame.left + (frame.xMax === frame.xMin ? frame.plotWidth / 2 : (x - frame.xMin) / (frame.xMax - frame.xMin) * frame.plotWidth)
    svg.addEventListener('pointermove', event => {
      const box = svg.getBoundingClientRect(), scale = box.width / svg.viewBox.baseVal.width
      const svgX = (event.clientX - box.left) / scale
      let nearest = xs[0]
      for (const x of xs) if (Math.abs(toPx(x) - svgX) < Math.abs(toPx(nearest) - svgX)) nearest = x
      cross.setAttribute('x1', toPx(nearest)); cross.setAttribute('x2', toPx(nearest)); cross.setAttribute('visibility', 'visible')
      const rows = series.map((s, i) => lookups[i].has(nearest)
        ? '<div><span class="swatch" style="background:' + s.color + '"></span>' + s.label.replace(/</g, '&lt;') + ': ' + fmt(lookups[i].get(nearest)) + '</div>' : '').join('')
      tip.innerHTML = '<b>generation ' + nearest + '</b>' + rows
      tip.hidden = false
      const left = toPx(nearest) * scale
      tip.style.left = (left + tip.offsetWidth + 16 > box.width ? left - tip.offsetWidth - 12 : left + 12) + 'px'
      tip.style.top = '8px'
    })
    svg.addEventListener('pointerleave', () => { tip.hidden = true; cross.setAttribute('visibility', 'hidden') })
  }
})()
`

/**
 * The whole page.
 * @param {RunFile[]} files
 * @param {object} [options]
 * @param {number} [options.smooth] trailing moving-average window in generations (1 = raw)
 * @returns {string}
 */
export const renderReport = (files, {smooth = 1} = {}) => {
    const intro = `<p>${files.length} run file${files.length === 1 ? '' : 's'}: ${files.map(f => escapeHtml(f.name)).join(', ')}. `
        + 'Each point is one cohort: the next frenzySize shoaks to die (or the school size for foishes). Hover a chart for values; '
        + 'open "Table" for the numbers.</p>'
    const body = (files.length > 1 ? comparisonSection(files, smooth) : '') + files.map(f => fileSection(f, smooth)).join('')
    return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shoaks learning report</title>
<style>${STYLE}</style>
</head>
<body>
<main class="viz-root">
<h1>Shoaks learning report</h1>
${intro}
${body}
</main>
<script>${HOVER_SCRIPT}</script>
</body>
</html>
`
}
