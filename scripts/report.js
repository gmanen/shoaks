// @ts-check
/**
 * Learning report. Reads run files written by `yarn sim --out` and writes one static HTML page of
 * per-generation curves (no server, no CDN: open it straight from disk).
 *
 *   yarn report                                   # every runs/*.json -> runs/report.html
 *   yarn report runs/before.json runs/after.json  # compare two runs
 *   yarn report --smooth 5 --out runs/x.html      # trailing 5-generation mean, other output path
 *
 * With two or more files the page starts with a comparison: one line per file (mean over its
 * seeds) and the parameters that differ between them.
 */
import {parseArgs} from 'node:util'
import {mkdirSync, readFileSync, readdirSync, existsSync, writeFileSync} from 'node:fs'
import {basename, dirname, join} from 'node:path'
import {renderReport, toRunFile} from './lib/report.js'

const {values, positionals} = parseArgs({
    allowPositionals: true,
    options: {
        out: {type: 'string', default: 'runs/report.html'},
        smooth: {type: 'string', default: '1'},
        help: {type: 'boolean', short: 'h', default: false},
    },
})

if (values.help) {
    console.log('Usage: yarn report [runs/a.json runs/b.json ...] [--out runs/report.html] [--smooth N]')
    process.exit(0)
}

const smooth = parseInt(values.smooth ?? '1', 10)
if (!Number.isInteger(smooth) || smooth < 1) {
    console.error(`--smooth expects a whole number of generations >= 1, got "${values.smooth}"`)
    process.exit(1)
}

let paths = positionals
if (paths.length === 0) {
    paths = existsSync('runs')
        ? readdirSync('runs').filter(name => name.endsWith('.json')).sort().map(name => join('runs', name))
        : []
}
if (paths.length === 0) {
    console.error('No run files. Make one first, e.g. `yarn sim --seeds 1,2,3 --ticks 20000 --out runs/baseline.json`')
    process.exit(1)
}

const files = paths.map(path => toRunFile(JSON.parse(readFileSync(path, 'utf8')), basename(path, '.json')))
const out = values.out ?? 'runs/report.html'
mkdirSync(dirname(out), {recursive: true})
writeFileSync(out, renderReport(files, {smooth}))
console.log(`Wrote ${out} from ${paths.join(', ')}`)
