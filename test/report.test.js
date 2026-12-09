import assert from 'node:assert'
import {describe, it} from 'node:test'
import {execFileSync} from 'node:child_process'
import {mkdtempSync, readFileSync, writeFileSync} from 'node:fs'
import {tmpdir} from 'node:os'
import {join} from 'node:path'
import {
    differingParams, escapeHtml, formatNumber, lineChart, meanAcrossSeeds, movingAverage, niceTicks,
    renderReport, seriesBySeed, toRunFile,
} from '../scripts/lib/report.js'

/** A generation row with every field `yarn sim` writes */
const generation = (species, n, bestScore, meanScore = bestScore / 2) => ({
    species, generation: n, endTick: n * 100, individuals: 10, bestScore, meanScore,
    medianScore: meanScore, meanFitness: meanScore / 10, meanLifespan: 100 + n,
})

const run = (seed, bestScores) => ({
    seed, ticks: 1000, msPerTick: 1.5, shoakGenerations: bestScores.length, allTimeBestScore: Math.max(...bestScores),
    meanBestScoreLast5: 0, meanScoreLast5: 0, aliveShoaks: 3, aliveFoishes: 15,
    generations: [
        ...bestScores.map((score, i) => generation('shoak', i + 1, score)),
        generation('foish', 1, 1),
    ],
})

const before = toRunFile({params: {frenzySize: 30, shoakMutationRate: 10}, runs: [run(1, [2, 4, 6]), run(2, [4, 6])]}, 'before')
const after = toRunFile({params: {frenzySize: 30, shoakMutationRate: 30}, runs: [run(1, [3, 9, 12]), run(2, [5, 7, 20])]}, 'after')

describe('report data', () => {
    it('rejects files that are not yarn sim output', () => {
        assert.throws(() => toRunFile({foo: 1}, 'bad.json'), /bad\.json.*runs/)
        assert.throws(() => toRunFile({runs: [{seed: 'x'}]}, 'bad.json'), /seed/)
    })

    it('extracts one series per seed for a species and metric', () => {
        const series = seriesBySeed(before, 'shoak', 'bestScore')
        assert.deepStrictEqual(series, [
            {label: 'seed 1', points: [[1, 2], [2, 4], [3, 6]]},
            {label: 'seed 2', points: [[1, 4], [2, 6]]},
        ])
        assert.deepStrictEqual(seriesBySeed(before, 'foish', 'bestScore')[0].points, [[1, 1]])
    })

    it('averages over seeds only up to the last generation every seed reached', () => {
        assert.deepStrictEqual(meanAcrossSeeds(seriesBySeed(before, 'shoak', 'bestScore')), [[1, 3], [2, 5]])
        assert.deepStrictEqual(meanAcrossSeeds([]), [])
    })

    it('smooths with a trailing moving average', () => {
        const points = [[1, 0], [2, 3], [3, 6], [4, 9]]
        assert.deepStrictEqual(movingAverage(points, 1), points)
        assert.deepStrictEqual(movingAverage(points, 2), [[1, 0], [2, 1.5], [3, 4.5], [4, 7.5]])
    })

    it('lists only the params that differ between files', () => {
        assert.deepStrictEqual(differingParams([before, after]), ['shoakMutationRate'])
    })
})

describe('report formatting', () => {
    it('picks nice ticks that cover the range', () => {
        assert.deepStrictEqual(niceTicks(0, 100, 5), [0, 20, 40, 60, 80, 100])
        assert.deepStrictEqual(niceTicks(0, 0.3, 3), [0, 0.1, 0.2, 0.3])
        const ticks = niceTicks(3, 47, 5)
        assert.ok(ticks[0] <= 3 && ticks[ticks.length - 1] >= 47)
        // A flat series still gets an axis
        assert.ok(niceTicks(0, 0).length >= 2)
        assert.ok(niceTicks(1e-13, 1e-13).length >= 2)
    })

    it('formats numbers compactly', () => {
        assert.strictEqual(formatNumber(0), '0')
        assert.strictEqual(formatNumber(12.3456), '12.3')
        assert.strictEqual(formatNumber(1.29e-13), '1.29e-13')
        assert.strictEqual(formatNumber(2500000), '2.50e+6')
    })

    it('escapes HTML', () => {
        assert.strictEqual(escapeHtml('<a href="x">&\'</a>'), '&lt;a href=&quot;x&quot;&gt;&amp;&#39;&lt;/a&gt;')
    })

    it('draws one path per multi-point series, a legend and a table', () => {
        const html = lineChart({title: 'Best', series: seriesBySeed(before, 'shoak', 'bestScore')})
        assert.strictEqual((html.match(/<path class="line"/g) ?? []).length, 2)
        assert.match(html, /class="legend"/)
        assert.match(html, /<details><summary>Table/)
        assert.doesNotMatch(html, /NaN|undefined/)
    })

    it('says so when there is nothing to draw', () => {
        assert.match(lineChart({title: 'Empty', series: [{label: 'seed 1', points: []}]}), /No generations recorded/)
    })
})

describe('report page', () => {
    it('is deterministic and compares files when given several', () => {
        const html = renderReport([before, after])
        assert.strictEqual(html, renderReport([before, after]))
        assert.match(html, /<h2>Comparison<\/h2>/)
        assert.match(html, /shoakMutationRate/)
        assert.doesNotMatch(html, /NaN|undefined|<script src=/)
    })

    it('skips the comparison for a single file', () => {
        assert.doesNotMatch(renderReport([before]), /<h2>Comparison<\/h2>/)
    })

    it('yarn report writes the page from run files', () => {
        const dir = mkdtempSync(join(tmpdir(), 'shoaks-report-'))
        const input = join(dir, 'before.json')
        const output = join(dir, 'report.html')
        writeFileSync(input, JSON.stringify({params: before.params, runs: before.runs}))
        execFileSync(process.execPath, ['scripts/report.js', input, '--out', output, '--smooth', '2'])
        const html = readFileSync(output, 'utf8')
        assert.match(html, /^<!DOCTYPE html>/)
        assert.match(html, /trailing mean over 2 generations/)
    })
})
