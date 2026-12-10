// @ts-check
/**
 * Headless simulation runner. Runs a seeded world for N ticks and writes per-generation stats.
 *
 *   yarn sim --seed 42 --ticks 20000
 *   yarn sim --seed 42 --ticks 20000 --out runs/baseline.json --param frenzySize=50
 *   yarn sim --seeds 1,2,3 --ticks 5000          # several seeds, one summary line each
 *   yarn sim --ticks 500 --check                  # CI smoke test: fail on NaN or exceptions
 *   yarn sim --seeds 1,2,3 --ticks 70000 --probe  # also time how fast the last cohort finds unseen prey
 *
 * Same seed + same params + same code = same numbers, bit for bit.
 */
import {parseArgs} from 'node:util'
import {mkdirSync, writeFileSync} from 'node:fs'
import {dirname} from 'node:path'
import World from '../src/sim/world.js'
import {resolveParams} from '../src/sim/params.js'
import {searchProbe} from './lib/probe.js'

const {values} = parseArgs({
    options: {
        seed: {type: 'string', default: '1'},
        seeds: {type: 'string'},
        ticks: {type: 'string', default: '10000'},
        param: {type: 'string', multiple: true, default: []},
        out: {type: 'string'},
        check: {type: 'boolean', default: false},
        probe: {type: 'boolean', default: false},
        quiet: {type: 'boolean', default: false},
        help: {type: 'boolean', short: 'h', default: false},
    },
})

if (values.help) {
    console.log('Usage: yarn sim [--seed N | --seeds a,b,c] [--ticks N] [--param name=value]... [--out file.json] [--check] [--probe] [--quiet]')
    process.exit(0)
}

/** @type {Record<string, string>} */
const overrides = {}
for (const assignment of values.param ?? []) {
    const [name, value] = assignment.split('=')
    if (value === undefined) throw new Error(`--param expects name=value, got "${assignment}"`)
    overrides[name] = value
}

const params = resolveParams(overrides)
const ticks = parseInt(values.ticks ?? '10000', 10)
const seeds = (values.seeds ?? values.seed ?? '1').split(',').map(s => parseInt(s, 10))

/**
 * @param {import('../src/motile/brain.js').default} brain
 * @returns {boolean} true when every weight and bias is a finite number
 */
const brainIsFinite = (brain) => {
    for (const net of [brain.convNet, brain.denseNet]) {
        if (!net) continue
        for (const layer of net.layers) {
            if (!layer.weights) continue
            const volumes = Array.isArray(layer.weights) ? [...layer.weights, layer.biases] : [layer.weights, layer.biases]
            for (const volume of volumes) {
                for (const plane of volume.data) for (const row of plane) for (const value of row) {
                    if (!Number.isFinite(value)) return false
                }
            }
        }
    }
    return true
}

/** @param {number[]} values */
const mean = (values) => values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0

/** @param {(number | undefined)[]} values mean of the finite ones, rounded for the summary line */
const meanFinite = (values) => {
    const finite = /** @type {number[]} */ (values.filter(v => Number.isFinite(v)))
    return finite.length ? Number(mean(finite).toFixed(4)) : null
}

/** @param {Record<string, number>} object */
const roundAll = (object) => Object.fromEntries(Object.entries(object).map(([k, v]) => [k, Number(v.toFixed(4))]))

const runs = []

for (const seed of seeds) {
    const world = new World(params, {seed})
    const start = performance.now()

    for (let i = 0; i < ticks; i++) {
        world.step()
    }

    const elapsed = performance.now() - start

    if (values.check) {
        for (const brain of world.brains()) {
            if (!brainIsFinite(brain)) {
                console.error(`seed ${seed}: non-finite weights found after ${ticks} ticks`)
                process.exit(1)
            }
        }
    }

    const shoakGenerations = world.history.filter(g => g.species === 'shoak')
    const foishGenerations = world.history.filter(g => g.species === 'foish')
    const summary = {
        seed,
        ticks,
        msPerTick: Number((elapsed / ticks).toFixed(3)),
        shoakGenerations: shoakGenerations.length,
        allTimeBestScore: world.frenzy.allTimeBest,
        meanScoreFirst5: mean(shoakGenerations.slice(0, 5).map(g => g.meanScore)),
        meanBestScoreLast5: mean(shoakGenerations.slice(-5).map(g => g.bestScore)),
        meanScoreLast5: mean(shoakGenerations.slice(-5).map(g => g.meanScore)),
        // Blind-search stats over the last 10 cohorts (see GenerationStats in src/sim/world.js)
        meanReacquireTicksLast10: meanFinite(shoakGenerations.slice(-10).map(g => g.meanReacquireTicks)),
        reacquireRateLast10: meanFinite(shoakGenerations.slice(-10).map(g => g.reacquireRate)),
        blindShareLast10: meanFinite(shoakGenerations.slice(-10).map(g => g.blindShare)),
        meanBlindTurnSDLast10: meanFinite(shoakGenerations.slice(-10).map(g => g.meanBlindTurnSD)),
        shoakNeighbourDistanceLast10: meanFinite(shoakGenerations.slice(-10).map(g => g.meanNeighbourDistance)),
        foishNeighbourDistanceLast10: meanFinite(foishGenerations.slice(-10).map(g => g.meanNeighbourDistance)),
        foishGenerations: foishGenerations.length,
        meanFoishLifespanFirst5: mean(foishGenerations.slice(0, 5).map(g => g.meanLifespan)),
        meanFoishLifespanLast5: mean(foishGenerations.slice(-5).map(g => g.meanLifespan)),
        aliveShoaks: world.frenzy.population().length,
        aliveFoishes: world.school.population().length,
        // The last cohort's brains, dropped out of sight of a few foishes (see scripts/lib/probe.js)
        ...(values.probe ? {searchProbe: roundAll(searchProbe(
            world.frenzy.graveyard.corpses.slice(-params.frenzySize).map((/** @type {any} */ c) => c.brain),
            params,
            {seed}
        ))} : {}),
    }

    if (!values.quiet) {
        console.log(JSON.stringify(summary))
    }

    runs.push({...summary, generations: world.history})
}

if (values.out) {
    mkdirSync(dirname(values.out), {recursive: true})
    writeFileSync(values.out, JSON.stringify({params, runs}, null, 2) + '\n')
    console.log(`Wrote ${values.out}`)
}
