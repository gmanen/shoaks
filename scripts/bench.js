// @ts-check
/**
 * Micro and macro benchmarks. Prints median time per operation and the change against
 * bench/baseline.json.
 *
 *   yarn bench                 # run and compare with the stored baseline
 *   yarn bench --save          # run and overwrite the baseline
 *   yarn bench --filter tick   # only cases whose name contains "tick"
 *
 * Timings depend on the machine: compare runs made on the same machine. For a PR, run
 * `yarn bench` on master and on your branch, back to back.
 */
import {parseArgs} from 'node:util'
import {existsSync, mkdirSync, readFileSync, writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import World from '../src/sim/world.js'
import Brain from '../src/motile/brain.js'
import {Circle} from '../src/quadtree/quadtree.js'
import {setSeed, random} from '../src/core/random.js'

const baselinePath = fileURLToPath(new URL('../bench/baseline.json', import.meta.url))

const {values} = parseArgs({
    options: {
        save: {type: 'boolean', default: false},
        filter: {type: 'string', default: ''},
        samples: {type: 'string', default: '9'},
    },
})

const samples = parseInt(values.samples ?? '9', 10)

/**
 * @typedef {object} Case
 * @property {string} name
 * @property {() => (() => void)} setup returns the function to time
 * @property {number} opsPerSample how many calls make one sample
 */

/** @type {Case[]} */
const cases = [
    {
        name: 'brain.evaluate (shoak, 91 inputs)',
        opsPerSample: 200,
        setup: () => {
            setSeed(1)
            const brain = new Brain(90, 1, 2)
            brain.randomize()
            // Same call as shoak.think(): 90 rays into the conv net, hunger as the dense net's extra input
            const sight = Array.from({length: 90}, () => random())
            return () => { brain.evaluate(sight, [0.5]) }
        },
    },
    {
        name: 'quadtree.query r=300 (180 motiles)',
        opsPerSample: 500,
        setup: () => {
            const world = new World({frenzySize: 30, foishMode: 'flock'}, {seed: 1})
            const circle = new Circle(600, 300, 300)
            return () => { world.qtree.query(circle, {types: ['foish']}) }
        },
    },
    {
        name: 'scent.rebuild (150 foishes)',
        opsPerSample: 500,
        setup: () => {
            const world = new World({frenzySize: 30, shoakSmell: true}, {seed: 1})
            const scent = /** @type {import('../src/sim/scent.js').default} */ (world.scent)
            return () => { scent.rebuild(world.school.population()) }
        },
    },
    {
        name: 'world.step (30 shoak brains, memory + smell)',
        opsPerSample: 5,
        setup: () => {
            const world = new World({frenzySize: 30, shoakMemory: true, shoakSmell: true}, {seed: 1})
            for (let i = 0; i < 20; i++) world.step()
            return () => { world.step() }
        },
    },
    ...[30, 100, 300].map(frenzySize => ({
        name: `world.step (${frenzySize} shoak brains, ${frenzySize * 5} foishes)`,
        opsPerSample: frenzySize >= 300 ? 1 : 5,
        setup: () => {
            // Flocking foishes, so these lines keep measuring the shoak brains against the saved baseline.
            const world = new World({frenzySize, foishMode: 'flock'}, {seed: 1})
            for (let i = 0; i < 20; i++) world.step() // warm up past the first frames
            return () => { world.step() }
        },
    })),
    // Roadmap task 12's target: 500 brains in a 60 fps frame (16 ms). Thinking every 4 ticks makes each tick
    // run about a quarter of the brains; 500 flocking foishes keep the rest of the tick small.
    ...[1, 4].map(shoakThinkInterval => ({
        name: `world.step (500 shoak brains thinking every ${shoakThinkInterval}, 500 foishes)`,
        opsPerSample: 1,
        setup: () => {
            const world = new World({frenzySize: 500, schoolSize: 1, foishMode: 'flock', shoakThinkInterval}, {seed: 1})
            for (let i = 0; i < 20; i++) world.step()
            return () => { world.step() }
        },
    })),
    ...['hybrid', 'brain'].map(foishMode => ({
        name: `world.step (30 shoak brains, 150 ${foishMode} foishes)`,
        opsPerSample: 5,
        setup: () => {
            const world = new World({frenzySize: 30, foishMode}, {seed: 1})
            for (let i = 0; i < 20; i++) world.step()
            return () => { world.step() }
        },
    })),
    ...[
        ['shoaks see shoaks', {shoakSeesShoaks: true}],
        ['shoaks see shoaks + occlusion', {shoakSeesShoaks: true, sightOcclusion: true}],
    ].map(([label, params]) => ({
        name: `world.step (30 shoak brains, 150 hybrid foishes, ${label})`,
        opsPerSample: 5,
        setup: () => {
            const world = new World({frenzySize: 30, ...(/** @type {object} */ (params))}, {seed: 1})
            for (let i = 0; i < 20; i++) world.step()
            return () => { world.step() }
        },
    })),
]

/** @param {number[]} values */
const median = (values) => {
    const sorted = [...values].sort((a, b) => a - b)
    const mid = sorted.length >> 1
    return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

/** @type {Record<string, number>} */
const baseline = existsSync(baselinePath) ? JSON.parse(readFileSync(baselinePath, 'utf8')).results : {}
/** @type {Record<string, number>} */
const results = {}

for (const benchCase of cases) {
    if (values.filter && !benchCase.name.includes(values.filter)) continue

    const fn = benchCase.setup()

    // Warm-up so the JIT has compiled the hot paths
    for (let i = 0; i < benchCase.opsPerSample; i++) fn()

    const timings = []
    for (let s = 0; s < samples; s++) {
        const start = performance.now()
        for (let i = 0; i < benchCase.opsPerSample; i++) fn()
        timings.push((performance.now() - start) / benchCase.opsPerSample)
    }

    const ms = median(timings)
    results[benchCase.name] = Number(ms.toFixed(4))

    const before = baseline[benchCase.name]
    const change = before ? ` (${ms > before ? '+' : ''}${((ms / before - 1) * 100).toFixed(1)}% vs baseline ${before} ms)` : ''
    console.log(`${benchCase.name.padEnd(48)} ${ms.toFixed(4).padStart(10)} ms/op${change}`)
}

if (values.save) {
    mkdirSync(fileURLToPath(new URL('../bench/', import.meta.url)), {recursive: true})
    writeFileSync(baselinePath, JSON.stringify({
        node: process.version,
        date: new Date().toISOString().slice(0, 10),
        results: {...baseline, ...results},
    }, null, 2) + '\n')
    console.log(`Saved ${baselinePath}`)
}
