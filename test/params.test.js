// @ts-check
import assert from 'node:assert'
import {describe, it, beforeEach} from 'node:test'
import {defaultParams, paramSpecs, paramGroups, paramApplies, resolveParams} from '../src/sim/params.js'
import Population from '../src/evolution/population.js'
import Brain from '../src/motile/brain.js'
import World from '../src/sim/world.js'
import {setSeed} from '../src/core/random.js'

/** @typedef {keyof import('../src/sim/params.js').Params} Name */

const names = /** @type {Name[]} */ (Object.keys(defaultParams))

describe('Parameter specs (what the page builds its controls from)', () => {
    it('every parameter has a spec, and every spec a parameter', () => {
        assert.deepStrictEqual([...Object.keys(paramSpecs)].sort(), [...names].sort())
    })

    it('every spec sits in a known group', () => {
        for (const name of names) {
            assert.ok(paramGroups.includes(paramSpecs[name].group), `${name}: unknown group ${paramSpecs[name].group}`)
        }
    })

    it('every numeric default is inside its slider range and on one of its stops', () => {
        for (const name of names) {
            const value = defaultParams[name]
            if (typeof value !== 'number') continue

            const {min, max, step} = paramSpecs[name]
            assert.ok(min !== undefined && max !== undefined && step !== undefined, `${name}: numbers need min, max and step`)
            assert.ok(value >= min && value <= max, `${name}: default ${value} outside ${min}..${max}`)

            const stops = (value - min) / step
            assert.ok(Math.abs(stops - Math.round(stops)) < 1e-9, `${name}: default ${value} is not a stop of ${min} + k x ${step}`)
        }
    })

    it('string parameters list their choices, including the default; booleans have no range', () => {
        for (const name of names) {
            const value = defaultParams[name]
            const spec = paramSpecs[name]

            if (typeof value === 'string') {
                assert.ok(spec.choices && spec.choices.includes(value), `${name}: default ${value} not in its choices`)
            } else if (typeof value === 'boolean') {
                assert.ok(spec.min === undefined && spec.choices === undefined, `${name}: a checkbox has no range`)
            }
        }
    })

    it('`requires` names real parameters with values they can take', () => {
        for (const name of names) {
            for (const [other, wanted] of Object.entries(paramSpecs[name].requires ?? {})) {
                assert.ok(other in defaultParams, `${name} requires unknown ${other}`)
                for (const value of Array.isArray(wanted) ? wanted : [wanted]) {
                    assert.strictEqual(typeof value, typeof defaultParams[/** @type {Name} */ (other)], `${name}: ${other} = ${value}`)
                }
            }
        }
    })

    it('greys out what does not apply: tournament size under roulette, foish sight in flock mode', () => {
        assert.strictEqual(paramApplies('tournamentSize', resolveParams({})), false)
        assert.strictEqual(paramApplies('tournamentSize', resolveParams({selection: 'tournament'})), true)
        assert.strictEqual(paramApplies('foishFov', resolveParams({foishMode: 'flock'})), false)
        assert.strictEqual(paramApplies('foishFov', resolveParams({foishMode: 'brain'})), true)
        assert.strictEqual(paramApplies('frenzySize', resolveParams({})), true)
    })

    it('rejects an eye with too few rays for its conv layers, instead of crashing in the brain', () => {
        // 45° at 0.05 rays per degree is 1 ray; the 3 conv layers need 7.
        assert.throws(() => resolveParams({foishFov: 45, foishResolution: 0.05}), /conv layers need at least 7/)
        assert.doesNotThrow(() => resolveParams({foishFov: 45, foishResolution: 0.05, foishMode: 'flock'}))
        assert.doesNotThrow(() => resolveParams({foishFov: 45, foishResolution: 0.2, foishConvLayers: 1}))
    })
})

describe('Brain size parameters', () => {
    beforeEach(() => setSeed(5))

    /** @param {any} brain */
    const convKernels = brain => brain.convNet.layers.filter((/** @type {any} */ l) => Array.isArray(l.weights)).map((/** @type {any} */ l) => l.weights.length)

    it('the defaults build the historical shape: 3 conv layers of 10 kernels, 12 hidden neurons', () => {
        const brain = new Brain(90, 1, 2)
        assert.deepStrictEqual(convKernels(brain), [10, 10, 10])
        assert.strictEqual(brain.flattenedConvSize, 84 * 10)
        assert.strictEqual(/** @type {any} */ (brain.denseNet.layers[0]).nbNeurons, 12)
    })

    it('conv layers, kernels and hidden neurons set the shape; each conv layer trims one ray per side', () => {
        const brain = new Brain(90, 1, 2, 1, {convLayers: 1, convKernels: 4, hiddenNeurons: 7})
        assert.deepStrictEqual(convKernels(brain), [4])
        assert.strictEqual(brain.flattenedConvSize, 88 * 4)
        assert.strictEqual(/** @type {any} */ (brain.denseNet.layers[0]).nbNeurons, 7)
        assert.strictEqual(brain.evaluate(new Array(90).fill(0.5), [0.2]).length, 2)
        assert.strictEqual(brain.clone().evaluate(new Array(90).fill(0.5), [0.2]).length, 2)
    })

    it('shoaks and thinking foishes are built from their params', () => {
        const world = new World({
            frenzySize: 2, schoolSize: 1,
            shoakConvLayers: 2, shoakConvKernels: 6, shoakHiddenNeurons: 5,
            foishConvLayers: 1, foishConvKernels: 3, foishHiddenNeurons: 9,
        }, {seed: 1})
        const shoak = /** @type {any} */ (world.frenzy.population()[0])
        const foish = /** @type {any} */ (world.school.population()[0])

        assert.deepStrictEqual(convKernels(shoak.brain), [6, 6])
        assert.strictEqual(shoak.brain.denseNet.layers[0].nbNeurons, 5)
        assert.deepStrictEqual(convKernels(foish.brain), [3])
        assert.strictEqual(foish.brain.denseNet.layers[0].nbNeurons, 9)
        world.step()
    })
})

describe('Mutation strength and crossover share', () => {
    beforeEach(() => setSeed(11))

    /** @param {Brain} a @param {Brain} b */
    const meanAbsChange = (a, b) => {
        const weights = (/** @type {Brain} */ brain) => brain.denseNet.layers[0].weights.flatMap((/** @type {any} */ v) => [...v.data[0][0]])
        const before = weights(a)
        const after = weights(b)
        return before.reduce((total, w, i) => total + Math.abs(after[i] - w), 0) / before.length
    }

    it('scales the size of a mutation, not how many weights mutate', () => {
        const brain = new Brain(30, 1, 2)
        brain.randomize()

        setSeed(3)
        const weak = brain.clone()
        weak.mutate(1, 1)
        setSeed(3)
        const strong = brain.clone()
        strong.mutate(1, 3)

        // Same seed, so the same Gaussian draws: the strong mutation is exactly 3 times the weak one.
        assert.ok(Math.abs(meanAbsChange(brain, strong) / meanAbsChange(brain, weak) - 3) < 1e-9)
    })

    /** Counts births by kind with a breedable stand-in. @param {number} share */
    const births = share => {
        const kinds = {clone: 0, cross: 0}
        const breeder = () => ({
            score: 1, fitness: () => 1, mutate: () => {},
            cloneSelf: () => { kinds.clone++; return breeder() },
            reproduce: () => { kinds.cross++; return breeder() },
        })
        const population = new Population(50, 1, 0, () => breeder(), {crossoverShare: share})
        population.individuals.push(breeder(), breeder())
        population.reproduce()
        return kinds
    }

    it('0 means only clones, 1 only crossovers, 0.5 about half each', () => {
        assert.deepStrictEqual(births(0), {clone: 48, cross: 0})
        assert.deepStrictEqual(births(1), {clone: 0, cross: 48})
        const half = births(0.5)
        assert.strictEqual(half.clone + half.cross, 48)
        assert.ok(half.clone > 12 && half.cross > 12, JSON.stringify(half))
    })
})
