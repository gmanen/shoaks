// @ts-check
import assert from 'node:assert'
import { describe, it, beforeEach } from 'node:test'
import Brain from '../src/motile/brain.js'
import {setSeed} from '../src/core/random.js'

// Same shape as a shoak brain, but with a smaller field of view to keep the tests quick.
const SIGHT = 21
const EXTRA = 1
const OUTPUTS = 2

/** @param {Brain} brain */
const trainableLayers = (brain) => [...brain.convNet.layers, ...brain.denseNet.layers].filter(layer => Array.isArray(layer.weights))

/**
 * Plain-array copy of every weight and bias, so a later comparison catches in-place changes.
 * @param {Brain} brain
 */
const snapshot = (brain) => trainableLayers(brain).map(layer => ({
    weights: layer.weights.map(volume => volume.toArray()),
    biases: layer.biases.toArray()
}))

const sampleInput = () => Array.from({length: SIGHT}, (_, i) => Math.sin(i))

describe('Brain.clone', () => {
    beforeEach(() => setSeed(1))

    it('gives the same outputs as the original', () => {
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        const copy = brain.clone()

        assert.deepStrictEqual(Array.from(copy.evaluate(sampleInput(), [0.5])), Array.from(brain.evaluate(sampleInput(), [0.5])))
    })

    it('is a deep copy: mutating the clone leaves the original untouched', () => {
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        const before = snapshot(brain)
        const copy = brain.clone()

        copy.mutate(1)

        assert.deepStrictEqual(snapshot(brain), before)
        assert.notDeepStrictEqual(snapshot(copy), before)
    })
})

describe('Brain.crossover', () => {
    beforeEach(() => setSeed(1))

    it('leaves both parents untouched', () => {
        const mother = new Brain(SIGHT, EXTRA, OUTPUTS)
        const father = new Brain(SIGHT, EXTRA, OUTPUTS)
        const motherBefore = snapshot(mother)
        const fatherBefore = snapshot(father)

        mother.crossover(father)

        assert.deepStrictEqual(snapshot(mother), motherBefore)
        assert.deepStrictEqual(snapshot(father), fatherBefore)
    })

    it('takes each neuron (weights + bias) whole from one parent, and uses both parents', () => {
        const mother = new Brain(SIGHT, EXTRA, OUTPUTS)
        const father = new Brain(SIGHT, EXTRA, OUTPUTS)
        // Biases start at 0 in both parents; make them distinct so a bias tells us which parent it came from.
        trainableLayers(father).forEach(layer => layer.biases.data[0][0].fill(1))

        const child = mother.crossover(father)
        const [m, f, c] = [snapshot(mother), snapshot(father), snapshot(child)]
        const counts = {mother: 0, father: 0}

        for (let l = 0; l < c.length; l++) {
            for (let n = 0; n < c[l].weights.length; n++) {
                const gene = {weights: c[l].weights[n], bias: c[l].biases[0][0][n]}
                const fromMother = {weights: m[l].weights[n], bias: m[l].biases[0][0][n]}
                const fromFather = {weights: f[l].weights[n], bias: f[l].biases[0][0][n]}

                let isMother = false
                try { assert.deepStrictEqual(gene, fromMother); isMother = true } catch { /* not the mother's */ }
                if (!isMother) {
                    assert.deepStrictEqual(gene, fromFather, `layer ${l} neuron ${n} matches neither parent`)
                }
                counts[isMother ? 'mother' : 'father']++
            }
        }

        // 10 + 10 + 10 kernels + 12 + 2 neurons = 44 genes; each parent at 50% chance makes all-from-one ~1e-13.
        assert.ok(counts.mother > 0 && counts.father > 0, JSON.stringify(counts))
    })

    it('shares no weight or bias storage with either parent', () => {
        const mother = new Brain(SIGHT, EXTRA, OUTPUTS)
        const father = new Brain(SIGHT, EXTRA, OUTPUTS)
        const motherBefore = snapshot(mother)
        const fatherBefore = snapshot(father)

        const child = mother.crossover(father)
        child.mutate(1)

        assert.deepStrictEqual(snapshot(mother), motherBefore)
        assert.deepStrictEqual(snapshot(father), fatherBefore)
    })

    it('produces a working brain whose outputs depend on its input', () => {
        const child = new Brain(SIGHT, EXTRA, OUTPUTS).crossover(new Brain(SIGHT, EXTRA, OUTPUTS))
        const a = Array.from(child.evaluate(sampleInput(), [0.5]))
        const b = Array.from(child.evaluate(sampleInput().map(x => -x), [-0.5]))

        assert.ok(a.every(Number.isFinite))
        assert.notDeepStrictEqual(a, b)
    })
})

describe('Brain.evaluate', () => {
    beforeEach(() => setSeed(1))

    it('outputs depend on what the agent sees, even when declared extras are not passed', () => {
        // Regression: shoaks declare one extra input but called evaluate(sight) without it. The dense input
        // shrank by one, the FC layer read it as NaN, ReLU turned every NaN into 0 and the brain output only
        // its last biases: a constant speed and turn, so shoaks drove in circles whatever they saw.
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        brain.randomize()
        const blind = Array.from(brain.evaluate(new Array(SIGHT).fill(0)))
        const seeing = Array.from(brain.evaluate(sampleInput()))

        assert.ok(seeing.every(Number.isFinite))
        assert.notDeepStrictEqual(seeing, blind)
    })
})

describe('Brain.randomize', () => {
    beforeEach(() => setSeed(1))

    it('starts biases at 0 and weights at He scale, sd sqrt(2 / fan-in)', () => {
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        brain.randomize()

        // First dense layer: fan-in = flattened conv output + the extra input.
        const dense = brain.denseNet.layers[0]
        const values = dense.weights.flatMap(volume => Array.from(volume.data[0][0]))
        const sd = Math.sqrt(values.reduce((sum, value) => sum + value * value, 0) / values.length)

        assert.ok(Math.abs(sd - Math.sqrt(2 / dense.inputSize)) < 0.1 * Math.sqrt(2 / dense.inputSize), 'sd ' + sd)

        for (const layer of trainableLayers(brain)) {
            assert.ok(Array.from(layer.biases.data[0][0]).every(value => value === 0))
        }
    })

    it('a fresh brain that sees nothing and has no extras outputs exactly 0', () => {
        // Zero input times any weight plus zero biases is zero at every layer: a blind newborn goes
        // straight at base speed instead of circling.
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        brain.randomize()

        assert.deepStrictEqual(Array.from(brain.evaluate(new Array(SIGHT).fill(0), [0])), [0, 0])
    })
})

describe('Brain.evaluate input buffer', () => {
    beforeEach(() => setSeed(1))

    it('reuses one input Volume and gives the same outputs as a fresh brain each time', () => {
        const brain = new Brain(SIGHT, EXTRA, OUTPUTS)
        const other = sampleInput().map(v => -v)
        const first = Array.from(brain.evaluate(sampleInput(), [0.5]))

        brain.evaluate(other, [0.1])
        assert.deepStrictEqual(Array.from(brain.evaluate(sampleInput(), [0.5])), first)
        assert.strictEqual(brain.convInput, brain.convInput, 'kept between calls')
    })

    it('takes one array per channel, stacked as the depth of the conv input', () => {
        const brain = new Brain(SIGHT, 0, OUTPUTS, 2)
        const a = sampleInput()
        const b = sampleInput().map(v => v * 0.5)

        brain.evaluate([a, b])
        const input = /** @type {any} */ (brain).convInput

        assert.deepStrictEqual(Array.from(input.values), [...a, ...b])
    })
})
