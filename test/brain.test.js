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
