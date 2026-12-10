// @ts-check
import assert from 'node:assert'
import {describe, it} from 'node:test'
import World from '../src/sim/world.js'
import {searchProbe} from '../scripts/lib/probe.js'

describe('searchProbe', () => {
    it('times how long each brain takes to see a foish, without touching the brains', () => {
        const world = new World({frenzySize: 2}, {seed: 1})
        const brains = world.frenzy.population().map((/** @type {any} */ s) => s.brain)
        const before = JSON.stringify(brains.map(b => b.denseNet.layers[0].weights[0].data))

        const result = searchProbe(brains, world.params, {seed: 1, trials: 2, maxTicks: 300})

        assert.strictEqual(result.trials, 4)
        assert.ok(result.foundShare >= 0 && result.foundShare <= 1)
        assert.ok(result.meanTicksSearched > 0 && result.meanTicksSearched <= 300)
        assert.strictEqual(JSON.stringify(brains.map(b => b.denseNet.layers[0].weights[0].data)), before)
    })

    it('is deterministic for a seed', () => {
        const world = new World({frenzySize: 2}, {seed: 1})
        const brains = world.frenzy.population().map((/** @type {any} */ s) => s.brain)
        const run = () => searchProbe(brains, world.params, {seed: 5, trials: 1, maxTicks: 200})
        assert.deepStrictEqual(run(), run())
    })
})
