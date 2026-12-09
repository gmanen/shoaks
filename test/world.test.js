import assert from 'node:assert'
import {describe, it} from 'node:test'
import World from '../src/sim/world.js'
import {resolveParams, defaultParams} from '../src/sim/params.js'

const snapshot = (world) => ({
    tick: world.tick,
    history: world.history,
    shoaks: world.frenzy.population().map(s => [s.id, s.position.x, s.position.y, s.mass, s.score]),
    foishes: world.school.population().map(f => [f.id, f.position.x, f.position.y]),
})

const run = (seed, ticks, params = {frenzySize: 5}) => {
    const world = new World(params, {seed})
    for (let i = 0; i < ticks; i++) world.step()
    return world
}

describe('World', () => {
    it('populates both species from params', () => {
        const world = new World({frenzySize: 4, schoolSize: 3}, {seed: 1})
        assert.strictEqual(world.frenzy.population().length, 4)
        assert.strictEqual(world.school.population().length, 12)
    })

    it('is deterministic for a given seed', () => {
        assert.deepStrictEqual(snapshot(run(123, 400)), snapshot(run(123, 400)))
    })

    it('diverges for different seeds', () => {
        assert.notDeepStrictEqual(snapshot(run(1, 50)), snapshot(run(2, 50)))
    })

    it('records generation stats when a species goes extinct', () => {
        const world = run(1, 600)
        const shoakGenerations = world.history.filter(g => g.species === 'shoak')
        assert.ok(shoakGenerations.length >= 1, 'at least one shoak generation should end within 600 ticks')
        for (const generation of shoakGenerations) {
            assert.ok(generation.individuals > 0)
            assert.ok(generation.bestScore >= generation.meanScore)
            assert.ok(Number.isFinite(generation.meanFitness))
        }
    })

    it('keeps every motile inside the world', () => {
        const world = run(4, 300)
        for (const motile of [...world.frenzy.population(), ...world.school.population()]) {
            assert.ok(motile.position.x >= 0 && motile.position.x <= world.params.width)
            assert.ok(motile.position.y >= 0 && motile.position.y <= world.params.height)
        }
    })

    it('records debug rays only in debug mode', () => {
        const plain = new World({frenzySize: 1}, {seed: 1})
        plain.step()
        assert.strictEqual(plain.frenzy.population()[0].debugDraw, null)

        const debug = new World({frenzySize: 1}, {seed: 1, debug: true})
        debug.step()
        const draw = debug.frenzy.population()[0].debugDraw
        assert.ok(draw && draw.rays.length === defaultParams.shoakFov * defaultParams.shoakResolution)
    })
})

describe('Params', () => {
    it('coerces numeric strings from the UI or CLI', () => {
        assert.strictEqual(resolveParams({frenzySize: '12'}).frenzySize, 12)
        assert.strictEqual(resolveParams({foishBrains: 'true'}).foishBrains, true)
    })

    it('rejects unknown names and non-numeric values', () => {
        assert.throws(() => resolveParams({frenzySzie: 3}), /Unknown simulation parameter/)
        assert.throws(() => resolveParams({frenzySize: 'lots'}), /must be a number/)
    })
})
