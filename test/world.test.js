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

    it('records a cohort entry every frenzySize shoak deaths, even when the population never goes extinct', () => {
        const world = new World({frenzySize: 5}, {seed: 1})
        let deaths = 0
        let extinctions = 0
        const remove = world.frenzy.remove.bind(world.frenzy)
        world.frenzy.remove = (individual) => { deaths++; remove(individual) }

        for (let i = 0; i < 1500; i++) {
            if (world.frenzy.isExtinct()) extinctions++
            world.step()
        }

        const cohorts = world.history.filter(g => g.species === 'shoak')
        const recorded = cohorts.reduce((total, cohort) => total + cohort.individuals, 0)

        assert.ok(cohorts.length >= 2, `expected several cohorts, got ${cohorts.length} from ${deaths} deaths`)
        assert.deepStrictEqual(cohorts.map(c => c.generation), cohorts.map((_, i) => i + 1))
        // Every death is in exactly one cohort, except the ones still waiting for their cohort to fill up.
        assert.ok(recorded <= deaths && deaths - recorded < 5, `${recorded} recorded of ${deaths} deaths`)
        // Only a cohort flushed by an extinction can be partial.
        assert.ok(cohorts.filter(c => c.individuals !== 5).length <= extinctions)

        for (const cohort of cohorts) {
            assert.ok(cohort.individuals > 0)
            assert.ok(cohort.bestScore >= cohort.meanScore)
            assert.ok(Number.isFinite(cohort.meanFitness))
        }
    })

    it('counts the cohort in progress, which advances while the breeding generation stays put', () => {
        const world = new World({frenzySize: 5}, {seed: 1})
        assert.strictEqual(world.cohort('shoak'), 1)
        assert.strictEqual(world.cohort('foish'), 1)

        for (let i = 0; i < 1500; i++) world.step()

        const closed = world.history.filter(g => g.species === 'shoak').length
        assert.ok(closed >= 2)
        // The cohort being filled is the one after the last recorded one.
        assert.strictEqual(world.cohort('shoak'), closed + 1)
        assert.ok(world.cohort('shoak') > world.frenzy.generation, 'the page used to show frenzy.generation, stuck at 1')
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
    })

    it('accepts only the listed values of a string parameter', () => {
        assert.strictEqual(resolveParams({foishMode: 'brain'}).foishMode, 'brain')
        assert.throws(() => resolveParams({foishMode: 'brian'}), /must be one of flock, hybrid, brain/)
    })

    it('rejects unknown names and non-numeric values', () => {
        assert.throws(() => resolveParams({frenzySzie: 3}), /Unknown simulation parameter/)
        assert.throws(() => resolveParams({frenzySize: 'lots'}), /must be a number/)
    })
})
