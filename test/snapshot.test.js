import assert from 'node:assert'
import {describe, it} from 'node:test'
import World from '../src/sim/world.js'
import {takeSnapshot, chartData, SHOAK_STRIDE, FOISH_STRIDE} from '../src/sim/snapshot.js'
import {ticksOwed, msUntilNextTick} from '../src/sim/pacing.js'

const state = world => ({
    tick: world.tick,
    history: world.history,
    shoaks: world.frenzy.population().map(s => [s.id, s.position.x, s.position.y, s.mass, s.score]),
    foishes: world.school.population().map(f => [f.id, f.position.x, f.position.y]),
})

describe('takeSnapshot', () => {
    it('copies every agent, in population order', () => {
        const world = new World({frenzySize: 3, schoolSize: 2}, {seed: 1})
        for (let i = 0; i < 10; i++) world.step()
        const snapshot = takeSnapshot(world, {pov: true})

        const shoaks = world.frenzy.population()
        assert.strictEqual(snapshot.shoaks.length, shoaks.length * SHOAK_STRIDE)
        assert.deepStrictEqual([...snapshot.shoaks.subarray(0, SHOAK_STRIDE)],
            [shoaks[0].position.x, shoaks[0].position.y, shoaks[0].radius, shoaks[0].color])

        const foishes = world.school.population()
        const last = foishes[foishes.length - 1]
        assert.strictEqual(snapshot.foishes.length, foishes.length * FOISH_STRIDE)
        assert.deepStrictEqual([...snapshot.foishes.subarray(-FOISH_STRIDE)],
            [last.color, ...last.shape.flatMap(corner => [corner.x, corner.y])])

        assert.strictEqual(snapshot.stats.alive, shoaks.length)
        assert.strictEqual(snapshot.highlights.length, 2)
        assert.strictEqual(snapshot.pov.shoak.sight.length, world.frenzy.aliveBest.sight.length)
        assert.strictEqual(snapshot.debug, null)
    })

    it('can be cloned and transferred: no functions or agent objects inside', () => {
        const world = new World({frenzySize: 2, schoolSize: 2}, {seed: 1, debug: true})
        for (let i = 0; i < 5; i++) world.step()
        const snapshot = takeSnapshot(world, {pov: true})
        // structuredClone is what postMessage uses; it throws on functions
        const copy = structuredClone(snapshot, {transfer: [snapshot.shoaks.buffer, snapshot.foishes.buffer]})
        assert.ok(copy.debug.quadtree.boundary.w > 0)
        assert.strictEqual(copy.debug.shoaks.length, 2)
    })

    it('does not change a seeded run, nor does reading the chart', () => {
        // One after the other: every world draws from the same seeded RNG, so they cannot step interleaved
        const plain = new World({frenzySize: 5}, {seed: 7})
        for (let i = 0; i < 400; i++) plain.step()
        const expected = state(plain)

        const watched = new World({frenzySize: 5}, {seed: 7})
        for (let i = 0; i < 400; i++) {
            watched.step()
            takeSnapshot(watched, {pov: true})
            chartData(watched, i % 3)
            chartData(watched, 'aliveBest')
        }

        assert.deepStrictEqual(state(watched), expected)
    })
})

describe('pacing', () => {
    it('owes 60 ticks per second of wall time, minus those already run', () => {
        assert.strictEqual(ticksOwed(1000, 0, 0), 60)
        assert.strictEqual(ticksOwed(1000, 0, 58), 2)
        assert.strictEqual(ticksOwed(1000, 0, 70), 0)
        assert.strictEqual(ticksOwed(1016, 1000, 0), 0)
        assert.strictEqual(ticksOwed(1017, 1000, 0), 1)
    })

    it('waits until the next tick is due', () => {
        assert.ok(Math.abs(msUntilNextTick(0, 0, 0) - 1000 / 60) < 1e-9)
        assert.strictEqual(msUntilNextTick(500, 0, 0), 0)
    })
})
