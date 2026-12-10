// @ts-check
import assert from 'node:assert'
import { describe, it } from 'node:test'
import World from '../src/sim/world.js'
import Vec2 from '../src/core/vec2.js'
import {Point, Circle, Quadtree} from '../src/quadtree/quadtree.js'
import {canSee, rayCount} from '../src/motile/sighted.js'

/**
 * An eye at (100, 300) looking along +x, 10 rays over 10 degrees (ray 5 points straight ahead), and a quadtree
 * holding the given discs.
 *
 * see() only tests a disc against the ray whose 1-degree slice holds the disc's centre, so a disc shows up in
 * one ray however wide it looks. The tests put things in the same slice to make one hide another.
 * @param {{id: string, type: string, x: number, y?: number, r: number}[]} things y defaults to the eye's axis
 */
const scene = (things) => {
    const qtree = new Quadtree(300, 300, 300, 300, 4)
    for (const {id, type, x, y = 300, r} of things) {
        qtree.insert(new Point(id, type, x, y, new Circle(x, y, r), {color: 0}))
    }
    const self = /** @type {any} */ ({
        id: 'eye', world: null, position: new Vec2(100, 300), velocity: new Vec2(1, 0),
        fov: 10, resolution: 1, sightRadius: 300,
    })
    Object.assign(self, canSee(self))
    return {qtree, eye: self}
}

// Straight ahead: a foish 50 px away, and a shoak behind it, 150 px away.
const foishInFront = [{id: 'f', type: 'foish', x: 150, r: 5}, {id: 's', type: 'shoak', x: 250, r: 10}]
const AHEAD = 5

describe('Sight channels', () => {
    it('without occlusion, each channel sees its own kind through the others', () => {
        const {qtree, eye} = scene(foishInFront)
        const [foish, shoak] = eye.seeChannels(qtree, ['foish', 'shoak'], false)

        assert.strictEqual(foish.length, rayCount(10, 1))
        // 45 px to the foish's edge reads 1 - 45/300, 140 px to the shoak's 1 - 140/300.
        assert.ok(Math.abs(foish[AHEAD] - (1 - 45 / 300)) < 1e-9, `foish ${foish}`)
        assert.ok(Math.abs(shoak[AHEAD] - (1 - 140 / 300)) < 1e-9, `shoak ${shoak}`)
    })

    it('with occlusion, what is behind the first hit is hidden', () => {
        const {qtree, eye} = scene(foishInFront)
        const xray = eye.seeChannels(qtree, ['foish', 'shoak'], false)
        const [foish, shoak] = eye.seeChannels(qtree, ['foish', 'shoak'], true)

        assert.deepStrictEqual(foish, xray[0])
        assert.ok(shoak.every((/** @type {number} */ v) => v === 0), `shoak ${shoak}`)
    })

    it('with occlusion, each ray lands in the channel of the kind it hit, and only there', () => {
        // A shoak straight ahead, and a foish 3 degrees to the left of it (y grows downwards, angles clockwise).
        const left = 300 - 150 * Math.tan(3 * Math.PI / 180)
        const {qtree, eye} = scene([{id: 's', type: 'shoak', x: 150, r: 5}, {id: 'f', type: 'foish', x: 250, y: left, r: 5}])
        const [foish, shoak] = eye.seeChannels(qtree, ['foish', 'shoak'], true)

        assert.deepStrictEqual(shoak.map((/** @type {number} */ v) => v > 0), shoak.map((_, i) => i === AHEAD))
        assert.deepStrictEqual(foish.map((/** @type {number} */ v) => v > 0), foish.map((_, i) => i === AHEAD - 3))
    })

    it('with one channel, occlusion changes nothing', () => {
        const {qtree, eye} = scene(foishInFront)
        assert.deepStrictEqual(eye.seeChannels(qtree, ['shoak'], true), eye.seeChannels(qtree, ['shoak'], false))
    })
})

describe('shoakSeesShoaks', () => {
    /** @param {Record<string, unknown>} params */
    const shoakOf = (params) => new World({frenzySize: 2, schoolSize: 1, ...params}, {seed: 5}).frenzy.population()[0]

    it('gives the shoak brain a second input channel', () => {
        assert.strictEqual(/** @type {any} */ (shoakOf({}).brain.convNet.layers[0]).inputShape[2], 1)
        assert.strictEqual(/** @type {any} */ (shoakOf({shoakSeesShoaks: true}).brain.convNet.layers[0]).inputShape[2], 2)
    })

    it('feeds [foish, shoak] channels to the brain, and keeps blind stats on the foish channel', () => {
        const shoak = shoakOf({shoakSeesShoaks: true})
        const rays = rayCount(shoak.fov, shoak.resolution)
        /** @type {any[]} */
        const inputs = []
        const evaluate = shoak.brain.evaluate.bind(shoak.brain)
        shoak.brain.evaluate = (/** @type {any} */ sight, /** @type {number[]} */ extras) => {
            inputs.push(sight)
            return evaluate(sight, extras)
        }
        // Only a rival in sight: two channels reach the brain, and the shoak still counts as blind to prey.
        shoak.see = (/** @type {any} */ qtree, /** @type {string[]} */ types) =>
            new Array(rays).fill(types[0] === 'shoak' ? 0.5 : 0)
        shoak.think()

        assert.strictEqual(inputs[0].length, 2)
        assert.ok(inputs[0][0].every((/** @type {number} */ v) => v === 0))
        assert.ok(inputs[0][1].every((/** @type {number} */ v) => v === 0.5))
        assert.strictEqual(shoak.blindTotal, 1)
    })

    it('runs a world with both settings on, finite and deterministic', () => {
        const run = () => {
            const world = new World({frenzySize: 4, shoakSeesShoaks: true, sightOcclusion: true}, {seed: 9})
            for (let i = 0; i < 400; i++) world.step()
            return world.frenzy.population().map(s => [s.position.x, s.position.y])
        }
        const a = run()
        assert.ok(a.flat().every(Number.isFinite))
        assert.deepStrictEqual(a, run())
    })
})

describe('Neighbour distance stat', () => {
    it('records each species\' mean distance to its nearest neighbour in its cohorts', () => {
        const world = new World({frenzySize: 5}, {seed: 1})
        for (let i = 0; i < 1500; i++) world.step()

        assert.ok(world.history.some(g => g.species === 'shoak') && world.history.some(g => g.species === 'foish'))
        for (const cohort of world.history) {
            const d = /** @type {number} */ (cohort.meanNeighbourDistance)
            // Inside the 1200 x 600 world, so never more than its diagonal.
            assert.ok(d > 0 && d < Math.hypot(1200, 600), `${cohort.species} ${d}`)
        }
    })
})
