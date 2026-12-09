// @ts-check
import assert from 'node:assert'
import { describe, it } from 'node:test'
import World from '../src/sim/world.js'
import {rayCount} from '../src/motile/sighted.js'

const newShoak = () => {
    const world = new World({frenzySize: 1, schoolSize: 1}, {seed: 3})
    return {world, shoak: world.frenzy.population()[0]}
}

/**
 * Calls think() with a fixed sight and returns the heading change it asked for.
 * @param {any} shoak
 * @param {number[]} sight
 */
const turnFor = (shoak, sight) => {
    shoak.see = () => sight
    shoak.velocity.x = shoak.baseSpeed
    shoak.velocity.y = 0
    let desired = null
    shoak.steer = (/** @type {any} */ target) => { desired = target }
    shoak.think()
    return /** @type {any} */ (desired).heading()
}

describe('Shoak brain wiring', () => {
    it('feeds the rays to the conv net and hunger to the dense net', () => {
        const {shoak} = newShoak()
        const calls = []
        const evaluate = shoak.brain.evaluate.bind(shoak.brain)
        shoak.brain.evaluate = (/** @type {number[]} */ sight, /** @type {number[]} */ extras) => {
            calls.push({sightLength: sight.length, extras})
            return evaluate(sight, extras)
        }
        shoak.mass = 6
        shoak.think()

        assert.strictEqual(calls[0].sightLength, rayCount(shoak.fov, shoak.resolution))
        assert.deepStrictEqual(calls[0].extras, [1 - 6 / shoak.maxMass])
    })

    it('turns differently depending on what it sees', () => {
        const {shoak} = newShoak()
        const rays = rayCount(shoak.fov, shoak.resolution)
        const blind = new Array(rays).fill(0)
        const preyLeft = blind.map((_, i) => (i < rays / 3 ? 0.8 : 0))
        const preyRight = blind.map((_, i) => (i > 2 * rays / 3 ? 0.8 : 0))

        const turns = [blind, preyLeft, preyRight].map(sight => turnFor(shoak, sight))

        assert.notStrictEqual(turns[0], turns[1])
        assert.notStrictEqual(turns[1], turns[2])
    })

    it('keeps responding to its output even far past the turn limit', () => {
        // With a hard clamp, any raw output beyond ±halfFov gave the same turn, so a brain stuck out there circled
        // whatever it saw. tanh keeps the turn strictly monotonic in the raw output, and inside the field of view.
        const {shoak} = newShoak()
        const halfFov = shoak.fov / 2 * Math.PI / 180
        const turns = [2, 3, -3].map(raw => {
            shoak.brain = /** @type {any} */ ({evaluate: () => [0, raw]})
            return turnFor(shoak, [])
        })

        assert.ok(turns[1] > turns[0], `${turns}`)
        assert.ok(Math.abs(turns[1]) < halfFov && Math.abs(turns[2]) < halfFov)
    })
})

describe('Shoak fitness', () => {
    it('is linear in score', () => {
        const {shoak} = newShoak()
        shoak.angleSD = Math.PI / 18
        shoak.score = 10
        const f10 = shoak.fitness()
        shoak.score = 20

        assert.strictEqual(f10, 10)
        assert.strictEqual(shoak.fitness(), 2 * f10)
    })

    it('scales a non-turning shoak down to a tenth, not to zero', () => {
        const {shoak} = newShoak()
        shoak.score = 10
        shoak.angleSD = 0
        assert.strictEqual(shoak.fitness(), 1)

        shoak.angleSD = Math.PI / 72 // half of the 5 degree threshold
        assert.ok(Math.abs(shoak.fitness() - 5.5) < 1e-9)
    })
})
