// @ts-check
import assert from 'node:assert'
import {describe, it} from 'node:test'
import World from '../src/sim/world.js'
import {rayCount} from '../src/motile/sighted.js'

/**
 * @param {string} foishMode
 * @param {object} [params]
 */
const newWorld = (foishMode, params = {}) => new World({frenzySize: 2, schoolSize: 3, foishMode, ...params}, {seed: 5})

/** @param {World} world */
const firstFoish = (world) => /** @type {any} */ (world.school.population()[0])

/** @param {any} brain */
const convInputShape = (brain) => brain.convNet.layers[0].inputShape

/**
 * Counts calls of one method on every living foish.
 * @param {World} world
 * @param {string} method
 */
const countCalls = (world, method) => {
    const counter = {calls: 0}
    for (const foish of /** @type {any[]} */ (world.school.population())) {
        const original = foish[method]
        foish[method] = (/** @type {any[]} */ ...args) => { counter.calls++; return original(...args) }
    }
    return counter
}

describe('Foish modes', () => {
    it('flock: foishes only flock, and have no brain to build, breed or mutate', () => {
        const world = newWorld('flock')
        const thinks = countCalls(world, 'think')
        const schools = countCalls(world, 'school')
        world.step()

        assert.strictEqual(thinks.calls, 0)
        assert.strictEqual(schools.calls, world.school.population().length)
        assert.strictEqual(firstFoish(world).brain, null)
        assert.strictEqual(firstFoish(world).cloneSelf(999).brain, null)
    })

    it('hybrid: the brain sees two channels (shoaks, foishes) and outputs 3 flock weights + a steer', () => {
        const world = newWorld('hybrid')
        const foish = firstFoish(world)
        const rays = rayCount(world.params.foishFov, world.params.foishResolution)

        assert.deepStrictEqual(convInputShape(foish.brain), [rays, 1, 2])
        assert.strictEqual(foish.brain.evaluate([new Array(rays).fill(0), new Array(rays).fill(0)]).length, 5)
    })

    it('brain: foishes never flock, and their brain outputs only a steer', () => {
        const world = newWorld('brain')
        const schools = countCalls(world, 'school')
        const thinks = countCalls(world, 'think')
        world.step()

        assert.strictEqual(schools.calls, 0)
        assert.strictEqual(thinks.calls, world.school.population().length)
        assert.strictEqual(firstFoish(world).brain.denseNet.layers.at(-1).nbNeurons, 2)
    })

    it('hybrid: a fresh brain that sees nothing keeps the flock weights and steers straight ahead', () => {
        const world = newWorld('hybrid')
        const foish = firstFoish(world)
        foish.see = () => new Array(rayCount(world.params.foishFov, world.params.foishResolution)).fill(0)
        foish.thinkPhase = 0
        foish.think()

        assert.strictEqual(foish.separationWeight, 1.5)
        assert.strictEqual(foish.alignWeight, 1)
        assert.strictEqual(foish.cohesionWeight, 1)
        assert.strictEqual(foish.brainTurn, 0)
        assert.strictEqual(foish.brainSpeed, (foish.minSpeed + foish.maxSpeed) / 2)
    })

    it('hybrid: maps raw outputs to weight factors in (0, 2) and a turn within half the field of view', () => {
        const world = newWorld('hybrid')
        const foish = firstFoish(world)
        foish.see = () => []
        foish.brain = {evaluate: () => [0, 50, -50, 50, -50]}
        foish.thinkPhase = 0
        foish.think()

        assert.strictEqual(foish.separationWeight, 1.5)
        assert.ok(Math.abs(foish.alignWeight - 2) < 1e-9, `align ${foish.alignWeight}`)
        assert.ok(foish.cohesionWeight < 1e-9, `cohesion ${foish.cohesionWeight}`)
        assert.ok(Math.abs(foish.brainSpeed - foish.maxSpeed) < 1e-9)
        assert.ok(Math.abs(foish.brainTurn + foish.fov / 2 * Math.PI / 180) < 1e-9)
    })

    it('thinks once every foishThinkInterval ticks, and keeps steering with its last decision in between', () => {
        const world = newWorld('hybrid', {foishThinkInterval: 4})
        const foish = firstFoish(world)
        let evaluations = 0
        let steers = 0
        const evaluate = foish.brain.evaluate.bind(foish.brain)
        foish.brain.evaluate = (/** @type {any} */ input) => { evaluations++; return evaluate(input) }
        foish.steer = () => { steers++ }

        for (let tick = 0; tick < 12; tick++) {
            foish.think()
            foish.currentAge++
        }

        assert.strictEqual(evaluations, 3)
        assert.strictEqual(steers, 12)
    })

    for (const foishMode of ['flock', 'hybrid', 'brain']) {
        it(`${foishMode}: runs with finite weights and every foish inside the world`, () => {
            const world = newWorld(foishMode)
            for (let i = 0; i < 300; i++) world.step()

            for (const foish of /** @type {any[]} */ (world.school.population())) {
                assert.ok(Number.isFinite(foish.position.x) && Number.isFinite(foish.position.y))
                assert.ok(foish.position.x >= 0 && foish.position.x <= world.params.width)
                assert.ok(foish.position.y >= 0 && foish.position.y <= world.params.height)
            }
        })
    }
})

describe('Foish fitness', () => {
    it('is linear in score (age): twice as old, twice as likely to breed under roulette', () => {
        const foish = firstFoish(newWorld('hybrid'))
        foish.score = 100
        const f100 = foish.fitness()
        foish.score = 200

        assert.strictEqual(f100, 100)
        assert.strictEqual(foish.fitness(), 2 * f100)
    })
})
