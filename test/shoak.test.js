// @ts-check
import assert from 'node:assert'
import { describe, it } from 'node:test'
import World from '../src/sim/world.js'
import {rayCount} from '../src/motile/sighted.js'
import {extraInputCount, smellInputs} from '../src/motile/shoak.js'
import {resolveParams} from '../src/sim/params.js'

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

/**
 * A one-shoak world with options, and a spy on the brain's extra inputs.
 * @param {Record<string, unknown>} params
 */
const spiedShoak = (params) => {
    const world = new World({frenzySize: 1, schoolSize: 1, ...params}, {seed: 3})
    const shoak = /** @type {any} */ (world.frenzy.population()[0])
    /** @type {number[][]} */
    const extras = []
    const evaluate = shoak.brain.evaluate.bind(shoak.brain)
    shoak.brain.evaluate = (/** @type {number[]} */ sight, /** @type {number[]} */ more) => {
        extras.push([...more])
        return evaluate(sight, more)
    }
    return {world, shoak, extras}
}

describe('Shoak memory', () => {
    it('sizes the dense net for hunger, memory and smell inputs', () => {
        assert.strictEqual(extraInputCount(resolveParams({})), 1)
        assert.strictEqual(extraInputCount(resolveParams({shoakMemory: true})), 4)
        assert.strictEqual(extraInputCount(resolveParams({shoakSmell: true})), 3)
        assert.strictEqual(extraInputCount(resolveParams({shoakMemory: true, shoakSmell: true})), 6)

        const {shoak} = spiedShoak({shoakMemory: true, shoakSmell: true})
        assert.strictEqual(shoak.brain.additionalInputs, 6)
        assert.strictEqual(shoak.cloneSelf(2).brain.additionalInputs, 6)
    })

    it('starts memory and smell weights at a scale that can move the output, and leaves the rest alone', () => {
        /** @param {Record<string, unknown>} params RMS of the first dense layer's weights, per input slot */
        const rmsBySlot = (params) => {
            const {shoak} = spiedShoak(params)
            const neurons = shoak.brain.denseNet.layers[0].weights.map((/** @type {any} */ v) => v.data[0][0])
            const conv = shoak.brain.flattenedConvSize
            const rms = (/** @type {number} */ from, /** @type {number} */ to) => {
                let sum = 0
                let n = 0
                for (const w of neurons) for (let i = from; i < to; i++) { sum += w[i] * w[i]; n++ }
                return Math.sqrt(sum / n)
            }
            return {conv: rms(0, conv), extras: rms(conv + 1, neurons[0].length), fanIn: neurons[0].length}
        }

        const {conv, extras, fanIn} = rmsBySlot({shoakMemory: true, shoakSmell: true})
        // Conv features keep He init, sd sqrt(2 / fanIn); the 5 new inputs get about sqrt(2 / 3) or sqrt(2 / 2).
        assert.ok(Math.abs(conv / Math.sqrt(2 / fanIn) - 1) < 0.1, `conv rms ${conv}`)
        assert.ok(extras > 0.5 && extras < 1.5, `extras rms ${extras}`)
    })

    it('feeds back last tick\'s outputs and a blind timer that rises from 0 towards 1', () => {
        const {shoak, extras} = spiedShoak({shoakMemory: true, shoakMemoryTicks: 10})
        const rays = rayCount(shoak.fov, shoak.resolution)
        const blind = new Array(rays).fill(0)
        // A fake brain with fixed outputs, so the fed-back values are known.
        shoak.brain.evaluate = (/** @type {number[]} */ sight, /** @type {number[]} */ more) => {
            extras.push([...more])
            return [0.5, -0.25]
        }

        shoak.see = () => new Array(rays).fill(0.5)
        shoak.think()
        shoak.see = () => blind
        shoak.think()
        shoak.think()

        // Tick 1: nothing to remember yet, and it sees prey so the timer is 0.
        assert.deepStrictEqual(extras[0].slice(1), [0, 0, 0])
        // Tick 2: last outputs squashed by tanh; blind for 1 tick.
        assert.deepStrictEqual(extras[1].slice(1), [Math.tanh(0.5), Math.tanh(-0.25), 1 - Math.exp(-1 / 10)])
        assert.strictEqual(extras[2][3], 1 - Math.exp(-2 / 10))
    })

    it('times blind stretches that end with a foish in sight', () => {
        const {shoak} = spiedShoak({})
        const rays = rayCount(shoak.fov, shoak.resolution)
        const sights = [...new Array(12).fill(0), 1, 1, 0, 1, ...new Array(3).fill(0)].map(v => new Array(rays).fill(v * 0.5))

        for (const sight of sights) {
            shoak.see = () => sight
            shoak.think()
        }

        // The 12-tick stretch counts as lost sight; the 1-tick flicker does not. The last one is still running.
        assert.strictEqual(shoak.reacquisitions, 1)
        assert.strictEqual(shoak.reacquireTicks, 12)
        assert.strictEqual(shoak.blindTotal, 16)
        assert.strictEqual(shoak.blindTicks, 3)
    })

    it('records blind stats in the shoak cohorts only', () => {
        const world = new World({frenzySize: 5}, {seed: 1})
        for (let i = 0; i < 1500; i++) world.step()
        const shoaks = world.history.filter(g => g.species === 'shoak')
        const foishes = world.history.filter(g => g.species === 'foish')

        assert.ok(shoaks.length > 0)
        for (const cohort of shoaks) {
            assert.ok(cohort.blindShare !== undefined && cohort.blindShare >= 0 && cohort.blindShare <= 1)
            assert.ok(cohort.reacquireRate !== undefined && !(cohort.reacquireRate < 0 || cohort.reacquireRate > 1))
            assert.ok(cohort.meanBlindTurnSD !== undefined && cohort.meanBlindTurnSD >= 0)
        }
        assert.ok(foishes.every(cohort => cohort.blindShare === undefined))
    })
})

describe('Shoak smell', () => {
    it('reads the scent at two nostrils, left and right of the heading', () => {
        const {world, shoak, extras} = spiedShoak({shoakSmell: true, shoakNostrilAngle: 45, shoakNostrilDistance: 50})
        const scent = /** @type {any} */ (world.scent)
        const sampled = /** @type {number[][]} */ ([])
        scent.sample = (/** @type {number} */ x, /** @type {number} */ y) => { sampled.push([x, y]); return x > shoak.position.x ? 5 : 0 }
        shoak.position.x = 600
        shoak.position.y = 300
        shoak.velocity.x = 0
        shoak.velocity.y = -4 // heading up the screen: -y

        shoak.think()

        const d = 50 * Math.SQRT1_2
        assert.ok(Math.abs(sampled[0][0] - (600 - d)) < 1e-9 && Math.abs(sampled[0][1] - (300 - d)) < 1e-9)
        assert.ok(Math.abs(sampled[1][0] - (600 + d)) < 1e-9 && Math.abs(sampled[1][1] - (300 - d)) < 1e-9)
        assert.deepStrictEqual(extras[0].slice(1), smellInputs(0, 5))
    })

    it('gives the brain the scent strength and the left/right contrast', () => {
        assert.deepStrictEqual(smellInputs(0, 0), [0, 0])
        assert.deepStrictEqual(smellInputs(5, 5), [0.5, 0])
        // Contrast is scale-free: the same 3-to-1 ratio reads the same, faint or strong.
        assert.ok(Math.abs(smellInputs(0.1, 0.3)[1] - smellInputs(10, 30)[1]) < 1e-12)
        assert.strictEqual(smellInputs(10, 30)[1], 0.5)
        assert.strictEqual(smellInputs(30, 10)[1], -0.5)
    })

    it('adds no grid when smell is off', () => {
        assert.strictEqual(new World({frenzySize: 1}, {seed: 1}).scent, null)
    })
})

describe('Shoak think interval', () => {
    it('looks and runs its brain once every shoakThinkInterval ticks, spread over the ticks by id', () => {
        const world = new World({frenzySize: 6, schoolSize: 2, shoakThinkInterval: 3}, {seed: 3})
        /** @type {Map<any, number[]>} */
        const thinkTicks = new Map()

        for (const shoak of world.frenzy.population()) {
            const evaluate = shoak.brain.evaluate.bind(shoak.brain)
            thinkTicks.set(shoak, [])
            shoak.brain.evaluate = (/** @type {any[]} */ ...args) => {
                /** @type {number[]} */ (thinkTicks.get(shoak)).push(world.tick)
                return evaluate(...args)
            }
        }

        for (let i = 0; i < 12; i++) world.step()

        const phases = new Set()
        for (const ticks of thinkTicks.values()) {
            assert.strictEqual(ticks.length, 4, `thought at ${ticks}`)
            assert.deepStrictEqual(ticks.slice(1).map((t, i) => t - ticks[i]), [3, 3, 3])
            phases.add(ticks[0] % 3)
        }
        assert.strictEqual(phases.size, 3, 'not every shoak thinks on the same tick')
    })

    it('keeps steering with its last decision between thinks', () => {
        const world = new World({frenzySize: 1, schoolSize: 1, shoakThinkInterval: 4}, {seed: 3})
        const shoak = world.frenzy.population()[0]
        let calls = 0
        shoak.decide = () => {
            calls++
            shoak.brainSpeed = 5
            shoak.brainTurn = 0.1
        }
        shoak.currentAge = -shoak.thinkPhase // think on the first call

        const turns = []
        for (let i = 0; i < 4; i++) {
            const before = shoak.velocity.heading()
            shoak.think()
            shoak.update()
            shoak.currentAge++
            turns.push(shoak.velocity.heading() - before)
        }

        assert.strictEqual(calls, 1)
        // Steering is a force on a heavy body, so the heading does not jump by the full 0.1 rad, but it keeps
        // turning the same way every tick from the one decision (going straight would read 0).
        for (const turn of turns) assert.ok(turn > 0.005, `turns ${turns}`)
    })
})
