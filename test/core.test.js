import assert from 'node:assert'
import {describe, it} from 'node:test'
import {createRng, setSeed, random, randomGaussian} from '../src/core/random.js'
import Vec2 from '../src/core/vec2.js'
import {map, constrain, dist, radians} from '../src/core/math.js'

describe('Seeded RNG', () => {
    it('produces the same sequence for the same seed', () => {
        const a = createRng(42)
        const b = createRng(42)
        for (let i = 0; i < 1000; i++) {
            assert.strictEqual(a.next(), b.next())
        }
    })

    it('produces different sequences for different seeds', () => {
        const a = createRng(1)
        const b = createRng(2)
        const same = Array.from({length: 100}, () => a.next() === b.next()).filter(Boolean).length
        assert.ok(same < 5)
    })

    it('stays in [0, 1) with a mean close to 0.5', () => {
        const rng = createRng(7)
        let sum = 0
        for (let i = 0; i < 100000; i++) {
            const value = rng.next()
            assert.ok(value >= 0 && value < 1)
            sum += value
        }
        assert.ok(Math.abs(sum / 100000 - 0.5) < 0.01)
    })

    it('draws gaussians with the requested mean and deviation', () => {
        const rng = createRng(3)
        const n = 100000
        const draws = Array.from({length: n}, () => rng.gaussian(2, 3))
        const mean = draws.reduce((a, b) => a + b, 0) / n
        const variance = draws.reduce((a, b) => a + (b - mean) ** 2, 0) / n
        assert.ok(Math.abs(mean - 2) < 0.05, `mean ${mean}`)
        assert.ok(Math.abs(Math.sqrt(variance) - 3) < 0.05, `sd ${Math.sqrt(variance)}`)
    })

    it('mirrors p5 random(min, max) argument forms', () => {
        setSeed(5)
        for (let i = 0; i < 1000; i++) {
            const unit = random()
            const upTo = random(10)
            const between = random(-30, 31)
            assert.ok(unit >= 0 && unit < 1)
            assert.ok(upTo >= 0 && upTo < 10)
            assert.ok(between >= -30 && between < 31)
        }
    })

    it('makes the shared generator reproducible through setSeed', () => {
        setSeed(9)
        const first = [random(), randomGaussian(), random(3, 4)]
        setSeed(9)
        assert.deepStrictEqual([random(), randomGaussian(), random(3, 4)], first)
    })

    it('returns integers in [min, max) from int()', () => {
        const rng = createRng(11)
        const seen = new Set()
        for (let i = 0; i < 1000; i++) seen.add(rng.int(2, 5))
        assert.deepStrictEqual([...seen].sort(), [2, 3, 4])
    })
})

describe('Vec2', () => {
    const close = (actual, expected) => assert.ok(Math.abs(actual - expected) < 1e-9, `${actual} != ${expected}`)

    it('adds, subtracts, scales', () => {
        const v = new Vec2(1, 2).add(new Vec2(3, 4)).sub(new Vec2(1, 1)).mult(2).div(4)
        assert.deepStrictEqual([v.x, v.y], [1.5, 2.5])
    })

    it('builds from an angle and reports its heading', () => {
        const v = Vec2.fromAngle(Math.PI / 3, 2)
        close(v.mag(), 2)
        close(v.heading(), Math.PI / 3)
    })

    it('limits and sets magnitude, leaving a zero vector at zero', () => {
        close(new Vec2(30, 40).limit(5).mag(), 5)
        close(new Vec2(3, 4).limit(10).mag(), 5)
        close(new Vec2(3, 4).setMag(1).mag(), 1)
        assert.deepStrictEqual(new Vec2().setMag(3), new Vec2(0, 0))
    })

    it('rotates keeping the length', () => {
        const v = new Vec2(1, 0).rotate(Math.PI / 2)
        close(v.x, 0)
        close(v.y, 1)
    })

    it('measures the unsigned angle between vectors', () => {
        close(new Vec2(1, 0).angleBetween(new Vec2(0, 1)), Math.PI / 2)
        close(new Vec2(1, 0).angleBetween(new Vec2(0, -1)), Math.PI / 2)
        close(new Vec2(1, 0).angleBetween(new Vec2(-1, 0)), Math.PI)
        assert.strictEqual(new Vec2().angleBetween(new Vec2(1, 0)), 0)
    })

    it('returns new vectors from static helpers', () => {
        const a = new Vec2(5, 5)
        const b = new Vec2(1, 2)
        const diff = Vec2.sub(a, b)
        assert.deepStrictEqual([diff.x, diff.y, a.x, a.y], [4, 3, 5, 5])
        const half = Vec2.div(a, 2)
        assert.deepStrictEqual([half.x, half.y], [2.5, 2.5])
    })

    it('draws random unit vectors from the seeded generator', () => {
        setSeed(1)
        const first = Vec2.random2D()
        setSeed(1)
        assert.deepStrictEqual(Vec2.random2D(), first)
        close(first.mag(), 1)
    })
})

describe('Math helpers', () => {
    it('maps ranges, optionally clamped, including reversed ranges', () => {
        assert.strictEqual(map(5, 0, 10, 0, 100), 50)
        assert.strictEqual(map(20, 0, 10, 0, 100), 200)
        assert.strictEqual(map(20, 0, 10, 0, 100, true), 100)
        assert.strictEqual(map(20, 0, 10, 1, 0, true), 0)
        assert.strictEqual(map(-5, 0, 10, 1, 0, true), 1)
    })

    it('constrains, measures distance, converts degrees', () => {
        assert.strictEqual(constrain(5, 0, 3), 3)
        assert.strictEqual(constrain(-1, 0, 3), 0)
        assert.strictEqual(dist(0, 0, 3, 4), 5)
        assert.strictEqual(radians(180), Math.PI)
    })
})
