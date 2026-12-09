// @ts-check
/**
 * Seeded pseudo-random number generation.
 *
 * Every random draw in the simulation must go through this module so that a run
 * is fully reproducible from its seed. `Math.random` is banned in sim code by lint.
 *
 * The generator is mulberry32: a 32-bit state, one multiply-xorshift round per draw.
 * It is fast, has a period of 2^32 and passes the usual statistical smoke tests,
 * which is plenty for a simulation (it is not cryptographic).
 */

/**
 * @typedef {object} Rng
 * @property {() => number} next uniform float in [0, 1)
 * @property {(min?: number, max?: number) => number} range uniform float in [min, max)
 * @property {(min: number, max: number) => number} int uniform integer in [min, max)
 * @property {(mean?: number, deviation?: number) => number} gaussian normal draw
 * @property {() => number} seed the seed this generator started from
 */

/**
 * Hash any integer into a well-mixed 32-bit seed, so that seeds 1, 2, 3 do not
 * start from similar states.
 * @param {number} seed
 * @returns {number}
 */
const mixSeed = (seed) => {
    let h = (seed | 0) ^ 0x9e3779b9
    h = Math.imul(h ^ (h >>> 16), 0x85ebca6b)
    h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35)
    return (h ^ (h >>> 16)) >>> 0
}

/**
 * Create an independent generator.
 * @param {number} seed any integer
 * @returns {Rng}
 */
export const createRng = (seed) => {
    const initialSeed = seed
    let state = mixSeed(seed)
    /** @type {number | null} second value of the last Box-Muller pair */
    let spareGaussian = null

    const next = () => {
        state = (state + 0x6d2b79f5) >>> 0
        let t = state
        t = Math.imul(t ^ (t >>> 15), t | 1)
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296
    }

    /**
     * Polar Box-Muller: draw a point uniformly in the unit disc, then map it to two
     * independent standard normal values. One is returned, the other kept for the next call.
     */
    const standardGaussian = () => {
        if (spareGaussian !== null) {
            const value = spareGaussian
            spareGaussian = null
            return value
        }

        let u = 0
        let v = 0
        let s = 0

        do {
            u = 2 * next() - 1
            v = 2 * next() - 1
            s = u * u + v * v
        } while (s >= 1 || s === 0)

        const factor = Math.sqrt(-2 * Math.log(s) / s)
        spareGaussian = v * factor
        return u * factor
    }

    return {
        next,
        range: (min = 0, max = 1) => min + next() * (max - min),
        int: (min, max) => min + Math.floor(next() * (max - min)),
        gaussian: (mean = 0, deviation = 1) => mean + standardGaussian() * deviation,
        seed: () => initialSeed,
    }
}

/** The shared generator used by the simulation. Reseeded by `setSeed`. */
let current = createRng(Date.now() & 0x7fffffff)

/**
 * Reseed the shared generator. Call once before building a world.
 * @param {number} seed
 */
export const setSeed = (seed) => {
    current = createRng(seed)
}

/** @returns {number} the seed of the shared generator */
export const getSeed = () => current.seed()

/**
 * Uniform float. `random()` is in [0, 1), `random(max)` in [0, max), `random(min, max)` in [min, max).
 * Mirrors p5's `random(min, max)` so ported code reads the same.
 * @param {number} [min]
 * @param {number} [max]
 * @returns {number}
 */
export const random = (min, max) => {
    if (min === undefined) return current.next()
    if (max === undefined) return current.next() * min
    return current.range(min, max)
}

/**
 * Normal draw with the given mean and standard deviation.
 * @param {number} [mean]
 * @param {number} [deviation]
 * @returns {number}
 */
export const randomGaussian = (mean = 0, deviation = 1) => current.gaussian(mean, deviation)
