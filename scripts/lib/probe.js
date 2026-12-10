// @ts-check
/**
 * Search probe: how well do evolved shoaks find prey they cannot see?
 *
 * In a full run, blind spells are mixed with everything else (how many foishes are left, how crowded the
 * world is), so their stats are noisy. The probe isolates the question. Each brain gets its own small world
 * with one shoak and a few foishes, the shoak is placed where no foish is within its sight radius, and we count
 * the ticks until a ray first hits a foish. The shoak lives by the normal rules, so a brain that circles in
 * place starves (about 190 ticks for a newborn) and counts as "not found".
 */
import World from '../../src/sim/world.js'
import {random} from '../../src/core/random.js'

/**
 * @typedef {object} ProbeResult
 * @property {number} trials
 * @property {number} foundShare share of trials in which the shoak saw a foish before dying or `maxTicks`
 * @property {number} meanTicksToFind mean ticks until first sighting, over found trials only
 * @property {number} meanTicksSearched mean ticks until sighting, death or `maxTicks`, whichever came first
 */

/**
 * @param {any[]} brains evolved brains, cloned before use (the originals are untouched)
 * @param {import('../../src/sim/params.js').Params} params the run's params; frenzy and school size are overridden
 * @param {{seed: number, trials?: number, foishes?: number, maxTicks?: number}} options
 * @returns {ProbeResult}
 */
export const searchProbe = (brains, params, {seed, trials = 3, foishes = 3, maxTicks = 1000}) => {
    let found = 0
    let foundTicks = 0
    let searchedTicks = 0
    let total = 0

    for (let b = 0; b < brains.length; b++) {
        for (let trial = 0; trial < trials; trial++) {
            // One seed per (brain, trial), so every configuration sees the same sequence of start layouts.
            const world = new World({...params, frenzySize: 1, schoolSize: foishes}, {seed: seed * 100000 + trial * 1000 + b})
            const shoak = world.frenzy.population()[0]
            shoak.brain = brains[b].clone()

            // Somewhere with no foish within sight radius (plus a margin), whatever the heading.
            const margin = shoak.sightRadius + 50
            for (let attempt = 0; attempt < 100; attempt++) {
                shoak.position.x = random(params.width)
                shoak.position.y = random(params.height)
                const clear = world.school.population().every(
                    (/** @type {any} */ f) => Math.hypot(f.position.x - shoak.position.x, f.position.y - shoak.position.y) > margin
                )
                if (clear) break
            }
            world.qtree.move(shoak.id, shoak.position.x, shoak.position.y, shoak.generateShape(shoak), {position: shoak.position.copy()})

            let ticks = 0
            let sawPrey = false

            while (ticks < maxTicks) {
                world.step()
                ticks++

                if (world.frenzy.population()[0] !== shoak) break // starved (a fresh shoak took its slot)
                if (shoak.blindTicks === 0) {
                    sawPrey = true
                    break
                }
            }

            total++
            searchedTicks += ticks
            if (sawPrey) {
                found++
                foundTicks += ticks
            }
        }
    }

    return {
        trials: total,
        foundShare: total ? found / total : NaN,
        meanTicksToFind: found ? foundTicks / found : NaN,
        meanTicksSearched: total ? searchedTicks / total : NaN,
    }
}
