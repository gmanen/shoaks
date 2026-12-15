// @ts-check
/**
 * What the page needs to draw one frame, copied out of a World.
 *
 * The simulation runs in a Web Worker (src/sim/worker.js), and a worker shares no memory with the page: every
 * message is copied. Copying objects means walking them (the "structured clone"), and an agent object reaches
 * the whole world through `self.world`, so we copy only plain numbers instead. The bulk of it, one row per
 * agent, goes into typed arrays whose memory can be *transferred*: the worker hands the buffer over and the
 * page takes it as is, with no copy at all.
 *
 * Float64Array rather than Float32Array: positions are floored to whole pixels when drawn, and a float32
 * rounding of 99.99999 is 100, which would move a few agents by a pixel compared with drawing the world
 * directly. 10,000 agents are 560 kB per frame either way.
 *
 * Nothing here draws a random number or changes the world, so taking snapshots never changes a seeded run.
 */

/** Numbers per shoak in `shoaks`: x, y, radius, hue */
export const SHOAK_STRIDE = 4
/** Numbers per foish in `foishes`: hue, then the three corners of its triangle (x, y each) */
export const FOISH_STRIDE = 7

/**
 * @typedef {object} PovView one agent's eyes, for the first-person view
 * @property {number} sightRadius
 * @property {{distance: number, color: number}[]} sight one entry per ray, distance -1 when it hits nothing
 */

/**
 * @typedef {object} QuadtreeView a quadtree reduced to its rectangles and leaf counts, for debug drawing
 * @property {{x: number, y: number, w: number, h: number}} boundary centre and half sizes
 * @property {QuadtreeView[]} regions empty for a leaf
 * @property {number} count points in a leaf
 */

/**
 * @typedef {object} Snapshot
 * @property {number} tick
 * @property {Float64Array} shoaks SHOAK_STRIDE numbers per living shoak, in population order
 * @property {Float64Array} foishes FOISH_STRIDE numbers per living foish, in population order
 * @property {{cohort: number, alive: number, currentBest: number, allTimeBest: number, corpses: number}} stats
 * @property {{position: {x: number, y: number}, radius: number}[]} highlights the best living shoak and foish
 * @property {{shoak: PovView | null, foish: PovView | null} | null} pov null unless asked for
 * @property {{shoaks: object[], quadtree: QuadtreeView} | null} debug rays and quadtree, only in debug mode
 */

/**
 * @param {any} agent
 * @returns {PovView}
 */
const povView = agent => ({
    sightRadius: agent.sightRadius,
    sight: agent.sight.map((/** @type {any} */ ray) => ({distance: ray.distance, color: ray.color})),
})

/**
 * @param {any} qtree
 * @returns {QuadtreeView}
 */
export const quadtreeView = qtree => {
    const {x, y, w, h} = qtree.boundary
    return {
        boundary: {x, y, w, h},
        regions: qtree.isSubdivided() ? qtree.regions.map(quadtreeView) : [],
        count: qtree.isSubdivided() ? 0 : qtree.count(),
    }
}

/**
 * @param {import('./world.js').default} world
 * @param {{pov?: boolean}} [options] pov: include the two first-person views
 * @returns {Snapshot}
 */
export const takeSnapshot = (world, {pov = false} = {}) => {
    const shoakList = world.frenzy.population()
    const foishList = world.school.population()

    const shoaks = new Float64Array(shoakList.length * SHOAK_STRIDE)
    for (let i = 0; i < shoakList.length; i++) {
        const shoak = /** @type {any} */ (shoakList[i])
        const at = i * SHOAK_STRIDE
        shoaks[at] = shoak.position.x
        shoaks[at + 1] = shoak.position.y
        shoaks[at + 2] = shoak.radius
        shoaks[at + 3] = shoak.color
    }

    const foishes = new Float64Array(foishList.length * FOISH_STRIDE)
    for (let i = 0; i < foishList.length; i++) {
        const foish = /** @type {any} */ (foishList[i])
        const at = i * FOISH_STRIDE
        foishes[at] = foish.color
        for (let corner = 0; corner < 3; corner++) {
            foishes[at + 1 + corner * 2] = foish.shape[corner].x
            foishes[at + 2 + corner * 2] = foish.shape[corner].y
        }
    }

    const shoakBest = /** @type {any} */ (world.frenzy.aliveBest)
    const foishBest = /** @type {any} */ (world.school.aliveBest)

    return {
        tick: world.tick,
        shoaks,
        foishes,
        stats: {
            cohort: world.cohort('shoak'),
            alive: shoakList.length,
            currentBest: shoakBest ? shoakBest.score : 0,
            allTimeBest: world.frenzy.allTimeBest,
            corpses: world.frenzy.graveyard.corpses.length,
        },
        highlights: [shoakBest, foishBest].filter(Boolean).map(best => ({
            position: {x: best.position.x, y: best.position.y},
            radius: best.radius,
        })),
        pov: pov ? {
            shoak: shoakBest ? povView(shoakBest) : null,
            foish: foishBest ? povView(foishBest) : null,
        } : null,
        debug: world.debug ? {
            shoaks: shoakList.map((/** @type {any} */ shoak) => ({
                position: {x: shoak.position.x, y: shoak.position.y},
                sightRadius: shoak.sightRadius,
                debugDraw: shoak.debugDraw,
            })),
            quadtree: quadtreeView(world.qtree),
        } : null,
    }
}

/**
 * The stats chart's data: the best living shoak's recent brain outputs, or those of a dead one by rank.
 * @param {import('./world.js').default} world
 * @param {'aliveBest' | number} which
 * @returns {{data: object[], title: string} | null}
 */
export const chartData = (world, which) => {
    const best = /** @type {any} */ (world.frenzy.aliveBest)

    if (which === 'aliveBest') {
        return best ? {data: best.neuralNetResults, title: 'Best alive shoak (fitness: ' + best.fitness().toFixed(2) + ')'} : null
    }

    const corpses = [...world.frenzy.graveyard.corpses].sort((a, b) => b.fitness() - a.fitness())
    if (!corpses.length) return null

    const rank = Math.min(which, corpses.length - 1)
    return {
        data: corpses[rank].neuralNetResults,
        title: 'Dead shoak ' + (rank + 1) + ' / ' + corpses.length + ' (fitness: ' + corpses[rank].fitness().toFixed(2) + ')',
    }
}
