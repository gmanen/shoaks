/**
 * p5 drawing for the simulation, from snapshots of the world (src/sim/snapshot.js) made by the simulation worker.
 * Everything here receives the p5 instance (`sketch`) explicitly, or a draw context that holds it: no globals.
 *
 * Two things keep a frame cheap:
 * - Colours are built once and cached. Building a p5 colour means converting HSB to RGB and allocating an
 *   object; doing it per agent per frame was most of the cost of drawing.
 * - Agents are drawn grouped by colour, so fill/stroke change once per colour instead of once per agent,
 *   and all foishes of one colour go into a single TRIANGLES shape (one path) instead of one shape each.
 *   The price: agents of different colours that overlap may stack in a different order than before.
 */
import {map} from '../core/math.js'
import {hsbColor} from './color.js'
import {SHOAK_STRIDE, FOISH_STRIDE} from '../sim/snapshot.js'

/**
 * Per-canvas drawing state. The colour cache lives here (one per p5 instance) rather than at module level,
 * because a p5 colour belongs to the instance that made it.
 *
 * @param {any} sketch the p5 instance
 */
export const createDrawContext = sketch => ({sketch, colors: new Map()})

/**
 * A cached p5 colour. Hues and brightnesses are whole numbers here (hues are integer degrees, POV
 * brightness is floored), so the cache holds at most a few thousand entries.
 */
const cachedColor = (ctx, hue, saturation, brightness) => {
    const key = hue * 1e6 + saturation * 1e3 + brightness
    let color = ctx.colors.get(key)

    if (color === undefined) {
        color = hsbColor(ctx.sketch, hue, saturation, brightness)
        ctx.colors.set(key, color)
    }

    return color
}

/**
 * Buckets agents by their hue, keeping each bucket in population order. Agents come as rows of a snapshot
 * array (src/sim/snapshot.js), `stride` numbers each with the hue at `hueOffset`; a bucket holds row starts.
 * @param {Float64Array} rows
 * @param {number} stride
 * @param {number} hueOffset
 * @returns {Map<number, number[]>}
 */
const groupByColor = (rows, stride, hueOffset) => {
    const groups = new Map()

    for (let at = 0; at < rows.length; at += stride) {
        const hue = rows[at + hueOffset]
        const group = groups.get(hue)

        if (group) group.push(at)
        else groups.set(hue, [at])
    }

    return groups
}

/** @param {Float64Array} shoaks SHOAK_STRIDE numbers per shoak: x, y, radius, hue */
export const drawShoaks = (ctx, shoaks) => {
    const {sketch} = ctx

    // An earlier version computed an opacity of 50-255 from the shoak's score, but passed it as a CSS alpha
    // (0-1), so it was always clamped to fully opaque. They stay opaque so the picture doesn't change.
    for (const [hue, group] of groupByColor(shoaks, SHOAK_STRIDE, 3)) {
        const color = cachedColor(ctx, hue, 100, 80)
        sketch.stroke(color)
        sketch.fill(color)

        for (const at of group) {
            sketch.circle(Math.floor(shoaks[at]), Math.floor(shoaks[at + 1]), shoaks[at + 2] * 2)
        }
    }
}

/** @param {Float64Array} foishes FOISH_STRIDE numbers per foish: hue, then x, y of each triangle corner */
export const drawFoishes = (ctx, foishes) => {
    const {sketch} = ctx

    sketch.strokeWeight(1)

    for (const [hue, group] of groupByColor(foishes, FOISH_STRIDE, 0)) {
        const color = cachedColor(ctx, hue, 100, 80)
        sketch.stroke(color)
        sketch.fill(color)

        // In TRIANGLES mode every three vertices make a separate triangle, so one shape holds the whole group
        sketch.beginShape(sketch.TRIANGLES)

        for (const at of group) {
            for (let corner = 0; corner < 3; corner++) {
                sketch.vertex(foishes[at + 1 + corner * 2], foishes[at + 2 + corner * 2])
            }
        }

        sketch.endShape(sketch.CLOSE)
    }
}

/**
 * First-person view: one vertical bar per ray that hit something. Closer hits are taller (height falls
 * linearly with distance) and brighter (brightness falls with distance squared, a cheap stand-in for light
 * fading with distance). The distance is already projected onto the view direction by `see()`, which avoids
 * the fisheye bulge you get from raw ray lengths.
 */
export const drawPov = (ctx, best, width, height) => {
    const {sketch} = ctx
    const maxDist = best.sightRadius
    const maxDistSquared = maxDist * maxDist
    const w = width / best.sight.length

    sketch.noStroke()
    sketch.rectMode(sketch.CENTER)

    for (let i = 0; i < best.sight.length; i++) {
        const {distance, color: hue} = best.sight[i]

        if (distance >= 0) {
            const light = Math.floor(map(distance * distance, 0, maxDistSquared, 80, 20, true))
            const h = map(distance, 0, maxDist, height, 0, true)

            sketch.fill(cachedColor(ctx, hue, 100, light))
            sketch.rect(i * w + w / 2, height / 2, w + 1, h)
        }
    }
}

/** Rays, hits, current heading (blue) and desired heading (red) recorded by `see()`/`think()` in debug mode. */
export const drawDebug = (sketch, motile) => {
    const debug = motile.debugDraw
    if (!debug) return

    const {x, y} = motile.position

    for (const ray of debug.rays) {
        sketch.stroke(255, 255, 255, 20)
        sketch.strokeWeight(5)
        sketch.line(x, y, x + Math.cos(ray.angle) * ray.distance, y + Math.sin(ray.angle) * ray.distance)

        if (ray.hit) {
            sketch.strokeWeight(1)
            sketch.stroke(255, 0, 0)
            sketch.fill(255, 0, 0)
            sketch.circle(ray.hit.x, ray.hit.y, 2)
        }
    }

    sketch.noFill()
    sketch.strokeWeight(1)
    sketch.stroke(255)
    sketch.circle(x, y, motile.sightRadius * 2)

    sketch.strokeWeight(2)
    sketch.stroke(0, 0, 255)
    sketch.line(x, y, x + Math.cos(debug.heading) * 100, y + Math.sin(debug.heading) * 100)

    if (debug.desiredHeading !== null) {
        sketch.stroke(255, 0, 0)
        sketch.line(x, y, x + Math.cos(debug.desiredHeading) * 100, y + Math.sin(debug.desiredHeading) * 100)
    }
}

/** @param {import('../sim/snapshot.js').QuadtreeView} qtree */
export const drawQuadtree = (sketch, qtree) => {
    sketch.stroke(255)
    sketch.strokeWeight(1)
    sketch.noFill()
    sketch.rectMode(sketch.CENTER)
    sketch.rect(qtree.boundary.x, qtree.boundary.y, qtree.boundary.w * 2, qtree.boundary.h * 2)

    if (qtree.regions.length) {
        for (const region of qtree.regions) {
            drawQuadtree(sketch, region)
        }
    } else {
        sketch.text(qtree.count, qtree.boundary.x, qtree.boundary.y)
    }
}

export const drawHighlight = (sketch, motile) => {
    sketch.stroke(255)
    sketch.strokeWeight(2)
    sketch.noFill()
    sketch.circle(motile.position.x, motile.position.y, motile.radius * 2 + 1)
}
