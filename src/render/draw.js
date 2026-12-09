/**
 * p5 drawing for the simulation. Reads the world, never changes it.
 * Everything here receives the p5 instance (`sketch`) explicitly: no globals.
 */
import {map} from '../core/math.js'

export const drawShoak = (sketch, shoak, world) => {
    const best = world.frenzy.aliveBest
    const opacity = map(null === best || 0 === best.score ? 1 : shoak.score / best.score, 0, 1, 50, 255, true)
    const shoakColor = sketch.color('hsba(' + shoak.color + ', 100%, 80%, ' + opacity + ')')

    sketch.stroke(shoakColor)
    sketch.fill(shoakColor)
    sketch.circle(Math.floor(shoak.position.x), Math.floor(shoak.position.y), shoak.radius * 2)
}

export const drawFoish = (sketch, foish) => {
    const foishColor = sketch.color('hsba(' + foish.color + ', 100%, 80%, 1)')

    sketch.strokeWeight(1)
    sketch.stroke(foishColor)
    sketch.fill(foishColor)
    sketch.beginShape(sketch.TRIANGLES)

    for (const point of foish.shape) {
        sketch.vertex(point.x, point.y)
    }

    sketch.endShape(sketch.CLOSE)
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

export const drawQuadtree = (sketch, qtree) => {
    sketch.stroke(255)
    sketch.strokeWeight(1)
    sketch.noFill()
    sketch.rectMode(sketch.CENTER)
    sketch.rect(qtree.boundary.x, qtree.boundary.y, qtree.boundary.w * 2, qtree.boundary.h * 2)

    if (qtree.isSubdivided()) {
        for (const region of qtree.regions) {
            drawQuadtree(sketch, region)
        }
    } else {
        sketch.text(qtree.count(), qtree.boundary.x, qtree.boundary.y)
    }
}

export const drawHighlight = (sketch, motile) => {
    sketch.stroke(255)
    sketch.strokeWeight(2)
    sketch.noFill()
    sketch.circle(motile.position.x, motile.position.y, motile.radius * 2 + 1)
}
