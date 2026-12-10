import {Circle, Line} from '../quadtree/quadtree.js'
import Vec2 from '../core/vec2.js'
import {dist, map, radians} from '../core/math.js'

/**
 * Number of rays `see()` casts (and so the length of the sight array), counted with the same loop.
 * @param {number} fov field of view in degrees
 * @param {number} resolution rays per degree
 */
export const rayCount = (fov, resolution) => {
    const angleStepDegrees = 1 / resolution
    let count = 0

    for (let angle = -fov / 2; angle < fov / 2; angle += angleStepDegrees) {
        count++
    }

    return count
}

export const canSee = (self) => ({
    /**
     * Cast the rays and return, for each one, how close the first thing it hits is: 1 touching, 0 nothing in range.
     * @param {any} qtree
     * @param {string[]} [types] what the rays can hit; anything else is transparent
     * @param {any[]} [storedSight] reset, then filled with what the POV scene draws
     * @param {(string | null)[]} [hitTypes] reset, then filled with the type of what each ray hit (null for
     *   nothing). seeChannels uses it to sort one pass of rays into channels.
     * @returns {number[]}
     */
    see: (qtree, types = [], storedSight, hitTypes) => {
        if (Array.isArray(storedSight)) {
            storedSight.length = 0
        }

        if (Array.isArray(hitTypes)) {
            hitTypes.length = 0
        }

        const sight = []
        const debugRays = self.world && self.world.debug ? [] : null

        const angleStepDegrees = 1 / self.resolution
        const angleStep = radians(angleStepDegrees)

        const rayVectors = []
        const rayOffsets = []

        for (let angle = -self.fov / 2; angle < self.fov / 2; angle += angleStepDegrees) {
            const offset = radians(angle)

            rayOffsets.push(offset)
            rayVectors.push(Vec2.fromAngle(offset, 1))
        }

        const heading = self.velocity.heading()
        const angleDelta = angleStep / 2

        const points = qtree.query(
            new Circle(self.position.x, self.position.y, self.sightRadius),
            {exclude: [self.id], types}
        )

        const normalizeAngle = (angle) => {
            const doublePi = Math.PI * 2
            let normalized = angle

            while (normalized > Math.PI) {
                normalized -= doublePi
            }

            while (normalized <= -Math.PI) {
                normalized += doublePi
            }

            return normalized
        }

        const candidates = points
            .map((point) => {
                const dx = point.x - self.position.x
                const dy = point.y - self.position.y
                const relativeAngle = normalizeAngle(Math.atan2(dy, dx) - heading)
                const radius = point.shape && point.shape.r ? point.shape.r : 0
                const centerDistance = dist(self.position.x, self.position.y, point.x, point.y)

                return {point, relativeAngle, radius, centerDistance}
            })
            .sort((a, b) => a.relativeAngle - b.relativeAngle)

        const findStartIndex = (targetAngle) => {
            let low = 0
            let high = candidates.length

            while (low < high) {
                const mid = (low + high) >> 1

                if (candidates[mid].relativeAngle < targetAngle) {
                    low = mid + 1
                } else {
                    high = mid
                }
            }

            return low
        }

        for (let i = 0; i < rayVectors.length; i++) {
            const rayVector = rayVectors[i].copy().rotate(heading)
            const rayDirection = rayVector.copy().setMag(self.sightRadius)
            const rayLine = new Line(
                self.position,
                new Vec2(self.position.x + rayDirection.x, self.position.y + rayDirection.y)
            )
            let closest = self.sightRadius
            let closestPoint = null
            let intersectingColor = null
            let intersectingType = null
            let hasHit = false

            const rayAngle = rayOffsets[i]
            const minAngle = rayAngle - angleDelta
            const maxAngle = rayAngle + angleDelta
            const startIndex = findStartIndex(minAngle)

            for (let idx = startIndex; idx < candidates.length && candidates[idx].relativeAngle <= maxAngle; idx++) {
                const {point, radius, centerDistance} = candidates[idx]

                if (centerDistance - radius > self.sightRadius || centerDistance - radius >= closest) {
                    continue
                }

                for (const intersectingPoint of rayLine.intersectsShape(point.shape)) {
                    const d = dist(self.position.x, self.position.y, intersectingPoint.x, intersectingPoint.y)

                    if (d < closest) {
                        closest = d
                        closestPoint = intersectingPoint
                        intersectingColor = point.data.color
                        intersectingType = point.type
                        hasHit = true
                    }
                }
            }

            const distance = hasHit && closest <= self.sightRadius ? closest : self.sightRadius

            if (debugRays) {
                debugRays.push({angle: rayVector.heading(), distance, hit: closestPoint ? {x: closestPoint.x, y: closestPoint.y} : null})
            }

            /*
             * Input for the shark's Neural Net, for each ray the distance to the closest fish is a value from 0 to 1
             * The closest fishes will have a value closer to 1, furthest a value closer to 0
             */
            sight.push(map(distance, 0, self.sightRadius, 1, 0, true))

            if (Array.isArray(hitTypes)) {
                hitTypes.push(intersectingType)
            }

            if (Array.isArray(storedSight)) { // the results can be displayed in a POV Scene
                // -1 means no fish intersects that ray so nothing should be displayed in the POV scene
                const projectionAngle = rayVector.heading() - self.velocity.heading()

                if (projectionAngle <= Math.PI / 4 && projectionAngle >= -Math.PI / 4) {
                    storedSight.push({
                        'distance': hasHit ? (distance * Math.cos(rayVector.heading() - self.velocity.heading())) : -1,
                        'color': intersectingColor
                    })
                }
            }
        }

        if (debugRays) {
            self.debugDraw = {rays: debugRays, heading: heading, desiredHeading: null}
        }

        return sight
    },

    /**
     * The eye as a stack of channels, one per kind of thing, like the red/green/blue planes of an image: channel
     * c holds, for each ray, how close the nearest thing of kind `channels[c]` is. The brain gets them as the
     * depth of its conv input, so its first layer can weigh "prey at this angle" against "rival at this angle".
     *
     * - occlude false (x-ray): one full raycast per channel. Each channel sees the nearest thing of its kind
     *   even behind something else, so a shoak behind a foish is still seen.
     * - occlude true: one raycast that stops at the first thing hit, of any kind. Its distance goes in that
     *   thing's channel and the other channels read 0 for that ray, like a pixel that is one colour. Anything
     *   behind it is hidden: a foish can hide behind its school, a shoak can lose prey behind a rival. It is
     *   also one pass instead of one per channel.
     *
     * storedSight (POV scene) and the debug rays come from the first channel in x-ray mode, from the only
     * pass with occlusion.
     * @param {any} qtree
     * @param {string[]} channels quadtree types, one channel each, in the brain's channel order
     * @param {boolean} occlude
     * @param {any[]} [storedSight]
     * @returns {number[][]}
     */
    seeChannels: (qtree, channels, occlude, storedSight) => {
        if (!occlude) {
            // Last channel first: see() rewrites debugDraw, and the first channel is the one worth drawing.
            const result = []
            for (let c = channels.length - 1; c >= 0; c--) {
                result[c] = self.see(qtree, [channels[c]], c === 0 ? storedSight : undefined)
            }

            return result
        }

        /** @type {(string | null)[]} */
        const hitTypes = []
        const sight = self.see(qtree, channels, storedSight, hitTypes)

        return channels.map(type => sight.map((value, i) => hitTypes[i] === type ? value : 0))
    }
})
