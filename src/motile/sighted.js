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
     * The rays' angles for this agent's fov and resolution, built by the first see(). Declared here, with the
     * agent, rather than added by that first call: an object that grows a property later changes shape, and
     * the engine then optimizes every access to the agent less well (measured: about 10% slower ticks).
     * @type {{fov: number, resolution: number, rayOffsets: number[], rayVectors: Vec2[]} | null}
     */
    rayCache: null,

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

        // The rays' angles relative to the heading only depend on the field of view and the resolution, so they
        // are worked out once per agent (again only if either changes) instead of once per look.
        if (!self.rayCache || self.rayCache.fov !== self.fov || self.rayCache.resolution !== self.resolution) {
            const offsets = []
            const vectors = []

            for (let angle = -self.fov / 2; angle < self.fov / 2; angle += angleStepDegrees) {
                const offset = radians(angle)

                offsets.push(offset)
                vectors.push(Vec2.fromAngle(offset, 1))
            }

            self.rayCache = {fov: self.fov, resolution: self.resolution, rayOffsets: offsets, rayVectors: vectors}
        }

        /** @type {number[]} */
        const rayOffsets = self.rayCache.rayOffsets
        /** @type {Vec2[]} */
        const rayVectors = self.rayCache.rayVectors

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

        /**
         * Radius of the smallest circle around the point's centre that holds its whole shape: the circle's own
         * radius for a shoak, the farthest corner for a foish's triangle.
         * @param {any} point
         */
        const boundingRadius = (point) => {
            if (point.shape && point.shape.r) {
                return point.shape.r
            }

            let radius = 0
            for (const vertex of Array.isArray(point.shape) ? point.shape : []) {
                radius = Math.max(radius, dist(point.x, point.y, vertex.x, vertex.y))
            }

            return radius
        }

        const candidates = points.map((point) => {
            const dx = point.x - self.position.x
            const dy = point.y - self.position.y
            const relativeAngle = normalizeAngle(Math.atan2(dy, dx) - heading)
            const radius = boundingRadius(point)
            const centerDistance = dist(self.position.x, self.position.y, point.x, point.y)

            return {point, relativeAngle, radius, centerDistance}
        })

        /**
         * Which rays can hit which candidate. A disc of radius r whose centre is d away looks
         * 2 asin(r / d) wide (the two tangents from the eye), so any ray within asin(r / d) of its centre's
         * angle can cross it, and a close shoak covers many rays. When the eye is inside the disc, every ray
         * can. Rays closer than half a ray step are always tried too, as before: then a thing that falls
         * between two rays is still tested against the nearest one (the intersection test decides if it hits).
         *
         * The angles live on a circle, so a candidate near the back (relative angle close to +-180 degrees) can
         * reach rays on both sides of the seam: its angle is also tried shifted by +-360 degrees.
         * @type {{point: any, radius: number, centerDistance: number}[][]}
         */
        // Filled lazily: most rays have no candidate at all, and an empty array per ray per look was garbage.
        const raysCandidates = new Array(rayOffsets.length).fill(null)

        const firstRayFrom = (angle) => {
            let low = 0
            let high = rayOffsets.length

            while (low < high) {
                const mid = (low + high) >> 1

                if (rayOffsets[mid] < angle) {
                    low = mid + 1
                } else {
                    high = mid
                }
            }

            return low
        }

        for (const candidate of candidates) {
            const {relativeAngle, radius, centerDistance} = candidate
            const halfWidth = radius >= centerDistance ? Math.PI : Math.asin(radius / centerDistance)
            const reach = Math.max(halfWidth, angleDelta)

            for (const shift of [-2 * Math.PI, 0, 2 * Math.PI]) {
                const center = relativeAngle + shift

                for (let i = firstRayFrom(center - reach); i < rayOffsets.length && rayOffsets[i] <= center + reach; i++) {
                    // A disc so wide it reaches a ray from both sides of the seam is listed once.
                    const list = raysCandidates[i]

                    if (list === null) {
                        raysCandidates[i] = [candidate]
                    } else if (list[list.length - 1] !== candidate) {
                        list.push(candidate)
                    }
                }
            }
        }

        // A ray with no candidate sees nothing (0), so the geometry (rotated ray, segment, intersection tests) is
        // skipped for it, unless something draws the rays (POV scene, debug view) and needs the ray's angle.
        const drawing = Boolean(debugRays) || Array.isArray(storedSight)

        for (let i = 0; i < rayVectors.length; i++) {
            const rayCandidates = raysCandidates[i]

            if (rayCandidates === null && !drawing) {
                sight.push(0)

                if (Array.isArray(hitTypes)) {
                    hitTypes.push(null)
                }

                continue
            }

            const rayVector = rayVectors[i].copy().rotate(heading)
            let rayLine = null

            if (rayCandidates !== null) {
                const rayDirection = rayVector.copy().setMag(self.sightRadius)
                rayLine = new Line(
                    self.position,
                    new Vec2(self.position.x + rayDirection.x, self.position.y + rayDirection.y)
                )
            }

            let closest = self.sightRadius
            let closestPoint = null
            let intersectingColor = null
            let intersectingType = null
            let hasHit = false

            for (const {point, radius, centerDistance} of rayCandidates || []) {
                if (centerDistance - radius > self.sightRadius || centerDistance - radius >= closest) {
                    continue
                }

                for (const intersectingPoint of /** @type {Line} */ (rayLine).intersectsShape(point.shape)) {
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
