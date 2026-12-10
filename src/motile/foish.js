import {motileBehaviors} from './motile.js'
import {canSee, rayCount} from './sighted.js'
import Brain from './brain.js'
import {Circle} from '../quadtree/quadtree.js'
import Vec2 from '../core/vec2.js'
import {random} from '../core/random.js'
import {dist, map, radians} from '../core/math.js'

/** Flock force weights when no brain tunes them (flock mode, and a hybrid brain's neutral output) */
const BASE_WEIGHTS = {separation: 1.5, align: 1, cohesion: 1}

/** Brain outputs per mode: the three flock weights plus a steer (speed, turn), or just the steer */
const BRAIN_OUTPUTS = {hybrid: 5, brain: 2}

const sigmoid = x => 1 / (1 + Math.exp(-x))

/**
 * A fresh random brain shaped for `params.foishMode`, or null in flock mode, where nothing would ever read it.
 *
 * hybrid and brain: the eye has two channels, the distance to the nearest shoak and to the nearest foish along
 * each ray, stacked as the depth of the conv input, so the first conv layer can weigh "danger here" against
 * "friend here" at each angle. rayCount(foishFov, foishResolution) rays per channel; the net's size comes from
 * foishConvLayers, foishConvKernels and foishHiddenNeurons.
 * @param {import('../sim/params.js').Params} params
 * @returns {Brain | null}
 */
const newFoishBrain = params => {
    if (params.foishMode === 'flock') return null

    const brain = new Brain(rayCount(params.foishFov, params.foishResolution), 0, BRAIN_OUTPUTS[params.foishMode], 2, {
        convLayers: params.foishConvLayers,
        convKernels: params.foishConvKernels,
        hiddenNeurons: params.foishHiddenNeurons,
    })

    brain.randomize()

    return brain
}

const generatePoly = self => {
    const poly = []
    const head = Vec2.fromAngle(self.velocity.heading(), self.radius)

    poly.push({x: self.position.x + head.x, y: self.position.y + head.y})
    head.rotate(self.angle)
    poly.push({x: self.position.x + head.x, y: self.position.y + head.y})
    head.rotate(-2 * self.angle)
    poly.push({x: self.position.x + head.x, y: self.position.y + head.y})

    return poly
}

/**
 * Prey. Scores by staying alive. How it steers depends on `params.foishMode`: flocking only (flock), flocking
 * tuned by its brain plus one brain steer (hybrid), or its brain alone (brain).
 * @param {import('../sim/world.js').default} world
 * @param {number} id
 * @param {Brain | null} [brain] inherited brain (null in flock mode), a random one when omitted
 * @param {number} [foishColor] hue
 */
const Foish = (world, id, brain, foishColor) => {
    const {params} = world
    const baseSpeed = 4
    const baseMass = random(2, 4)
    const velocity = Vec2.random2D()
    velocity.setMag(baseSpeed)

    const fov = params.foishFov
    const resolution = params.foishResolution
    const mode = params.foishMode
    const thinkInterval = Math.max(1, Math.floor(params.foishThinkInterval))

    if (brain === undefined) {
        brain = newFoishBrain(params)
    }

    const self = {
        id: 'foish-'+id,
        world,
        baseSpeed,
        minSpeed: 1,
        maxSpeed: 8,
        maxForce: 0.2,
        mass: baseMass,
        position: new Vec2(random(params.width), random(params.height)),
        velocity: velocity,
        acceleration: new Vec2(),
        radius: 2 * baseMass,
        alignPerceptionRadius: 60,
        cohesionPerceptionRadius: 75,
        separationPerceptionRadius: 30,
        sightRadius: params.foishSightRadius,
        alignWeight: BASE_WEIGHTS.align,
        cohesionWeight: BASE_WEIGHTS.cohesion,
        separationWeight: BASE_WEIGHTS.separation,
        /** Desired speed and turn (radians from the heading) of the brain's steer, held between two thinks */
        brainSpeed: baseSpeed,
        brainTurn: 0,
        /** Spreads the thinking over the ticks: each foish thinks when (age + phase) % interval is 0 */
        thinkPhase: id % thinkInterval,
        flockingFov: 8 * Math.PI / 10,
        fov,
        resolution,
        angle: 5 * Math.PI / 6,
        sight: [],
        /** Rays and steering of the last think(), only recorded when world.debug is on */
        debugDraw: null,
        brain,
        currentAge: 0,
        score: 0,
        color: foishColor || 240 + Math.floor(random(-30, 31)),
        generateShape: generatePoly
    }

    self.shape = generatePoly(self)

    const foishBehaviors = self => ({
        school: () => {
            const align = self.align()
            const cohesion = self.cohesion()
            const separation = self.separation()
            const isAlign = align.x !== 0 && align.y !== 0
            const isCohesion = cohesion.x !== 0 && cohesion.y !== 0
            const isSeparation = separation.x !== 0 && separation.y !== 0

            if (isAlign) {
                self.steer(align)
            }

            if (isCohesion) {
                self.steer(cohesion)
            }

            if (isSeparation) {
                self.steer(separation)
            }

            if (!(isAlign || isCohesion || isSeparation)) {
                self.steer(Vec2.fromAngle(self.velocity.heading(), self.baseSpeed))
            }
        },

        align: () => {
            const alignment = new Vec2()
            let alignmentTotal = 0

            for (const point of world.qtree.query(new Circle(self.position.x, self.position.y, self.alignPerceptionRadius), {types: ['foish']})) {
                if (point.id === self.id) {
                    continue
                }

                if (self.velocity.angleBetween(Vec2.sub(self.position, point.data.position)) > self.flockingFov) {
                    continue
                }

                alignment.add(point.data.velocity)
                alignmentTotal++
            }

            if (alignmentTotal > 0) {
                alignment.div(alignmentTotal)
                alignment.setMag(self.baseSpeed)
                alignment.mult(self.alignWeight)
            }

            return alignment
        },

        cohesion: () => {
            const cohesion = new Vec2()
            let cohesionTotal = 0

            for (const point of world.qtree.query(new Circle(self.position.x, self.position.y, self.cohesionPerceptionRadius), {types: ['foish']})) {
                if (point.id === self.id) {
                    continue
                }

                const otherPosition = point.data.position

                if (self.velocity.angleBetween(Vec2.sub(self.position, otherPosition)) > self.flockingFov) {
                    continue
                }

                cohesion.add(otherPosition)
                cohesionTotal++
            }

            if (cohesionTotal > 0) {
                cohesion.div(cohesionTotal)
                cohesion.sub(self.position)
                cohesion.setMag(self.baseSpeed)
                cohesion.mult(self.cohesionWeight)
            }

            return cohesion
        },

        separation: () => {
            const separation = new Vec2()
            let separationTotal = 0

            for (const point of world.qtree.query(new Circle(self.position.x, self.position.y, self.separationPerceptionRadius), {types: ['foish']})) {
                if (point.id === self.id) {
                    continue
                }

                const otherPosition = point.data.position
                const diff = Vec2.sub(self.position, otherPosition)

                if (self.velocity.angleBetween(diff) > self.flockingFov) {
                    continue
                }

                const d = dist(self.position.x, self.position.y, otherPosition.x, otherPosition.y)
                const dSquared = d * d

                if (0 !== dSquared) {
                    diff.div(dSquared)
                    separation.add(diff)

                    separationTotal++
                }
            }

            if (separationTotal > 0) {
                separation.div(separationTotal)
                separation.setMag(self.baseSpeed)
                separation.mult(self.separationWeight)
            }

            return separation
        },

        /**
         * hybrid and brain modes. Every `foishThinkInterval` ticks the brain looks and decides; in between, the
         * foish keeps steering with its last decision (relative to its current heading). Flocking is cheap and
         * runs every tick anyway, so a foish that thinks every 5 ticks still reacts to its neighbours at once.
         *
         * Outputs, from raw dense-net values r:
         * - hybrid, r[0..2]: flock weights = base weight x 2 sigmoid(r). The factor is in (0, 2) and exactly 1
         *   at r = 0, and a fresh brain (zero biases) that sees nothing outputs 0, so random early brains school
         *   like flock foishes. Evolution can then turn separation up near a shoak, cohesion down, and so on.
         * - the steer, last two values: speed = map(sigmoid(r), minSpeed..maxSpeed), turn = halfFov x tanh(r).
         *   Also neutral at r = 0: straight ahead, at about cruising speed.
         * The extra steer is one force among the flock's three in hybrid (limit maxForce). Alone in brain mode it
         * gets 3 x maxForce, what the three flock forces add up to, so a brain foish can turn as hard as a
         * flocking one: the modes then differ in who decides, not in how agile the fish is.
         */
        think: () => {
            if ((self.currentAge + self.thinkPhase) % thinkInterval === 0) {
                // [shoak, foish] channels; with params.sightOcclusion a shoak behind a schoolmate is hidden.
                const result = self.brain.evaluate(self.seeChannels(world.qtree, ['shoak', 'foish'], params.sightOcclusion, self.sight))
                const steer = mode === 'hybrid' ? 3 : 0

                if (mode === 'hybrid') {
                    self.separationWeight = BASE_WEIGHTS.separation * 2 * sigmoid(result[0])
                    self.alignWeight = BASE_WEIGHTS.align * 2 * sigmoid(result[1])
                    self.cohesionWeight = BASE_WEIGHTS.cohesion * 2 * sigmoid(result[2])
                }

                self.brainSpeed = map(sigmoid(result[steer]), 0, 1, self.minSpeed, self.maxSpeed)
                self.brainTurn = radians(self.fov / 2) * Math.tanh(result[steer + 1])
            }

            const desired = Vec2.fromAngle(self.velocity.heading() + self.brainTurn, self.brainSpeed)
            self.steer(desired, mode === 'hybrid' ? self.maxForce : 3 * self.maxForce)

            if (world.debug && self.debugDraw) {
                self.debugDraw.desiredHeading = desired.heading()
            }
        },

        age: () => {
            self.currentAge++
            self.score++
        },

        hunger: () => {

        },

        // Flock foishes have no brain (null): they breed and mutate nothing but their colour.
        reproduce: (id, parent) => {
            return Foish(world, id, self.brain ? self.brain.crossover(parent.brain) : null, Math.floor((self.color + parent.color) / 2))
        },

        cloneSelf: (id) =>  {
            return Foish(world, id, self.brain ? self.brain.clone() : null, self.color)
        },

        mutate: (mutationRate, mutationStrength) => {
            if (self.brain) self.brain.mutate(mutationRate, mutationStrength)
        },

        /**
         * Fitness = score, which is the age in ticks: a foish's only job is to stay alive.
         *
         * No power, like shoaks since task 3. With age^4 under roulette a foish twice as old was 16 times as likely
         * to breed, so the oldest few fathered almost every birth and the school lost its diversity. Linear keeps
         * the pressure proportional; tournament selection only uses the ranking and is unaffected either way.
         */
        fitness: () => {
            return self.score
        }
    })

    return Object.assign(self, motileBehaviors(self), foishBehaviors(self), canSee(self))
}

export default Foish
