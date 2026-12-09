import {motileBehaviors} from './motile.js'
import {canSee} from './sighted.js'
import Brain from './brain.js'
import {Circle} from '../quadtree/quadtree.js'
import Vec2 from '../core/vec2.js'
import {random} from '../core/random.js'
import {dist, map, radians} from '../core/math.js'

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
 * Prey. Flocks with other foishes; scores by staying alive.
 * @param {import('../sim/world.js').default} world
 * @param {number} id
 * @param {Brain} [brain] inherited brain, a random one when omitted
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

    if (!brain) {
        brain = new Brain(fov * resolution, 0, 2)
        brain.randomize()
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
        alignWeight: 1,
        cohesionWeight: 1,
        separationWeight: 1.5,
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

        think: () => {
            const sight = self.see(world.qtree, ['shoak'], self.sight)

            if (sight.reduce((total, currentValue) => total + currentValue, 0)) {
                const halfFov = radians(self.fov / 2)
                const result = self.brain.evaluate(sight)
                const computed = Vec2.fromAngle(self.velocity.heading(), map(Math.atan(result[0] / Math.PI), -0.5, 0.5, self.minSpeed, self.maxSpeed))

                computed.rotate(map(Math.atan(result[1]) / Math.PI, -0.5, 0.5, -halfFov, halfFov))
                self.steer(computed, 2 * self.maxForce)

                if (world.debug && self.debugDraw) {
                    self.debugDraw.desiredHeading = computed.heading()
                }
            }
        },

        age: () => {
            self.currentAge++
            self.score++
        },

        hunger: () => {

        },

        reproduce: (id, parent) => {
            return Foish(world, id, self.brain.crossover(parent.brain), Math.floor((self.color + parent.color) / 2))
        },

        cloneSelf: (id) =>  {
            return Foish(world, id, self.brain.clone(), self.color)
        },

        mutate: (mutationRate) => {
            self.brain.mutate(mutationRate)
        },

        fitness: () => {
            return Math.pow(self.score, 4)
        }
    })

    return Object.assign(self, motileBehaviors(self), foishBehaviors(self), canSee(self))
}

export default Foish
