import {motileBehaviors} from './motile.js'
import {canSee} from './sighted.js'
import Brain from './brain.js'
import {Circle} from '../quadtree/quadtree.js'
import Vec2 from '../core/vec2.js'
import {random} from '../core/random.js'
import {constrain, map, radians} from '../core/math.js'

const generateCircle = self => {
    return new Circle(self.position.x, self.position.y, self.radius)
}

const getShoakRadius = self => {
    return 5 + self.mass
}

/**
 * Predator. Steered by its brain from what it sees; scores by eating foishes.
 * @param {import('../sim/world.js').default} world
 * @param {number} id
 * @param {Brain} [brain] inherited brain, a random one when omitted
 * @param {number} [shoakColor] hue
 */
const Shoak = (world, id, brain, shoakColor) => {
    const baseSpeed = 4
    const baseMass = 15
    const {params} = world
    const fov = params.shoakFov
    const resolution = params.shoakResolution
    const neuralNetHistorySize = Math.max(1, Math.floor(params.shoakNNHistorySize) || 400)

    if (!brain) {
        brain = new Brain(fov * resolution + 1, 1, 2)
        brain.randomize()
    }

    const velocity = Vec2.random2D()
    velocity.setMag(baseSpeed)

    const self = {
        id: 'shoak-' + id,
        world,
        baseSpeed,
        minSpeed: 1,
        maxSpeed: 8,
        maxForce: 0.2,
        mass: baseMass,
        position: new Vec2(random(params.width), random(params.height)),
        velocity: velocity,
        acceleration: new Vec2(),
        fov,
        resolution, // Increment step size for the rays simulating the shark's vision
        sightRadius: params.shoakSightRadius,
        maxMass: 30,
        brain,
        currentAge: 0,
        score: 0, // Useful mass eaten by the shark
        color: shoakColor || (360 + Math.floor(random(-30, 31))) % 360,
        sight: [], // Current sight is stored to be displayed
        /** Rays and steering of the last think(), only recorded when world.debug is on */
        debugDraw: null,
        generateShape: generateCircle,
        angles: [],
        angleSD: 0,
        neuralNetResults: [],
        neuralNetFrame: 0,
        neuralNetHistorySize
    }

    self.shape = generateCircle(self)
    self.radius = getShoakRadius(self)

    const logNeuralNetResult = (magnitude, angle) => {
        const entry = {magnitude, angle, frame: self.neuralNetFrame++}

        if (self.neuralNetResults.length >= self.neuralNetHistorySize) {
            self.neuralNetResults.shift()
        }

        self.neuralNetResults.push(entry)
    }

    const shoakBehaviors = self => ({
        think: (shouldLogOutputs = false) => {
            const sight = self.see(world.qtree, ['foish'], self.sight)
            const halfFov = radians(self.fov / 2)
            const result = self.brain.evaluate(sight.concat([1 - self.mass / self.maxMass]))

            const mag = self.baseSpeed + result[0]
            const direction = constrain(result[1], -halfFov, halfFov)

            if (shouldLogOutputs) {
                logNeuralNetResult(result[0], result[1])
            }

            /*
             * Calculates the standard deviation for the rotation decisions of the shark in order to weed out those for which the outputs of the Neural Net are always the same whataver the input
             * Currently only doing self for the first 200 frames of the shark's life to reduce computing load
             */
            if (self.currentAge < 200) {
                self.angles.push(direction)
                const mean = self.angles.reduce((sum, value) => {return sum + value}, 0) / self.angles.length

                self.angleSD = Math.sqrt(self.angles.reduce((sum, value) => {return sum + (value - mean) * (value - mean)}, 0) / (self.angles.length - 1))
            }

            const computed = Vec2.fromAngle(self.velocity.heading(), mag)
            computed.rotate(direction)
            self.steer(computed, Infinity)

            if (world.debug && self.debugDraw) {
                self.debugDraw.heading = self.velocity.heading()
                self.debugDraw.desiredHeading = computed.heading()
            }
        },

        eat: () => {
            const eaten = []
            const points = world.qtree.query(new Circle(self.position.x, self.position.y, self.radius + 10), {types: ['foish']})

            for (const point of points) {
                const massGain = Math.min(point.data.mass, self.maxMass - self.mass)

                self.mass += massGain
                self.radius = 5 + self.mass
                self.score += massGain
                eaten.push(point.data.subject)
            }

            if (self.score > world.frenzy.allTimeBest) {
                world.frenzy.allTimeBest = self.score
            }

            return eaten
        },

        age: () => {
            self.currentAge++
        },

        hunger: () => {
            self.mass -= params.shoakHungerRate

            // After 100 cycles of life, if the output of the Neural Net is constant and the shark keeps turning in a circle or just goes straight, accelerate it's death
            if (self.currentAge > 150 && self.angleSD < Math.PI / 36) {
                self.mass -= 1
            }

            self.radius = getShoakRadius(self)
            self.shape = generateCircle(self)
        },

        reproduce: (id, parent) => {
            return Shoak(
                world,
                id,
                self.brain.crossover(parent.brain)
                //Math.abs(self.color - parent.color) > 60 ? Math.floor((self.color + parent.color + 360) / 2) % 360 : Math.floor((self.color + parent.color) / 2)
            )
        },

        cloneSelf: (id) => {
            return Shoak(world, id, self.brain.clone(), self.color)
        },

        mutate: (mutationRate) => {
            self.brain.mutate(mutationRate)
        },

        fitness: () => {
            // If the standard deviation of the rotation decisions of the Neural Net is below a certain value, reduce drastically the shark fitness to reduce its chances to be selected for reproduction
            const sd = map(self.angleSD, 0, Math.PI / 36, 0, 1, true)

            return Math.pow(self.score * sd, 4)
        }
    })

    return Object.assign(self, motileBehaviors(self), shoakBehaviors(self), canSee(self))
}

export default Shoak
