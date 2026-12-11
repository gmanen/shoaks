import {motileBehaviors} from './motile.js'
import {canSee, rayCount} from './sighted.js'
import Brain from './brain.js'
import {Circle} from '../quadtree/quadtree.js'
import Vec2 from '../core/vec2.js'
import {random} from '../core/random.js'
import {map, radians} from '../core/math.js'

const generateCircle = self => {
    return new Circle(self.position.x, self.position.y, self.radius)
}

const getShoakRadius = self => {
    return 5 + self.mass
}

/**
 * Inputs of the dense net besides the rays: hunger, then 3 for memory, then 2 for smell. The brain shape
 * depends on the params, so a run cannot switch memory or smell on halfway.
 * @param {import('../sim/params.js').Params} params
 */
/**
 * What a shoak's eye tells apart, one conv input channel each: foishes always, other shoaks with
 * params.shoakSeesShoaks. Foishes stay channel 0, so a one-channel brain reads exactly what it did before.
 * @param {import('../sim/params.js').Params} params
 */
export const shoakSightChannels = params => params.shoakSeesShoaks ? ['foish', 'shoak'] : ['foish']

export const extraInputCount = params => 1 + (params.shoakMemory ? 3 : 0) + (params.shoakSmell ? 2 : 0)

/**
 * Give the memory and smell inputs a say in a fresh brain.
 *
 * The first dense layer draws every incoming weight from N(0, 2/fanIn), with fanIn = 840 conv features + the
 * extras. That scale is right for the conv features, which are many and add up, but it leaves each extra input
 * a weight of about 0.05: a blind shoak's output then barely moves with its memory, and the feedback loop
 * settles on a fixed turn within a few ticks (it circles again). Mutations grow those weights only slowly.
 *
 * So each new group of inputs (memory: 3, smell: 2) is rescaled as if it were the layer's only input:
 * variance 2/groupSize, i.e. a factor sqrt(fanIn / groupSize). Each group then moves the hidden units about as
 * much as everything the eyes see. Hunger keeps its old scale, so runs with both switches off are unchanged.
 * @param {Brain} brain
 * @param {import('../sim/params.js').Params} params
 */
const boostSenseWeights = (brain, params) => {
    const layer = /** @type {any} */ (brain.denseNet.layers[0])
    const fanIn = brain.flattenedConvSize + brain.additionalInputs
    const groups = []
    let start = brain.flattenedConvSize + 1 // after hunger

    if (params.shoakMemory) {
        groups.push({start, size: 3})
        start += 3
    }
    if (params.shoakSmell) {
        groups.push({start, size: 2})
    }

    for (const {start, size} of groups) {
        const factor = Math.sqrt(fanIn / size)
        for (const neuron of layer.weights) {
            const weights = neuron.data[0][0]
            for (let i = start; i < start + size; i++) {
                weights[i] *= factor
            }
        }
    }
}

/**
 * A blind stretch counts as "lost sight" in the stats from this many ticks. Shorter gaps are mostly a foish
 * slipping between two rays or wobbling at the edge of sight, and they outnumber real losses so much that they
 * would hide them in any mean.
 */
export const LOST_SIGHT_TICKS = 10

/** Brain outputs kept for the stats chart of the tracked (best alive) shoak */
const NN_HISTORY_SIZE = 400

/**
 * Turns the two nostril readings into the two smell inputs of the brain:
 *
 * - strength: the mean scent, squashed into 0..1 by s / (s + 5). It reads 0.5 for a scent of 5 (a handful of
 *   foishes close by) and keeps growing for bigger schools, where a hard cap would flatten them.
 * - contrast: (right - left) / (right + left), in -1..1. This is the gradient, divided by the strength.
 *
 * Why not the two raw readings: the nostrils are about 70 px apart and the scent fades over hundreds of px, so the
 * two readings differ by a few percent. A brain would need weights of about 50 to turn on that difference, and
 * mutations take ages to grow them. The contrast is scale-free: a faint far-away school and a big close one
 * both give a clear "it's more to the right", and a gain of about 3 is enough to follow it (tested by hand with
 * `searchProbe`: 91% of shoaks find 3 unseen foishes, against 56% going straight).
 * @param {number} left scent at the left nostril
 * @param {number} right scent at the right nostril
 * @returns {[number, number]} [strength, contrast]
 */
export const smellInputs = (left, right) => {
    const mean = (left + right) / 2
    const strength = mean / (mean + 5)
    const contrast = left + right > 1e-9 ? (right - left) / (right + left) : 0

    return [strength, contrast]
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
    const sightChannels = shoakSightChannels(params)
    const thinkInterval = Math.max(1, Math.floor(params.shoakThinkInterval))

    if (!brain) {
        // The conv net reads the rays. Everything that is not a direction (hunger, memory, smell) goes straight
        // into the dense net as extra inputs; see extraInputCount.
        brain = new Brain(rayCount(fov, resolution), extraInputCount(params), 2, shoakSightChannels(params).length, {
            convLayers: params.shoakConvLayers,
            convKernels: params.shoakConvKernels,
            hiddenNeurons: params.shoakHiddenNeurons,
        })
        brain.randomize()
        boostSenseWeights(brain, params)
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

        /** Thinks when (currentAge + thinkPhase) % shoakThinkInterval is 0: spreads the thinking shoaks over ticks */
        thinkPhase: id % thinkInterval,
        /** The last decision, kept between thinks: speed and turn relative to the heading */
        brainSpeed: baseSpeed,
        brainTurn: 0,

        // Memory (params.shoakMemory): last tick's outputs, squashed into -1..1 by tanh
        lastSpeedOutput: 0,
        lastTurnOutput: 0,
        // Blind stretches: ticks since the shoak last saw a foish, counted whether or not memory is on, for stats
        blindTicks: 0,
        /** Blind stretches of at least LOST_SIGHT_TICKS that ended with a foish in sight, and their total length */
        reacquisitions: 0,
        reacquireTicks: 0,
        /** Looks (thinks) that saw nothing, over the whole life; one per tick when shoakThinkInterval is 1 */
        blindTotal: 0,
        /** Times it thought (so looked), the denominator of the blind share */
        thinkTicks: 0,
        /** Sum and sum of squares of the turn while blind: their SD tells circling (0) from searching */
        blindTurnSum: 0,
        blindTurnSquares: 0,
        /** Last smell inputs [strength, contrast], see smellInputs */
        smell: [0, 0]
    }

    self.shape = generateCircle(self)
    self.radius = getShoakRadius(self)

    const logNeuralNetResult = (magnitude, angle) => {
        const entry = {magnitude, angle, frame: self.neuralNetFrame++}

        if (self.neuralNetResults.length >= NN_HISTORY_SIZE) {
            self.neuralNetResults.shift()
        }

        self.neuralNetResults.push(entry)
    }

    const shoakBehaviors = self => ({
        /**
         * Every `shoakThinkInterval` ticks the shoak looks and its brain decides a speed and a turn; in between it
         * keeps steering with that decision, relative to its current heading (so it keeps turning at the same
         * rate). The brain is most of the cost of a tick, so thinking every N ticks makes N times more shoaks
         * affordable; the price is a reaction time of up to N ticks.
         * @param {boolean} [shouldLogOutputs]
         */
        think: (shouldLogOutputs = false) => {
            if ((self.currentAge + self.thinkPhase) % thinkInterval === 0) {
                self.decide(shouldLogOutputs)
            }

            const computed = Vec2.fromAngle(self.velocity.heading(), self.brainSpeed)
            computed.rotate(self.brainTurn)
            self.steer(computed, Infinity)

            if (world.debug && self.debugDraw) {
                self.debugDraw.heading = self.velocity.heading()
                self.debugDraw.desiredHeading = computed.heading()
            }
        },

        /**
         * One look and one brain pass: sets brainSpeed and brainTurn, and the sight, memory and turn stats.
         * @param {boolean} [shouldLogOutputs]
         */
        decide: (shouldLogOutputs = false) => {
            const channels = self.seeChannels(world.qtree, sightChannels, params.sightOcclusion, self.sight)
            // The foish channel drives the blind stats: "blind" means no prey in sight, rivals or not.
            const sight = channels[0]
            const halfFov = radians(self.fov / 2)
            const hunger = 1 - self.mass / self.maxMass
            const seesPrey = sight.some(value => value > 0)
            self.thinkTicks++

            if (seesPrey) {
                if (self.blindTicks >= LOST_SIGHT_TICKS) {
                    self.reacquisitions++
                    self.reacquireTicks += self.blindTicks
                }
                self.blindTicks = 0
            } else {
                // In ticks, not looks: the stats threshold and the memory clock keep their meaning at any interval.
                self.blindTicks += thinkInterval
                self.blindTotal++
            }

            const extras = [hunger]

            if (params.shoakMemory) {
                // Feeding back the last outputs makes the brain a (tiny) recurrent net: its output now depends
                // on its output a tick ago, so even with blank eyes it can oscillate (zigzag) or drift (spiral)
                // instead of settling on one fixed turn. The blind timer is 0 while it sees prey and rises
                // towards 1 as 1 - exp(-t / tau): a smooth clock that lets a brain change its search pattern
                // the longer it has been blind ("circle tight first, then go explore").
                extras.push(
                    self.lastSpeedOutput,
                    self.lastTurnOutput,
                    1 - Math.exp(-self.blindTicks / params.shoakMemoryTicks)
                )
            }

            if (params.shoakSmell && world.scent) {
                // Two nostrils ahead of the head, one on each side. Their difference is the local gradient of
                // the scent: turning towards the stronger side climbs towards the fish, like a shark does.
                const heading = self.velocity.heading()
                const offset = radians(params.shoakNostrilAngle)
                const reach = params.shoakNostrilDistance

                const [left, right] = [-1, 1].map(side => world.scent.sample(
                    self.position.x + Math.cos(heading + side * offset) * reach,
                    self.position.y + Math.sin(heading + side * offset) * reach
                ))

                self.smell = smellInputs(left, right)
                extras.push(self.smell[0], self.smell[1])
            }

            const result = self.brain.evaluate(channels.length === 1 ? sight : channels, extras)
            self.lastSpeedOutput = Math.tanh(result[0])
            self.lastTurnOutput = Math.tanh(result[1])

            const mag = self.baseSpeed + result[0]
            // tanh squashes the raw output smoothly into (-halfFov, halfFov). A hard clamp threw away every change in
            // the output once it was past the limit, so a brain pinned beyond it turned at a constant rate whatever it
            // saw; with tanh a bigger output still turns a bit more, and mutations keep having an effect.
            const direction = halfFov * Math.tanh(result[1])

            if (shouldLogOutputs) {
                logNeuralNetResult(result[0], result[1])
            }

            if (!seesPrey) {
                self.blindTurnSum += direction
                self.blindTurnSquares += direction * direction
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

            self.brainSpeed = mag
            self.brainTurn = direction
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

        mutate: (mutationRate, mutationStrength) => {
            self.brain.mutate(mutationRate, mutationStrength)
        },

        /**
         * Fitness = score (mass eaten) x a spinning factor in [0.1, 1].
         *
         * The factor goes linearly from 0.1 to 1 as the SD of the turn over the first 200 frames goes from 0 to 5
         * degrees. A brain whose turn never changes ignores its eyes (it circles or goes straight), so it should
         * rarely be picked, but a lucky circler that ate a lot keeps a tenth of its score instead of 0: with fitness
         * 0 for almost everyone, selection has nothing to work with.
         *
         * No power: the old (score x sd)^4 handed almost every birth to the single best shoak, which with only 30
         * individuals wipes out diversity in a few generations. Linear roulette keeps pressure proportional.
         */
        fitness: () => {
            const spinningFactor = map(self.angleSD, 0, Math.PI / 36, 0.1, 1, true)

            return self.score * spinningFactor
        }
    })

    return Object.assign(self, motileBehaviors(self), shoakBehaviors(self), canSee(self))
}

export default Shoak
