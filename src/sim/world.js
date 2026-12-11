import Shoak from '../motile/shoak.js'
import Foish from '../motile/foish.js'
import Population from '../evolution/population.js'
import {Point, Quadtree} from '../quadtree/quadtree.js'
import {setSeed} from '../core/random.js'
import {resolveParams} from './params.js'
import ScentGrid from './scent.js'
import {LOST_SIGHT_TICKS} from '../motile/shoak.js'

/**
 * @typedef {object} GenerationStats
 * Stats of one cohort: the next `size` individuals of a population to die (size = frenzySize or the school
 * size), plus a smaller last cohort when a population goes extinct. Populations refill their empty slots
 * as they go, so they rarely go extinct; cohorts give a steady "generation" clock either way.
 * @property {string} species 'shoak' | 'foish'
 * @property {number} generation cohort number, 1, 2, 3... per species
 * @property {number} breedingGeneration `population.generation` when the cohort closed (counts extinctions)
 * @property {number} endTick tick at which the cohort's last member died
 * @property {number} individuals how many died in the cohort
 * @property {number} bestScore
 * @property {number} meanScore
 * @property {number} medianScore
 * @property {number} meanFitness
 * @property {number} meanLifespan in ticks
 * @property {number} [meanReacquireTicks] shoaks only, "time to reacquire": mean length of the blind stretches
 *   (seeing no foish for at least LOST_SIGHT_TICKS), pooled over the cohort. A stretch that ended in death
 *   counts until death: leaving it out would reward the shoaks that never find prey again.
 * @property {number} [reacquireRate] shoaks only: share of those blind stretches that ended with a foish in sight
 * @property {number} [blindShare] shoaks only: share of the cohort's ticks spent seeing no foish
 * @property {number} [meanNeighbourDistance] mean distance (px) from an individual to the nearest living member of its
 *   own species, pooled over the cohort's ticks: low when they bunch up (a tight school, shoaks following each
 *   other), high when they spread out. NaN when no one ever had company.
 * @property {number} [meanBlindTurnSD] shoaks only: mean over shoaks of the SD of the turn (radians) while blind;
 *   0 means a blind shoak always turns the same way, i.e. it circles
 */

/**
 * Add each individual's distance to its nearest same-species neighbour to its running total. Brute force over
 * every pair: 30 shoaks are 435 pairs and 150 foishes 11175, a fraction of a millisecond, and it needs no
 * random draw, so it does not touch the seeded run.
 * @param {any[]} individuals
 */
const recordSpacing = (individuals) => {
    const n = individuals.length
    if (n < 2) return

    const nearest = new Float64Array(n).fill(Infinity)

    for (let i = 0; i < n; i++) {
        const a = individuals[i].position
        for (let j = i + 1; j < n; j++) {
            const b = individuals[j].position
            const squared = (a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)
            if (squared < nearest[i]) nearest[i] = squared
            if (squared < nearest[j]) nearest[j] = squared
        }
    }

    for (let i = 0; i < n; i++) {
        individuals[i].spacingSum = (individuals[i].spacingSum || 0) + Math.sqrt(nearest[i])
        individuals[i].spacingTicks = (individuals[i].spacingTicks || 0) + 1
    }
}

/**
 * How shoaks of a cohort cope with seeing nothing. See GenerationStats.
 * @param {any[]} shoaks
 */
const blindStats = (shoaks) => {
    let reacquisitions = 0
    let reacquireTicks = 0
    let diedBlind = 0
    let diedBlindTicks = 0
    let blindTicks = 0
    let lifeTicks = 0
    let turnSDSum = 0
    let turnSDCount = 0

    for (const shoak of shoaks) {
        reacquisitions += shoak.reacquisitions
        reacquireTicks += shoak.reacquireTicks

        if (shoak.blindTicks >= LOST_SIGHT_TICKS) {
            diedBlind++
            diedBlindTicks += shoak.blindTicks
        }
        blindTicks += shoak.blindTotal
        // Ticks it thought, not currentAge: a shoak also thinks on the tick it starves, before it would age.
        lifeTicks += shoak.thinkTicks

        if (shoak.blindTotal > 1) {
            // Population variance from the running sums: E[x²] - E[x]², clamped at 0 against rounding.
            const meanTurn = shoak.blindTurnSum / shoak.blindTotal
            turnSDSum += Math.sqrt(Math.max(0, shoak.blindTurnSquares / shoak.blindTotal - meanTurn * meanTurn))
            turnSDCount++
        }
    }

    return {
        meanReacquireTicks: reacquisitions + diedBlind ? (reacquireTicks + diedBlindTicks) / (reacquisitions + diedBlind) : NaN,
        reacquireRate: reacquisitions + diedBlind ? reacquisitions / (reacquisitions + diedBlind) : NaN,
        blindShare: lifeTicks ? blindTicks / lifeTicks : NaN,
        meanBlindTurnSD: turnSDCount ? turnSDSum / turnSDCount : NaN,
    }
}

/**
 * The whole simulation state and its update rule, with no rendering and no browser APIs.
 * One `step()` is one frame of the original p5 draw loop.
 */
export default class World {
    /**
     * @param {Partial<import('./params.js').Params>} [params] overrides of `defaultParams`
     * @param {{seed?: number, debug?: boolean}} [options]
     *   seed: reseeds the shared RNG, making the run reproducible.
     *   debug: agents record their rays and steering so a renderer can draw them.
     */
    constructor(params = {}, {seed, debug = false} = {}) {
        if (seed !== undefined) {
            setSeed(seed)
        }

        this.params = resolveParams(params)
        this.seed = seed
        this.debug = debug
        this.tick = 0
        /** @type {GenerationStats[]} */
        this.history = []
        /** Cohorts recorded so far, per species */
        this.cohortCount = {shoak: 0, foish: 0}

        const frenzySize = this.params.frenzySize
        const schoolSize = frenzySize * this.params.schoolSize

        this.qtree = new Quadtree(
            this.params.width / 2, this.params.height / 2,
            this.params.width / 2, this.params.height / 2,
            (frenzySize + schoolSize) / 10
        )

        const {selection, tournamentSize, crossoverShare} = this.params
        const breeding = {selection, tournamentSize, crossoverShare}

        this.frenzy = new Population(
            frenzySize,
            this.params.shoakReproductionRate / 100,
            this.params.shoakMutationRate / 100,
            (id) => Shoak(this, id),
            {...breeding, mutationStrength: this.params.shoakMutationStrength}
        )

        this.school = new Population(
            schoolSize,
            this.params.foishReproductionRate / 100,
            this.params.foishMutationRate / 100,
            (id) => Foish(this, id),
            {...breeding, mutationStrength: this.params.foishMutationStrength}
        )

        for (const shoak of this.frenzy.populate()) {
            this.insert(shoak, 'shoak')
        }

        for (const foish of this.school.populate()) {
            this.insert(foish, 'foish')
        }

        /** Foish density for shoak smell, rebuilt every tick; null when smell is off, so it costs nothing */
        this.scent = this.params.shoakSmell
            ? new ScentGrid(this.params.width, this.params.height, this.params.shoakSmellCellSize, this.params.shoakSmellRadius)
            : null
    }

    /**
     * Register a motile in the quadtree.
     * @param {any} subject a shoak or a foish
     * @param {'shoak' | 'foish'} type
     */
    insert(subject, type) {
        this.qtree.insert(new Point(subject.id, type, subject.position.x, subject.position.y, subject.shape, {
            color: subject.color,
            mass: subject.mass,
            position: subject.position.copy(),
            velocity: subject.velocity.copy(),
            subject: subject
        }))
    }

    /** Advance the simulation by one tick. */
    step() {
        const {padding, width, height} = this.params

        if (this.frenzy.isExtinct()) {
            this.recordCohorts('shoak', this.frenzy, true)
            for (const shoak of this.frenzy.nextGeneration()) {
                this.insert(shoak, 'shoak')
            }
        }

        if (this.school.isExtinct()) {
            this.recordCohorts('foish', this.school, true)
            for (const foish of this.school.nextGeneration()) {
                this.insert(foish, 'foish')
            }
        }

        for (const shoak of this.frenzy.reproduce()) {
            this.insert(shoak, 'shoak')
        }

        for (const foish of this.school.reproduce()) {
            this.insert(foish, 'foish')
        }

        if (this.scent) {
            this.scent.rebuild(this.school.population())
        }

        const trackedShoakId = this.frenzy.aliveBest ? this.frenzy.aliveBest.id : null

        for (const shoak of this.frenzy.population()) {
            for (const foish of shoak.eat()) {
                this.school.remove(foish)
                this.qtree.remove(foish.id)
            }

            shoak.bounce(padding, width - padding, padding, height - padding)
            shoak.think(shoak.id === trackedShoakId)
        }

        const {foishMode} = this.params

        for (const foish of this.school.population()) {
            // think() first: in hybrid mode it sets the flock weights that school() uses this tick.
            if (foishMode !== 'flock') {
                foish.think()
            }

            if (foishMode !== 'brain') {
                foish.school()
            }

            foish.bounce(padding, width - padding, padding, height - padding)
        }

        // Positions as every agent saw them this tick, before anyone moves or dies.
        recordSpacing(this.frenzy.population())
        recordSpacing(this.school.population())

        // Done on the population instead of on every individual because it handles dying individuals and storing their data for later selection
        for (const shoak of this.frenzy.hunger()) {
            this.frenzy.remove(shoak)
            this.qtree.remove(shoak.id)
        }

        this.frenzy.age()
        this.school.hunger()
        this.school.age()

        this.recordCohorts('shoak', this.frenzy)
        this.recordCohorts('foish', this.school)

        for (const shoak of this.frenzy.population()) {
            shoak.update()
            this.qtree.move(shoak.id, shoak.position.x, shoak.position.y, shoak.shape, {
                mass: shoak.mass,
                position: shoak.position.copy(),
                velocity: shoak.velocity.copy()
            })
        }

        for (const foish of this.school.population()) {
            foish.update()
            this.qtree.move(foish.id, foish.position.x, foish.position.y, foish.shape, {
                mass: foish.mass,
                position: foish.position.copy(),
                velocity: foish.velocity.copy()
            })
        }

        this.tick++
    }

    /**
     * Turn every full cohort of new dead into a `history` entry, and with `flush` (extinction) the leftover
     * partial cohort too.
     * @param {'shoak' | 'foish'} species
     * @param {Population} population
     * @param {boolean} [flush]
     */
    recordCohorts(species, population, flush = false) {
        const dead = population.unrecordedDeaths

        while (dead.length >= population.size || (flush && dead.length > 0)) {
            this.recordCohort(species, population, dead.splice(0, population.size))
        }
    }

    /**
     * @param {'shoak' | 'foish'} species
     * @param {Population} population
     * @param {any[]} corpses
     */
    recordCohort(species, population, corpses) {
        const scores = corpses.map(c => c.score).sort((a, b) => a - b)
        const mid = scores.length >> 1
        const sum = (/** @type {number[]} */ values) => values.reduce((total, value) => total + value, 0)

        this.history.push({
            species,
            generation: ++this.cohortCount[species],
            breedingGeneration: population.generation,
            endTick: this.tick,
            individuals: corpses.length,
            bestScore: scores[scores.length - 1],
            meanScore: sum(scores) / scores.length,
            medianScore: scores.length % 2 ? scores[mid] : (scores[mid - 1] + scores[mid]) / 2,
            meanFitness: sum(corpses.map(c => c.fitness())) / corpses.length,
            meanLifespan: sum(corpses.map(c => c.currentAge)) / corpses.length,
            meanNeighbourDistance: sum(corpses.map(c => c.spacingSum || 0)) / sum(corpses.map(c => c.spacingTicks || 0)),
            ...(species === 'shoak' ? blindStats(corpses) : {}),
        })
    }

    /**
     * Number of the cohort being filled right now: 1 until `size` individuals of the species have died, then 2...
     * This is the "generation" of the reports and the page. `population.generation` only moves on extinction,
     * which refilling populations almost never reach, so it is not a useful clock.
     * @param {'shoak' | 'foish'} species
     */
    cohort(species) {
        return this.cohortCount[species] + 1
    }

    /** All brains alive right now (flock foishes have none), for sanity checks such as NaN detection. */
    *brains() {
        for (const individual of this.frenzy.population()) yield individual.brain
        for (const individual of this.school.population()) if (individual.brain) yield individual.brain
    }
}
