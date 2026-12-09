import Shoak from '../motile/shoak.js'
import Foish from '../motile/foish.js'
import Population from '../evolution/population.js'
import {Point, Quadtree} from '../quadtree/quadtree.js'
import {setSeed} from '../core/random.js'
import {resolveParams} from './params.js'

/**
 * @typedef {object} GenerationStats
 * @property {string} species 'shoak' | 'foish'
 * @property {number} generation
 * @property {number} endTick tick at which the generation went extinct
 * @property {number} individuals how many died during the generation
 * @property {number} bestScore
 * @property {number} meanScore
 * @property {number} medianScore
 * @property {number} meanFitness mean of fitness^(1/4), the scale the UI shows
 * @property {number} meanLifespan in ticks
 */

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

        const frenzySize = this.params.frenzySize
        const schoolSize = frenzySize * this.params.schoolSize

        this.qtree = new Quadtree(
            this.params.width / 2, this.params.height / 2,
            this.params.width / 2, this.params.height / 2,
            (frenzySize + schoolSize) / 10
        )

        this.frenzy = new Population(
            frenzySize,
            this.params.shoakReproductionRate / 100,
            this.params.shoakMutationRate / 100,
            (id) => Shoak(this, id),
            {selection: this.params.selection, tournamentSize: this.params.tournamentSize}
        )

        this.school = new Population(
            schoolSize,
            this.params.foishReproductionRate / 100,
            this.params.foishMutationRate / 100,
            (id) => Foish(this, id),
            {selection: this.params.selection, tournamentSize: this.params.tournamentSize}
        )

        for (const shoak of this.frenzy.populate()) {
            this.insert(shoak, 'shoak')
        }

        for (const foish of this.school.populate()) {
            this.insert(foish, 'foish')
        }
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
            this.recordGeneration('shoak', this.frenzy)
            for (const shoak of this.frenzy.nextGeneration()) {
                this.insert(shoak, 'shoak')
            }
        }

        if (this.school.isExtinct()) {
            this.recordGeneration('foish', this.school)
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

        const trackedShoakId = this.frenzy.aliveBest ? this.frenzy.aliveBest.id : null

        for (const shoak of this.frenzy.population()) {
            for (const foish of shoak.eat()) {
                this.school.remove(foish)
                this.qtree.remove(foish.id)
            }

            shoak.bounce(padding, width - padding, padding, height - padding)
            shoak.think(shoak.id === trackedShoakId)
        }

        for (const foish of this.school.population()) {
            foish.school()
            foish.bounce(padding, width - padding, padding, height - padding)

            if (this.params.foishBrains) {
                foish.think()
            }
        }

        // Done on the population instead of on every individual because it handles dying individuals and storing their data for later selection
        for (const shoak of this.frenzy.hunger()) {
            this.frenzy.remove(shoak)
            this.qtree.remove(shoak.id)
        }

        this.frenzy.age()
        this.school.hunger()
        this.school.age()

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
     * Summarise a generation that just went extinct, from its graveyard, before it is cleared.
     * @param {'shoak' | 'foish'} species
     * @param {Population} population
     */
    recordGeneration(species, population) {
        const corpses = population.graveyard.corpses

        if (corpses.length === 0) return

        const scores = corpses.map(c => c.score).sort((a, b) => a - b)
        const mid = scores.length >> 1
        const sum = (/** @type {number[]} */ values) => values.reduce((total, value) => total + value, 0)

        this.history.push({
            species,
            generation: population.generation,
            endTick: this.tick,
            individuals: corpses.length,
            bestScore: scores[scores.length - 1],
            meanScore: sum(scores) / scores.length,
            medianScore: scores.length % 2 ? scores[mid] : (scores[mid - 1] + scores[mid]) / 2,
            meanFitness: sum(corpses.map(c => Math.pow(c.fitness(), 1 / 4))) / corpses.length,
            meanLifespan: sum(corpses.map(c => c.currentAge)) / corpses.length,
        })
    }

    /** All brains alive right now, for sanity checks such as NaN detection. */
    *brains() {
        for (const individual of this.frenzy.population()) yield individual.brain
        for (const individual of this.school.population()) yield individual.brain
    }
}
