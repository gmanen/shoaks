import Graveyard from './graveyard.js'
import {random} from '../core/random.js'

/** Selection schemes `select` knows. */
export const SELECTION_SCHEMES = ['roulette', 'tournament']

export default class Population {
    /**
     * @param {number} size
     * @param {number} reproductionRate probability per empty slot per tick (0..1)
     * @param {number} mutationRate probability for each weight to be mutated (0..1)
     * @param {(id: number) => any} generateIndividual
     * @param {{selection?: string, tournamentSize?: number, mutationStrength?: number, crossoverShare?: number}} [options]
     *   selection: scheme, see `select`. mutationStrength: scale of a weight's mutation, see Brain.mutate.
     *   crossoverShare: share of births that mix two parents (sexual); the rest clone one parent (asexual).
     */
    constructor(size, reproductionRate, mutationRate, generateIndividual, {selection = 'roulette', tournamentSize = 3, mutationStrength = 1, crossoverShare = 0.5} = {}) {
        if (!SELECTION_SCHEMES.includes(selection)) {
            throw new Error(`Unknown selection scheme "${selection}", expected one of ${SELECTION_SCHEMES.join(', ')}`)
        }

        this.selection = selection
        this.tournamentSize = Math.max(1, Math.floor(tournamentSize))
        this.size = size
        this.reproductionRate = reproductionRate
        this.mutationRate = mutationRate
        this.mutationStrength = mutationStrength
        this.crossoverShare = crossoverShare
        this.generateIndividual = generateIndividual

        this.individuals = []
        // Twice the population: enough to breed a full generation from the last two generations' worth of dead.
        this.graveyard = new Graveyard(2 * size)
        /** Dead not yet summarised in the world's history; the world drains it (see World.recordCohorts) */
        this.unrecordedDeaths = []
        this.allTimeBest = 0
        this.aliveBest = null
        this.generation = 1
        this.nextId = 1
        /** Log selection details to the console */
        this.debug = false
    }

    populate() {
        const created = []

        for (let i = this.individuals.length; i < this.size; i++) {
            const newIndividual = this.generateIndividual(this.nextId)
            this.nextId++

            this.individuals.push(newIndividual)
            created.push(newIndividual)
        }

        return created
    }

    population() {
        return this.individuals
    }

    isExtinct() {
        return 0 === this.individuals.length
    }

    nextGeneration() {
        if (!this.isExtinct()) {
            return []
        }

        let created = []
        const corpses = this.graveyard.corpses

        for (let i = 0; i < this.size; i++) {
            if ((corpses.length < 2) || random() <= 1 - this.crossoverShare) {
                created = created.concat(this.reproduceAsexually(this.select(1, corpses)))
            } else {
                created = created.concat(this.reproduceSexually([this.select(2, corpses, true)]))
            }
        }

        this.graveyard.clear()
        this.generation++

        return created
    }

    age() {
        this.aliveBest = null

        for (const individual of this.individuals) {
            individual.age()

            if (null === this.aliveBest || individual.score > this.aliveBest.score) {
                this.aliveBest = individual
            }
        }
    }

    hunger() {
        const starved = []

        for (let i = this.individuals.length - 1; i >=0; i--) {
            this.individuals[i].hunger()

            if (this.individuals[i].mass <= 0) {
                starved.push(this.individuals[i])
            }
        }

        return starved
    }

    remove(individual) {
        const index = this.individuals.indexOf(individual)

        if (index >= 0) {
            const corpse = this.individuals.splice(index, 1)[0]
            this.graveyard.addCorpse(corpse)
            this.unrecordedDeaths.push(corpse)
        }
    }

    reproduce() {
        if (this.isExtinct()) {
            return []
        }

        let created = []

        // Count the empty slots once: each birth grows `individuals`, and a bound recomputed every pass
        // would cancel one roll per birth (at rate 1, 8 empty slots used to give only 4 births).
        const emptySlots = this.size - this.individuals.length

        if (emptySlots > 0) {
            for (let i = 0; i < emptySlots; i++) {
                const roll = random()

                if (roll < this.reproductionRate) {
                    // The roll is uniform below the rate, so roll / rate is a fresh uniform draw in [0, 1): reusing
                    // it to choose the kind of birth costs no extra random number.
                    if ((this.individuals.length < 2) || roll <= this.reproductionRate * (1 - this.crossoverShare)) {
                        created = created.concat(this.reproduceAsexually(this.select(1, this.individuals)))
                    } else {
                        created = created.concat(this.reproduceSexually([this.select(2, this.individuals, true)]))
                    }
                }
            }
        }

        return created
    }

    reproduceAsexually(individuals) {
        const created = []

        for (const individual of individuals) {
            const child = individual.cloneSelf(this.nextId++)
            child.mutate(this.mutationRate, this.mutationStrength)

            this.individuals.push(child)
            created.push(child)
        }

        return created
    }

    reproduceSexually(couples) {
        const created = []

        for (const individuals of couples) {
            const child = individuals[0].reproduce(this.nextId++, individuals[1])

            child.mutate(this.mutationRate, this.mutationStrength)

            this.individuals.push(child)
            created.push(child)
        }

        return created
    }

    /**
     * Picks `number` parents from `group`, favouring fitter individuals.
     *
     * - roulette (fitness-proportionate): P(pick i) = f_i / sum(f). Negative fitness counts as 0, and if
     *   every fitness is 0 the pick is uniform, so selection never silently collapses onto one individual.
     *   Its pressure depends on the fitness scale: f^4 makes the best few take everything, f + 1000 makes
     *   it almost uniform.
     * - tournament: draw `tournamentSize` contestants uniformly (with replacement) and keep the fittest.
     *   It only uses the ranking, so it is immune to fitness scale; a bigger tournament means stronger
     *   pressure (size 1 is uniform).
     *
     * With `different`, picked individuals are removed from the pool before the next pick, so a couple is
     * never one individual twice.
     */
    select(number, group, different) {
        if (number > group.length) {
            throw new Error('Cannot select ' + number + ' individuals from ' + group.length)
        }

        // fitness() is computed once per call: it can be costly, and the pool shrinks below.
        const pool = group.map(individual => ({individual, fitness: individual.fitness()}))
        const selectedList = []

        if (this.debug) {
            const values = pool.map(entry => entry.fitness)
            console.log('Selecting ' + number + ' individuals out of ' + pool.length + ' (' + this.selection + ', max fitness = ' + Math.max(...values).toFixed(2) + ', min fitness = ' + Math.min(...values).toFixed(2) + ')')
        }

        for (let i = 0; i < number; i++) {
            const index = this.selection === 'tournament' ? this.tournamentIndex(pool) : this.rouletteIndex(pool)
            const selected = pool[index].individual

            if (different) {
                pool.splice(index, 1)
            }

            if (this.debug) {
                console.log('Selected score ' + selected.score.toFixed(2))
            }

            selectedList.push(selected)
        }

        return selectedList
    }

    /**
     * Spins the wheel once: each individual owns a slice of [0, total) as wide as its fitness, and a
     * uniform roll in [0, total) lands in slice i with probability f_i / total.
     * @param {{fitness: number}[]} pool
     */
    rouletteIndex(pool) {
        let total = 0

        for (const entry of pool) {
            total += Math.max(0, entry.fitness)
        }

        if (!(total > 0) || !Number.isFinite(total)) {
            return Math.floor(random() * pool.length)
        }

        const roll = random() * total
        let cumulative = 0

        for (let i = 0; i < pool.length; i++) {
            cumulative += Math.max(0, pool[i].fitness)

            if (roll < cumulative) {
                return i
            }
        }

        // Only reachable through floating-point rounding when roll is within an ulp of total.
        for (let i = pool.length - 1; i >= 0; i--) {
            if (pool[i].fitness > 0) return i
        }

        return pool.length - 1
    }

    /**
     * Best of `tournamentSize` uniform draws. Ties go to the first drawn.
     * @param {{fitness: number}[]} pool
     */
    tournamentIndex(pool) {
        let best = Math.floor(random() * pool.length)

        for (let i = 1; i < this.tournamentSize; i++) {
            const contestant = Math.floor(random() * pool.length)

            if (pool[contestant].fitness > pool[best].fitness) {
                best = contestant
            }
        }

        return best
    }
}
