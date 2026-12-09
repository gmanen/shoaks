// @ts-check
import assert from 'node:assert'
import { describe, it, beforeEach } from 'node:test'
import Population from '../src/evolution/population.js'
import {setSeed} from '../src/core/random.js'

/**
 * Stand-ins for agents: selection only needs `fitness()` (and `score` for debug logs).
 * @param {number[]} fitnesses
 */
const individuals = (fitnesses) => fitnesses.map((value, index) => ({index, score: value, fitness: () => value}))

/**
 * How often each individual is picked over `draws` single selections.
 * @param {Population} population
 * @param {ReturnType<typeof individuals>} group
 * @param {number} draws
 */
const frequencies = (population, group, draws) => {
    const counts = new Array(group.length).fill(0)

    for (let i = 0; i < draws; i++) {
        counts[population.select(1, group)[0].index]++
    }

    return counts.map(count => count / draws)
}

/**
 * Each observed frequency must be within 5 standard errors of its expected probability.
 * A count over N draws is binomial, so its frequency has standard error sqrt(p(1-p)/N). With 5 SE the
 * chance of a false failure is about 6e-7 per cell, and the seeded RNG makes the test deterministic anyway.
 * @param {number[]} observed
 * @param {number[]} expected
 * @param {number} draws
 */
const assertTracks = (observed, expected, draws) => {
    for (let i = 0; i < expected.length; i++) {
        const standardError = Math.sqrt(expected[i] * (1 - expected[i]) / draws) || 1 / draws
        assert.ok(
            Math.abs(observed[i] - expected[i]) <= 5 * standardError,
            `individual ${i}: picked ${observed[i].toFixed(4)}, expected ${expected[i].toFixed(4)} (all: ${observed.map(f => f.toFixed(3))})`
        )
    }
}

const DRAWS = 20000

describe('Population.select, roulette (default)', () => {
    beforeEach(() => setSeed(7))

    it('picks each individual with probability equal to its share of total fitness', () => {
        const fitnesses = [1, 2, 3, 4, 10]
        const total = fitnesses.reduce((a, b) => a + b, 0)
        const population = new Population(5, 0, 0, () => null)

        assertTracks(frequencies(population, individuals(fitnesses), DRAWS), fitnesses.map(f => f / total), DRAWS)
    })

    it('tracks fitness share whatever the fitness scale', () => {
        // Raw fitness of the first individual used to seed the cumulative offset, so large values broke it.
        const fitnesses = [500, 100, 300, 100]
        const population = new Population(4, 0, 0, () => null)

        assertTracks(frequencies(population, individuals(fitnesses), DRAWS), [0.5, 0.1, 0.3, 0.1], DRAWS)
    })

    it('never picks a zero-fitness individual when others have fitness', () => {
        const population = new Population(3, 0, 0, () => null)

        assertTracks(frequencies(population, individuals([0, 1, 3]), DRAWS), [0, 0.25, 0.75], DRAWS)
    })

    it('picks uniformly when every fitness is zero', () => {
        const population = new Population(4, 0, 0, () => null)

        assertTracks(frequencies(population, individuals([0, 0, 0, 0]), DRAWS), [0.25, 0.25, 0.25, 0.25], DRAWS)
    })

    it('with `different`, returns distinct individuals', () => {
        const population = new Population(3, 0, 0, () => null)
        const group = individuals([1, 100, 1])

        for (let i = 0; i < 200; i++) {
            const [a, b] = population.select(2, group, true)
            assert.notStrictEqual(a, b)
        }
    })

    it('with `different`, the second pick tracks fitness share among the rest', () => {
        const population = new Population(3, 0, 0, () => null)
        const group = individuals([6, 3, 1])
        const counts = [0, 0, 0]
        let firstWasZero = 0

        for (let i = 0; i < DRAWS; i++) {
            const [first, second] = population.select(2, group, true)
            if (first.index === 0) {
                firstWasZero++
                counts[second.index]++
            }
        }

        // Given individual 0 went first, the rest are 3 and 1: shares 3/4 and 1/4.
        assertTracks(counts.map(c => c / firstWasZero), [0, 0.75, 0.25], firstWasZero)
    })
})

describe('Population.select, tournament', () => {
    beforeEach(() => setSeed(7))

    it('picks the i-th weakest of n with probability (i^k - (i-1)^k) / n^k', () => {
        // k contestants drawn uniformly with replacement; the fittest wins. The winner is among the i weakest
        // iff all k contestants are, which has probability (i/n)^k; differencing gives the formula above.
        const n = 5
        const k = 3
        const population = new Population(n, 0, 0, () => null, {selection: 'tournament', tournamentSize: k})
        const expected = Array.from({length: n}, (_, j) => ((j + 1) ** k - j ** k) / n ** k)

        assertTracks(frequencies(population, individuals([1, 2, 3, 4, 5]), DRAWS), expected, DRAWS)
    })

    it('only depends on fitness ranks, not on scale', () => {
        const population = new Population(3, 0, 0, () => null, {selection: 'tournament', tournamentSize: 2})
        const expected = [1 / 9, 3 / 9, 5 / 9]

        assertTracks(frequencies(population, individuals([0.001, 5, 1e9]), DRAWS), expected, DRAWS)
    })

    it('with `different`, returns distinct individuals', () => {
        const population = new Population(3, 0, 0, () => null, {selection: 'tournament', tournamentSize: 3})
        const group = individuals([1, 100, 1])

        for (let i = 0; i < 200; i++) {
            const [a, b] = population.select(2, group, true)
            assert.notStrictEqual(a, b)
        }
    })

    it('rejects an unknown scheme', () => {
        assert.throws(() => new Population(3, 0, 0, () => null, {selection: 'lottery'}), /selection/)
    })
})

describe('Graveyard', () => {
    it('keeps only the most recent corpses up to its capacity', async () => {
        const {default: Graveyard} = await import('../src/evolution/graveyard.js')
        const graveyard = new Graveyard(3)

        for (let i = 1; i <= 5; i++) graveyard.addCorpse(i)

        assert.deepStrictEqual(graveyard.corpses, [3, 4, 5])
    })

    it('is twice the population size, so a long run does not keep every dead agent', () => {
        const population = new Population(4, 0, 0, () => null)

        assert.strictEqual(population.graveyard.capacity, 8)
    })
})
