// @ts-check
/**
 * Every tunable of the simulation, with its default. The browser UI overrides these
 * from its sliders; the headless runner overrides them from the command line.
 *
 * Rates named `*MutationRate` and `*ReproductionRate` are percentages, as shown in the UI.
 */
const defaults = {
    width: 1200,
    height: 600,
    /** Distance from the walls at which motiles get pushed back */
    padding: 10,

    /** Number of shoaks (predators) */
    frenzySize: 30,
    /** Foishes per shoak: school size = frenzySize * schoolSize */
    schoolSize: 5,

    shoakMutationRate: 10,
    foishMutationRate: 10,
    shoakReproductionRate: 0.1,
    foishReproductionRate: 0.1,
    shoakHungerRate: 0.08,

    /** How parents are picked: 'roulette' (fitness-proportionate) or 'tournament' (best of `tournamentSize`) */
    selection: 'roulette',
    /** Contestants per tournament; higher means stronger selection pressure */
    tournamentSize: 3,

    /** Unused by the current fixed brain architecture, kept for the UI */
    shoakNNComplexity: 1,
    foishNNComplexity: 1,
    shoakNNSize: 12,
    foishNNSize: 12,

    shoakSightRadius: 300,
    foishSightRadius: 200,
    /** Field of view in degrees */
    shoakFov: 90,
    foishFov: 300,
    /** Rays per degree of field of view */
    shoakResolution: 1,
    /** Foish rays per degree. 0.1 is 30 rays over 300 degrees: a 300-ray foish brain cost ~3 ms a pass */
    foishResolution: 0.1,

    /**
     * Shoaks also see other shoaks, as a second channel of their eye next to foishes (thinking foishes already
     * see both). Changes the brain shape, so it needs a new world.
     */
    shoakSeesShoaks: false,
    /**
     * Rays stop at the first thing they hit, whatever it is: what is behind it is hidden. Off, each channel sees
     * through everything else (a shoak behind a foish is still seen). Applies to every eye with more than one
     * channel: thinking foishes, and shoaks with shoakSeesShoaks.
     */
    sightOcclusion: false,

    /**
     * Short-term memory: the shoak brain also gets its previous outputs (speed, turn) and the time since it
     * last saw a foish, so its inputs keep changing while it sees nothing.
     */
    shoakMemory: false,
    /** Ticks for the "time since I saw a foish" input to reach 63% (1 - 1/e) of its 0..1 range */
    shoakMemoryTicks: 100,

    /** Smell: two nostrils sample a coarse foish-density field ahead of the head, left and right */
    shoakSmell: false,
    /**
     * Distance in px at which a foish stops being smelt. Well beyond the sight radius on purpose: smell is for
     * prey the shoak cannot see yet.
     */
    shoakSmellRadius: 600,
    /** Side of a cell of the density grid, in px */
    shoakSmellCellSize: 50,
    /** Angle of each nostril off the heading, in degrees */
    shoakNostrilAngle: 45,
    /** Distance of the nostrils from the shoak's centre, in px */
    shoakNostrilDistance: 50,

    /** Brain outputs kept per tracked shoak for the stats chart */
    shoakNNHistorySize: 400,

    /**
     * How foishes steer. Each mode has its own brain shape, so changing it means a new world.
     * - 'flock': boids only (separation, alignment, cohesion), no brain. The baseline.
     * - 'hybrid': the brain sees shoaks and foishes, sets the three flock weights and adds one steer.
     * - 'brain': the brain alone steers; does schooling emerge under shoak pressure?
     */
    foishMode: 'hybrid',
    /** Ticks between two thinks of a foish brain (hybrid and brain modes); it keeps its last decision in between */
    foishThinkInterval: 5,
}

/**
 * Allowed values of the string parameters, so a typo on the command line fails loudly instead of silently
 * running some other mode.
 * @type {Partial<Record<keyof typeof defaults, readonly string[]>>}
 */
export const paramChoices = Object.freeze({
    selection: ['roulette', 'tournament'],
    foishMode: ['flock', 'hybrid', 'brain'],
})

/** @typedef {typeof defaults} Params */

/** @type {Readonly<Params>} */
export const defaultParams = Object.freeze(defaults)

/**
 * Merge overrides into the defaults, coercing numeric strings (from the UI or CLI) to numbers.
 * @param {Partial<Record<keyof Params, unknown>>} [overrides]
 * @returns {Params}
 */
export const resolveParams = (overrides = {}) => {
    /** @type {Record<string, unknown>} */
    const resolved = {...defaultParams}

    for (const [key, value] of Object.entries(overrides)) {
        if (!(key in defaultParams)) {
            throw new Error(`Unknown simulation parameter "${key}"`)
        }

        if (value === undefined || value === null) continue

        const defaultValue = /** @type {Record<string, unknown>} */ (defaultParams)[key]
        if (typeof defaultValue === 'number') {
            const number = Number(value)
            if (!Number.isFinite(number)) throw new Error(`Parameter "${key}" must be a number, got ${String(value)}`)
            resolved[key] = number
        } else if (typeof defaultValue === 'boolean') {
            resolved[key] = value === true || value === 'true' || value === 1 || value === '1'
        } else {
            const choices = paramChoices[/** @type {keyof Params} */ (key)]
            if (choices && !choices.includes(String(value))) {
                throw new Error(`Parameter "${key}" must be one of ${choices.join(', ')}, got ${String(value)}`)
            }
            resolved[key] = value
        }
    }

    return /** @type {Params} */ (resolved)
}
