// @ts-check
import {rayCount} from '../motile/sighted.js'

/**
 * Every tunable of the simulation, with its default. The browser page builds one control per entry of
 * `paramSpecs` below; the headless runner overrides them from the command line (`yarn sim --param name=value`).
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
    /** Scale of one weight's mutation, see Brain.mutate; 1 is the historical value */
    shoakMutationStrength: 1,
    foishMutationStrength: 1,
    shoakReproductionRate: 0.1,
    foishReproductionRate: 0.1,
    shoakHungerRate: 0.08,

    /** How parents are picked: 'roulette' (fitness-proportionate) or 'tournament' (best of `tournamentSize`) */
    selection: 'roulette',
    /** Contestants per tournament; higher means stronger selection pressure */
    tournamentSize: 3,
    /** Share of births that mix two parents' brains (crossover); the others clone one parent */
    crossoverShare: 0.5,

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

    /** Brain size, see the Brain constructor. The defaults are the shape every brain had before they were settings. */
    shoakConvLayers: 3,
    shoakConvKernels: 10,
    shoakHiddenNeurons: 12,
    foishConvLayers: 3,
    foishConvKernels: 10,
    foishHiddenNeurons: 12,

    /**
     * How foishes steer. Each mode has its own brain shape, so changing it means a new world.
     * - 'flock': boids only (separation, alignment, cohesion), no brain. The baseline.
     * - 'hybrid': the brain sees shoaks and foishes, sets the three flock weights and adds one steer.
     * - 'brain': the brain alone steers; does schooling emerge under shoak pressure?
     */
    foishMode: 'hybrid',
    /** Ticks between two thinks of a foish brain (hybrid and brain modes); it keeps its last decision in between */
    foishThinkInterval: 5,
    /** Shoaks look and think every N ticks and keep their last decision in between; 1 = every tick */
    shoakThinkInterval: 1,
}

/** @typedef {typeof defaults} Params */

/**
 * @typedef {object} ParamSpec How the page shows one parameter.
 * @property {string} label
 * @property {string} group heading of the page section it sits in, see `paramGroups`
 * @property {string} [help] one line under the control
 * @property {string} [unit] shown after the value
 * @property {number} [min] slider range, for numbers. The page's range only: the command line accepts any value.
 * @property {number} [max]
 * @property {number} [step]
 * @property {readonly string[]} [choices] allowed values of a string parameter
 * @property {boolean} [advanced] in the collapsed "Advanced" part of its group
 * @property {Partial<Record<keyof Params, unknown | unknown[]>>} [requires] the control only matters when every
 *   listed parameter has that value (or one of the values of an array); otherwise the page greys it out
 */

const FOISH_BRAIN = {foishMode: ['hybrid', 'brain']}

/** Section headings of the page, in order */
export const paramGroups = Object.freeze(['World', 'Evolution', 'Shoaks', 'Shoak brain', 'Foishes', 'Foish brain'])

/**
 * One entry per parameter, in page order inside each group. `test/params.test.js` checks that every default has
 * a spec and sits on a slider stop, so the page and this file cannot drift apart again.
 * @type {Readonly<Record<keyof Params, ParamSpec>>}
 */
export const paramSpecs = Object.freeze({
    frenzySize: {group: 'World', label: 'Shoaks', min: 1, max: 100, step: 1,
        help: 'Shoak population. Every shoak brain thinks every tick, so this is the main cost of a frame.'},
    schoolSize: {group: 'World', label: 'Foishes per shoak', min: 1, max: 20, step: 1},
    width: {group: 'World', label: 'Width', unit: 'px', min: 600, max: 2000, step: 100, advanced: true},
    height: {group: 'World', label: 'Height', unit: 'px', min: 300, max: 1200, step: 100, advanced: true},
    padding: {group: 'World', label: 'Wall margin', unit: 'px', min: 0, max: 50, step: 5, advanced: true,
        help: 'Distance from the walls at which agents get pushed back.'},
    sightOcclusion: {group: 'World', label: 'Occlusion',
        help: 'Rays stop at the first thing they hit, so a foish can hide behind its school. Applies to every eye with two channels.'},

    selection: {group: 'Evolution', label: 'Selection', choices: ['roulette', 'tournament'],
        help: 'Roulette: picked in proportion to fitness. Tournament: best of a few drawn at random, by rank only.'},
    tournamentSize: {group: 'Evolution', label: 'Tournament size', min: 2, max: 10, step: 1,
        requires: {selection: 'tournament'}, help: 'Contestants per tournament. More means stronger selection pressure.'},
    crossoverShare: {group: 'Evolution', label: 'Crossover share', min: 0, max: 1, step: 0.05,
        help: 'Share of births that mix two parents\' brains; the others clone one parent.'},
    shoakReproductionRate: {group: 'Evolution', label: 'Shoak reproduction rate', unit: '%', min: 0, max: 5, step: 0.05,
        help: 'Chance per empty shoak slot per tick that a new shoak is born.'},
    shoakMutationRate: {group: 'Evolution', label: 'Shoak mutation rate', unit: '%', min: 0, max: 50, step: 1,
        help: 'Chance for each weight of a newborn\'s brain to mutate.'},
    shoakMutationStrength: {group: 'Evolution', label: 'Shoak mutation strength', min: 0.1, max: 3, step: 0.1,
        help: 'Size of one mutation; 1 adds noise of sd 1 / sqrt(weights in the layer).'},
    foishReproductionRate: {group: 'Evolution', label: 'Foish reproduction rate', unit: '%', min: 0, max: 5, step: 0.05,
        help: 'Chance per empty foish slot per tick that a new foish is born.'},
    foishMutationRate: {group: 'Evolution', label: 'Foish mutation rate', unit: '%', min: 0, max: 50, step: 1,
        requires: FOISH_BRAIN},
    foishMutationStrength: {group: 'Evolution', label: 'Foish mutation strength', min: 0.1, max: 3, step: 0.1,
        requires: FOISH_BRAIN},

    shoakSightRadius: {group: 'Shoaks', label: 'Sight radius', unit: 'px', min: 50, max: 600, step: 25},
    shoakFov: {group: 'Shoaks', label: 'Field of view', unit: '°', min: 10, max: 360, step: 5},
    shoakResolution: {group: 'Shoaks', label: 'Rays per degree', min: 0.1, max: 2, step: 0.1,
        help: 'More rays see finer detail, and make the brain bigger and slower.'},
    shoakSeesShoaks: {group: 'Shoaks', label: 'Shoaks see other shoaks',
        help: 'A second eye channel for rivals, next to the one for foishes.'},
        shoakHungerRate: {group: 'Shoaks', label: 'Hunger rate', min: 0.01, max: 0.2, step: 0.01,
        help: 'Mass lost per tick. Higher starves shoaks faster.'},
    shoakMemory: {group: 'Shoaks', label: 'Memory',
        help: 'The brain also gets its last outputs and the time since it last saw a foish.'},
    shoakMemoryTicks: {group: 'Shoaks', label: 'Memory time constant', unit: 'ticks', min: 10, max: 500, step: 10,
        advanced: true, requires: {shoakMemory: true}, help: 'Ticks for the "time since I saw a foish" input to reach 63%.'},
    shoakSmell: {group: 'Shoaks', label: 'Smell',
        help: 'Two nostrils sample a foish-density field ahead of the head, left and right.'},
    shoakSmellRadius: {group: 'Shoaks', label: 'Smell radius', unit: 'px', min: 100, max: 1200, step: 50,
        advanced: true, requires: {shoakSmell: true}},
    shoakSmellCellSize: {group: 'Shoaks', label: 'Smell grid cell', unit: 'px', min: 10, max: 200, step: 10,
        advanced: true, requires: {shoakSmell: true}},
    shoakNostrilAngle: {group: 'Shoaks', label: 'Nostril angle', unit: '°', min: 0, max: 90, step: 5,
        advanced: true, requires: {shoakSmell: true}},
    shoakNostrilDistance: {group: 'Shoaks', label: 'Nostril distance', unit: 'px', min: 0, max: 150, step: 10,
        advanced: true, requires: {shoakSmell: true}},

    shoakThinkInterval: {group: 'Shoak brain', label: 'Think every', unit: 'ticks', min: 1, max: 10, step: 1,
        help: 'A shoak keeps its last speed and turn in between. Higher is cheaper (more shoaks) but reacts later.'},
    shoakConvLayers: {group: 'Shoak brain', label: 'Conv layers', min: 1, max: 3, step: 1,
        help: 'Each layer widens the patterns the eye picks up by 2 rays.'},
    shoakConvKernels: {group: 'Shoak brain', label: 'Kernels per conv layer', min: 1, max: 30, step: 1,
        help: 'How many kinds of pattern the eye tells apart. Cost grows with its square: a 90-ray brain takes about 0.14 ms at 5, 0.6 ms at 10, 1.9 ms at 20.'},
    shoakHiddenNeurons: {group: 'Shoak brain', label: 'Hidden neurons', min: 1, max: 50, step: 1,
        help: 'Neurons of the dense layer that turns what is seen (plus hunger, memory, smell) into speed and turn.'},

    foishMode: {group: 'Foishes', label: 'Foish mode', choices: ['flock', 'hybrid', 'brain'],
        help: 'Flock: boids only, no brain. Hybrid: the brain tunes the flocking and adds a steer. Brain: the brain alone steers.'},
    foishThinkInterval: {group: 'Foishes', label: 'Think every', unit: 'ticks', min: 1, max: 30, step: 1,
        requires: FOISH_BRAIN, help: 'A foish keeps its last decision in between, which keeps big schools cheap.'},

    foishSightRadius: {group: 'Foishes', label: 'Sight radius', unit: 'px', min: 50, max: 600, step: 25, requires: FOISH_BRAIN},
    foishFov: {group: 'Foishes', label: 'Field of view', unit: '°', min: 10, max: 360, step: 5, requires: FOISH_BRAIN},
    foishResolution: {group: 'Foishes', label: 'Rays per degree', min: 0.05, max: 1, step: 0.05, requires: FOISH_BRAIN},

    foishConvLayers: {group: 'Foish brain', label: 'Conv layers', min: 1, max: 3, step: 1, requires: FOISH_BRAIN},
    foishConvKernels: {group: 'Foish brain', label: 'Kernels per conv layer', min: 1, max: 30, step: 1, requires: FOISH_BRAIN},
    foishHiddenNeurons: {group: 'Foish brain', label: 'Hidden neurons', min: 1, max: 50, step: 1, requires: FOISH_BRAIN},
})

/**
 * Allowed values of the string parameters, so a typo on the command line fails loudly instead of silently
 * running some other mode.
 * @type {Partial<Record<keyof Params, readonly string[]>>}
 */
export const paramChoices = Object.freeze(Object.fromEntries(
    Object.entries(paramSpecs).filter(([, spec]) => spec.choices).map(([name, spec]) => [name, spec.choices])
))

/** @type {Readonly<Params>} */
export const defaultParams = Object.freeze(defaults)

/**
 * Does `name` matter with these params? False when a parameter it `requires` has another value (the tournament
 * size under roulette selection, foish sight in flock mode...).
 * @param {keyof Params} name
 * @param {Params} params
 */
export const paramApplies = (name, params) => Object.entries(paramSpecs[name].requires ?? {}).every(([other, wanted]) =>
    Array.isArray(wanted) ? wanted.includes(params[/** @type {keyof Params} */ (other)]) : params[/** @type {keyof Params} */ (other)] === wanted
)

/**
 * Each conv layer reads 3 neighbouring values and outputs one fewer on each side, so the eye needs at least
 * 2 x layers + 1 rays to leave anything for the dense layer.
 * @param {Params} params
 */
const checkRayCounts = params => {
    const eyes = [['shoak', params.shoakFov, params.shoakResolution, params.shoakConvLayers]]
    if (params.foishMode !== 'flock') eyes.push(['foish', params.foishFov, params.foishResolution, params.foishConvLayers])

    for (const [species, fov, resolution, layers] of eyes) {
        const rays = rayCount(Number(fov), Number(resolution))
        const needed = 2 * Number(layers) + 1
        if (rays < needed) {
            throw new Error(`A ${species} eye with ${fov}° at ${resolution} rays per degree has ${rays} rays; ${layers} conv layers need at least ${needed}`)
        }
    }
}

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

    const params = /** @type {Params} */ (resolved)
    checkRayCounts(params)

    return params
}
