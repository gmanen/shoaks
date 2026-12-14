// @ts-check
/**
 * How many ticks the simulation worker runs each time it wakes up.
 *
 * The page used to run one tick per animation frame, so a run went at the screen's ~60 ticks per second and
 * stopped whenever the browser stopped sending frames (a hidden tab). The worker keeps its own clock instead:
 *
 * - Paced: 60 ticks per second of wall time, like before. The worker counts the ticks it owes since it started
 *   and runs that many. Timers are late by a few ms, so counting what is owed (rather than "one tick per
 *   wake-up") keeps the average right. If ticks take longer than 1/60 s, it falls behind; rather than piling up a
 *   debt and then racing to repay it, the debt is capped at `maxBatch` ticks and the clock restarts.
 * - Full speed: as many ticks as fit in a short time slice, then a pause so the worker can read the page's
 *   messages (a new snapshot request, new settings) between slices.
 */

export const TICKS_PER_SECOND = 60
/** Most ticks one wake-up runs when paced, so a slow world doesn't freeze the worker's messages for long */
export const MAX_BATCH = 4
/** Length of one full-speed slice, in ms: short enough that the page's requests are answered within a frame */
export const SLICE_MS = 12

/**
 * Ticks owed at `now` by a paced clock that started at `startMs` and has run `ticksDone` ticks since.
 * @param {number} now ms
 * @param {number} startMs ms
 * @param {number} ticksDone
 * @param {number} [ticksPerSecond]
 */
export const ticksOwed = (now, startMs, ticksDone, ticksPerSecond = TICKS_PER_SECOND) =>
    Math.max(0, Math.floor((now - startMs) * ticksPerSecond / 1000) - ticksDone)

/** ms until a paced clock owes its next tick */
export const msUntilNextTick = (/** @type {number} */ now, /** @type {number} */ startMs, /** @type {number} */ ticksDone,
    ticksPerSecond = TICKS_PER_SECOND) =>
    Math.max(0, startMs + (ticksDone + 1) * 1000 / ticksPerSecond - now)
