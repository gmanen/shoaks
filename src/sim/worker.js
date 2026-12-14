// @ts-check
/**
 * The simulation's own thread (roadmap task 15).
 *
 * Browsers stop sending animation frames to a hidden tab, and the page used to run one world tick per frame,
 * so a run froze as soon as you switched tabs. Here the World lives in a Web Worker: a separate JavaScript
 * thread with no access to the page, that keeps running on its own timers while the tab is hidden. The page
 * only draws. It asks for a snapshot (src/sim/snapshot.js) once per frame and gets the latest state back.
 *
 * Messages from the page:
 *   {type: 'init', params, seed, debug}  build a new World; answers {type: 'init', seed, width, height} or
 *                                        {type: 'init', error} (the running world is kept)
 *   {type: 'speed', fullSpeed}           paced at 60 ticks/s, or as fast as the machine goes
 *   {type: 'snapshot', pov}              answers {type: 'snapshot', snapshot, stepMs, ticksPerSecond}
 *   {type: 'chart', which}               answers {type: 'chart', chart} (see chartData)
 * And unasked: {type: 'crash', message} if a tick throws; the worker stops ticking.
 *
 * The World is the same code as in `yarn sim`, stepped the same way, so a seed replays the same run here.
 */
import World from './world.js'
import {takeSnapshot, chartData} from './snapshot.js'
import {ticksOwed, msUntilNextTick, MAX_BATCH, SLICE_MS} from './pacing.js'
import {rollingMean} from '../core/rolling-mean.js'

const scope = /** @type {any} */ (globalThis)

/** @type {World | null} */
let world = null
let fullSpeed = false
let crashed = false

/** The paced clock: when it (re)started and how many ticks it has run since */
let clockStart = 0
let clockTicks = 0

/** @type {ReturnType<typeof setTimeout> | null} */
let timeout = null

const stepTime = rollingMean(60)

/** Ticks per second, measured over windows of at least a second */
let rateWindowStart = performance.now()
let rateWindowTick = 0
let ticksPerSecond = 0

/**
 * A full-speed slice ends with a message to ourselves rather than setTimeout(0): browsers stretch nested zero
 * timers to 4 ms, which would idle the worker a quarter of the time. A message is handled right after any
 * message already queued from the page, so requests still get through between slices.
 */
const yieldChannel = new MessageChannel()
yieldChannel.port1.onmessage = () => run()

const stepOnce = () => {
    const current = /** @type {World} */ (world)
    const start = performance.now()
    current.step()
    stepTime.add(performance.now() - start)
}

const restartClock = () => {
    clockStart = performance.now()
    clockTicks = 0
}

const schedule = () => {
    if (timeout !== null) clearTimeout(timeout)
    timeout = null

    if (!world || crashed) return

    if (fullSpeed) {
        yieldChannel.port2.postMessage(null)
    } else {
        timeout = setTimeout(run, msUntilNextTick(performance.now(), clockStart, clockTicks))
    }
}

function run() {
    timeout = null
    if (!world || crashed) return

    try {
        if (fullSpeed) {
            const end = performance.now() + SLICE_MS
            do stepOnce()
            while (performance.now() < end)
        } else {
            const owed = ticksOwed(performance.now(), clockStart, clockTicks)
            // Too slow for 60 ticks/s: run one batch and forget the rest of the debt
            const fallenBehind = owed > MAX_BATCH

            for (let i = 0; i < Math.min(owed, MAX_BATCH); i++) stepOnce()

            if (fallenBehind) restartClock()
            else clockTicks += owed
        }
    } catch (error) {
        crashed = true
        scope.postMessage({type: 'crash', message: error instanceof Error ? error.message : String(error)})
        return
    }

    schedule()
}

const measureRate = () => {
    const now = performance.now()
    const current = /** @type {World} */ (world)

    if (now - rateWindowStart >= 1000) {
        ticksPerSecond = (current.tick - rateWindowTick) * 1000 / (now - rateWindowStart)
        rateWindowStart = now
        rateWindowTick = current.tick
    }
}

scope.onmessage = (/** @type {MessageEvent} */ event) => {
    const message = event.data

    switch (message.type) {
        case 'init': {
            try {
                world = new World(message.params, {seed: message.seed, debug: message.debug})
            } catch (error) {
                scope.postMessage({type: 'init', error: error instanceof Error ? error.message : String(error)})
                return
            }

            crashed = false
            restartClock()
            rateWindowStart = performance.now()
            rateWindowTick = 0
            ticksPerSecond = 0
            scope.postMessage({type: 'init', seed: world.seed, width: world.params.width, height: world.params.height})
            schedule()
            break
        }
        case 'speed':
            fullSpeed = message.fullSpeed
            restartClock()
            schedule()
            break
        case 'snapshot': {
            if (!world) return
            measureRate()
            const snapshot = takeSnapshot(world, {pov: message.pov})
            // Transfer, not copy: the page receives these buffers and the worker's copies become empty
            scope.postMessage({type: 'snapshot', snapshot, stepMs: stepTime.mean(), ticksPerSecond},
                [snapshot.shoaks.buffer, snapshot.foishes.buffer])
            break
        }
        case 'chart':
            if (world) scope.postMessage({type: 'chart', chart: chartData(world, message.which)})
            break
    }
}
