// @ts-check
/**
 * Frame timings for the page: how long the simulation step and the drawing take, averaged over the last frames.
 *
 * Roadmap task 13 asks whether drawing is a real share of a frame. If it stays under ~20%, swapping p5 for a
 * faster renderer cannot win much: even free drawing would leave 80% of the frame. These numbers answer that,
 * on the page and in `yarn bench:render`.
 *
 * What is measured: JavaScript time around the calls (performance.now before and after). The browser turns the
 * canvas commands into pixels later, at its own paint, so part of the drawing cost shows up only in the time
 * between frames (`frameMs`), not in `drawMs`.
 */

/**
 * A mean over the last `size` values, kept in a ring buffer so adding one is O(1).
 * @param {number} size
 */
export const rollingMean = size => {
    const values = new Float64Array(size)
    let count = 0
    let next = 0
    let sum = 0

    return {
        /** @param {number} value */
        add(value) {
            if (count === size) sum -= values[next]
            else count++
            values[next] = value
            sum += value
            next = (next + 1) % size
        },
        /** NaN until the first value */
        mean: () => count ? sum / count : NaN,
        count: () => count,
    }
}

/** @param {number} [size] how many frames each mean covers */
export const createFrameTimer = (size = 60) => {
    const step = rollingMean(size)
    const draw = rollingMean(size)
    const frame = rollingMean(size)
    let lastFrameStart = NaN

    return {
        /** @param {number} now performance.now() at the start of a frame */
        frameStart(now) {
            if (!Number.isNaN(lastFrameStart)) frame.add(now - lastFrameStart)
            lastFrameStart = now
        },
        /** @param {number} ms */
        addStep: ms => step.add(ms),
        /** @param {number} ms all the drawing of one frame, every canvas */
        addDraw: ms => draw.add(ms),
        summary() {
            const stepMs = step.mean()
            const drawMs = draw.mean()
            return {
                stepMs,
                drawMs,
                frameMs: frame.mean(),
                // Share of the frame's JavaScript work that goes to drawing
                drawShare: drawMs / (stepMs + drawMs),
                frames: frame.count(),
            }
        },
    }
}

/** @param {ReturnType<ReturnType<typeof createFrameTimer>['summary']>} summary */
export const formatTimings = ({stepMs, drawMs, frameMs, drawShare}) => Number.isNaN(frameMs) ? '' :
    `Step ${stepMs.toFixed(1)} ms · draw ${drawMs.toFixed(1)} ms (${Math.round(drawShare * 100)}% of the work)` +
    ` · ${frameMs.toFixed(1)} ms per frame (${Math.round(1000 / frameMs)} fps)`
