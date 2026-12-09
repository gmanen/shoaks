// @ts-check
/** Small numeric helpers matching the p5 functions the simulation used to call. */

/**
 * Linearly re-map `value` from [start1, stop1] to [start2, stop2].
 * @param {number} value
 * @param {number} start1
 * @param {number} stop1
 * @param {number} start2
 * @param {number} stop2
 * @param {boolean} [withinBounds] clamp the result to [start2, stop2]
 */
export const map = (value, start1, stop1, start2, stop2, withinBounds = false) => {
    const mapped = (value - start1) / (stop1 - start1) * (stop2 - start2) + start2

    if (!withinBounds) return mapped

    return start2 < stop2 ? constrain(mapped, start2, stop2) : constrain(mapped, stop2, start2)
}

/**
 * @param {number} value
 * @param {number} low
 * @param {number} high
 */
export const constrain = (value, low, high) => Math.max(Math.min(value, high), low)

/**
 * @param {number} x1
 * @param {number} y1
 * @param {number} x2
 * @param {number} y2
 */
export const dist = (x1, y1, x2, y2) => Math.hypot(x2 - x1, y2 - y1)

/** @param {number} degrees */
export const radians = (degrees) => degrees * Math.PI / 180
