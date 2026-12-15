// @ts-check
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
