// @ts-check
import {randomGaussian} from './utils.js'

/**
 * A 3D block of numbers (width x height x depth) plus one gradient per number.
 *
 * Storage: all the values live in ONE flat Float64Array, `values`, in depth-major order:
 *
 *     index(w, h, d) = (d * height + h) * width + w
 *
 * so a row (fixed d and h) is `width` consecutive numbers, and a whole depth slice is `width * height`
 * consecutive numbers. The hot loops (conv, dense, ReLU) walk `values` with this index arithmetic.
 *
 * Why flat: the old storage was nested arrays, `data[d][h]` being a separate Float64Array per row. Reading
 * one number then meant two extra pointer hops, and the rows were scattered in memory. A forward pass is
 * tens of thousands of multiply-adds, so those hops were most of its cost.
 *
 * `data[d][h]` still exists, for readability and for the code that is not speed-critical (backprop,
 * GA operators, tests): each row is a `subarray` VIEW into `values`, not a copy. Writing `data[d][h][w]`
 * writes `values[index(w, h, d)]` and the other way round. Same for `gradients` and `gradientValues`.
 */
export default class Volume {
    /** @type {number} */ width = 0
    /** @type {number} */ height = 1
    /** @type {number} */ depth = 1
    /** The numbers themselves, flat, depth-major. */
    values = new Float64Array(0)
    /** One gradient per number, same layout as `values`. */
    gradientValues = new Float64Array(0)
    /** Row views into `values`: data[d][h] is a Float64Array of length width. @type {Float64Array[][]} */
    data = []
    /** Row views into `gradientValues`. @type {Float64Array[][]} */
    gradients = []

    /**
     * @param {number | number[] | number[][] | number[][][] | Float64Array | Float64Array[]} width a size, or the
     *   values themselves: [w], [d][w] (height 1) or [d][h][w]
     * @param {number} [height]
     * @param {number} [depth]
     * @param {number} [defaultValue] fill value; when omitted the values are random, N(0, 1 / size)
     */
    constructor(width, height, depth, defaultValue) {
        if (typeof width === 'number') {
            this.width = width
            this.height = height || 1
            this.depth = depth || 1
            this.allocate()
            const values = this.values

            if (typeof defaultValue !== 'undefined') {
                if (defaultValue !== 0) values.fill(defaultValue)
            } else {
                // LeCun init: variance 1 / fanIn keeps a weighted sum of `size` unit inputs at unit scale.
                const scale = Math.sqrt(1.0 / values.length)

                for (let i = 0; i < values.length; i++) {
                    values[i] = randomGaussian(0, scale)
                }
            }

            return
        }

        // Normalize the three accepted array shapes to [d][h][w].
        const nested = /** @type {any} */ (width)
        let rows

        if (!isArrayLike(nested[0])) {
            rows = [[nested]]
        } else if (!isArrayLike(nested[0][0])) {
            rows = nested.map((/** @type {any} */ row) => [row])
        } else {
            rows = nested
        }

        this.depth = rows.length
        this.height = rows[0].length
        this.width = rows[0][0].length
        this.allocate()

        for (let d = 0; d < this.depth; d++) {
            for (let h = 0; h < this.height; h++) {
                this.data[d][h].set(rows[d][h])
            }
        }
    }

    /**
     * Allocates the flat buffers and the row views over them.
     * @private
     */
    allocate() {
        const size = this.width * this.height * this.depth

        this.values = new Float64Array(size)
        this.gradientValues = new Float64Array(size)
        this.data = []
        this.gradients = []

        for (let d = 0; d < this.depth; d++) {
            this.data.push([])
            this.gradients.push([])

            for (let h = 0; h < this.height; h++) {
                const start = (d * this.height + h) * this.width

                this.data[d].push(this.values.subarray(start, start + this.width))
                this.gradients[d].push(this.gradientValues.subarray(start, start + this.width))
            }
        }
    }

    getShape() {
        return [this.width, this.height, this.depth]
    }

    /** @param {number} w @param {number} h @param {number} d */
    index(w, h, d) {
        return (d * this.height + h) * this.width + w
    }

    /** @param {number} w @param {number} h @param {number} d */
    get(w, h, d) {
        return this.values[this.index(w, h, d)]
    }

    /** @param {number} w @param {number} h @param {number} d @param {number} value */
    set(w, h, d, value) {
        this.values[this.index(w, h, d)] = value
    }

    /** @param {number} w @param {number} h @param {number} d @param {number} value */
    increment(w, h, d, value) {
        this.values[this.index(w, h, d)] += value
    }

    zeroValues() {
        this.values.fill(0)
    }

    /**
     * Zeroes the gradients through the row views, not `gradientValues`: a test (or a caller) may have
     * swapped a row of `gradients` for its own array, and that row must be zeroed too.
     */
    zeroGradients() {
        for (const plane of this.gradients) {
            for (const row of plane) {
                row.fill(0)
            }
        }
    }

    /**
     * Deep copy of the values. Gradients start at zero: they belong to one backward pass, not to the genes.
     */
    clone() {
        const copy = new Volume(this.width, this.height, this.depth, 0.0)

        copy.values.set(this.values)

        return copy
    }

    /** @returns {number[][][]} plain nested arrays, [d][h][w] */
    toArray() {
        return this.data.map(plane => plane.map(row => Array.from(row)))
    }
}

/** @param {unknown} value */
function isArrayLike(value) {
    return Array.isArray(value) || value instanceof Float64Array
}
