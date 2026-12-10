// @ts-check
/**
 * A coarse map of where the foishes are, for shoaks to smell.
 *
 * Every tick the world drops each foish into a cell of a grid (cells of `cellSize` px), then spreads each
 * cell's count over its neighbours within `radius` px with a cone-shaped kernel: weight 1 at distance 0,
 * falling linearly to 0 at `radius`. The result, `field`, is a smooth "scent" that is strongest in the middle
 * of a school and fades with distance, like a smell diffusing in water. A shoak samples it at two nostrils
 * (`sample`), and the difference between them points up the gradient, towards more fish.
 *
 * Why a grid and not "distance to every foish": sampling the grid is O(1) per nostril, and rebuilding it is
 * O(foishes + occupied cells × kernel cells), whatever the number of shoaks. With 150 foishes, 50 px cells
 * and a 300 px radius that is a few thousand additions per tick, far less than one brain forward pass.
 */
export default class ScentGrid {
    /**
     * @param {number} width world width in px
     * @param {number} height world height in px
     * @param {number} cellSize side of a cell in px
     * @param {number} radius distance in px at which a foish stops being smelt
     */
    constructor(width, height, cellSize, radius) {
        this.cellSize = cellSize
        this.radius = radius
        this.cols = Math.max(1, Math.ceil(width / cellSize))
        this.rows = Math.max(1, Math.ceil(height / cellSize))
        /** Foishes per cell, rebuilt each tick */
        this.counts = new Float64Array(this.cols * this.rows)
        /** Smoothed scent per cell (value at the cell centre) */
        this.field = new Float64Array(this.cols * this.rows)

        // The kernel never changes, so list its offsets and weights once. Distances are between cell centres.
        /** @type {{dc: number, dr: number, weight: number}[]} */
        this.kernel = []
        const reach = Math.floor(radius / cellSize)
        for (let dr = -reach; dr <= reach; dr++) {
            for (let dc = -reach; dc <= reach; dc++) {
                const distance = Math.hypot(dc, dr) * cellSize
                if (distance < radius) {
                    this.kernel.push({dc, dr, weight: 1 - distance / radius})
                }
            }
        }
    }

    /**
     * Recount and re-spread the scent.
     * @param {Iterable<{position: {x: number, y: number}}>} foishes
     */
    rebuild(foishes) {
        const {cols, rows, counts, field, cellSize, kernel} = this
        counts.fill(0)
        field.fill(0)

        for (const foish of foishes) {
            const col = Math.min(cols - 1, Math.max(0, Math.floor(foish.position.x / cellSize)))
            const row = Math.min(rows - 1, Math.max(0, Math.floor(foish.position.y / cellSize)))
            counts[row * cols + col]++
        }

        // Scatter: each occupied cell adds its count × weight to every cell in reach. Most cells are empty,
        // so this is much cheaper than gathering over the whole kernel for every cell.
        for (let row = 0; row < rows; row++) {
            for (let col = 0; col < cols; col++) {
                const count = counts[row * cols + col]
                if (count === 0) continue

                for (const {dc, dr, weight} of kernel) {
                    const c = col + dc
                    const r = row + dr
                    if (c < 0 || c >= cols || r < 0 || r >= rows) continue
                    field[r * cols + c] += count * weight
                }
            }
        }
    }

    /**
     * Scent at any point, interpolated bilinearly between the four nearest cell centres so it changes smoothly
     * as a shoak moves (with the raw cell value, both nostrils would often read the same cell and the gradient
     * would jump at cell borders). Points outside the world read the nearest edge.
     * @param {number} x
     * @param {number} y
     * @returns {number}
     */
    sample(x, y) {
        const {cols, rows, field, cellSize} = this
        // Position in "cell centre" coordinates: centre of cell (c, r) is at (c, r).
        const gx = Math.min(cols - 1, Math.max(0, x / cellSize - 0.5))
        const gy = Math.min(rows - 1, Math.max(0, y / cellSize - 0.5))
        const c0 = Math.floor(gx)
        const r0 = Math.floor(gy)
        const c1 = Math.min(cols - 1, c0 + 1)
        const r1 = Math.min(rows - 1, r0 + 1)
        const tx = gx - c0
        const ty = gy - r0

        const top = field[r0 * cols + c0] * (1 - tx) + field[r0 * cols + c1] * tx
        const bottom = field[r1 * cols + c0] * (1 - tx) + field[r1 * cols + c1] * tx

        return top * (1 - ty) + bottom * ty
    }
}
