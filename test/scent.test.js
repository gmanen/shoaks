// @ts-check
import assert from 'node:assert'
import {describe, it} from 'node:test'
import ScentGrid from '../src/sim/scent.js'

/** @param {number} x @param {number} y */
const foish = (x, y) => ({position: {x, y}})

describe('ScentGrid', () => {
    it('counts foishes per cell, clamping the ones on the far edges', () => {
        const grid = new ScentGrid(200, 100, 50, 10)
        grid.rebuild([foish(10, 10), foish(40, 20), foish(60, 70), foish(200, 100)])

        assert.strictEqual(grid.cols, 4)
        assert.strictEqual(grid.rows, 2)
        assert.deepStrictEqual([...grid.counts], [2, 0, 0, 0, 0, 1, 0, 1])
    })

    it('spreads each count with a cone: weight 1 - distance / radius between cell centres', () => {
        // 5 x 5 cells of 10 px, radius 25 px: reaches 2 cells straight, diagonal neighbours at 14.1 px.
        const grid = new ScentGrid(50, 50, 10, 25)
        grid.rebuild([foish(25, 25), foish(26, 24)])
        const at = (/** @type {number} */ c, /** @type {number} */ r) => grid.field[r * grid.cols + c]

        assert.strictEqual(at(2, 2), 2)
        assert.ok(Math.abs(at(3, 2) - 2 * (1 - 10 / 25)) < 1e-12)
        assert.ok(Math.abs(at(3, 3) - 2 * (1 - Math.SQRT2 * 10 / 25)) < 1e-12)
        assert.ok(Math.abs(at(4, 2) - 2 * (1 - 20 / 25)) < 1e-12)
        // (4, 4) is 28.3 px away, past the radius
        assert.strictEqual(at(4, 4), 0)
    })

    it('interpolates between cell centres, so the scent changes smoothly', () => {
        const grid = new ScentGrid(100, 50, 50, 60)
        grid.rebuild([foish(10, 10)])
        // Cell centres at x = 25 (value 1) and x = 75 (value 1 - 50/60); halfway between them, the mean.
        const left = grid.sample(25, 25)
        const right = grid.sample(75, 25)

        assert.strictEqual(left, 1)
        assert.ok(Math.abs(right - (1 - 50 / 60)) < 1e-12)
        assert.ok(Math.abs(grid.sample(50, 25) - (left + right) / 2) < 1e-12)
        // Outside the world reads the nearest edge
        assert.strictEqual(grid.sample(-100, -100), left)
    })

    it('rises towards a school, so the nostril closer to it smells more', () => {
        const grid = new ScentGrid(1200, 600, 50, 300)
        grid.rebuild(Array.from({length: 20}, (_, i) => foish(900 + i, 300 + i)))

        // A shoak at (600, 300) facing up (towards -y): its right nostril (+x side) is closer to the school.
        const leftNostril = grid.sample(600 - 35, 300 - 35)
        const rightNostril = grid.sample(600 + 35, 300 - 35)
        assert.ok(rightNostril > leftNostril, `${rightNostril} > ${leftNostril}`)
        assert.strictEqual(grid.sample(100, 100), 0)
    })

    it('starts from scratch at every rebuild', () => {
        const grid = new ScentGrid(100, 100, 50, 60)
        grid.rebuild([foish(10, 10)])
        grid.rebuild([])
        assert.ok(grid.field.every(v => v === 0) && grid.counts.every(v => v === 0))
    })
})
