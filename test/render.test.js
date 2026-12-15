import assert from 'node:assert'
import {describe, it} from 'node:test'
import {hsbToRgb} from '../src/render/color.js'
import {createFrameTimer, formatTimings, rollingMean} from '../src/render/timing.js'

const close = (actual, expected) => {
    for (let i = 0; i < 3; i++) {
        assert.ok(Math.abs(actual[i] - expected[i]) < 1e-9, `${actual} != ${expected}`)
    }
}

describe('hsbToRgb', () => {
    it('maps the primary and secondary hues at full saturation and brightness', () => {
        close(hsbToRgb(0, 100, 100), [255, 0, 0])
        close(hsbToRgb(60, 100, 100), [255, 255, 0])
        close(hsbToRgb(120, 100, 100), [0, 255, 0])
        close(hsbToRgb(180, 100, 100), [0, 255, 255])
        close(hsbToRgb(240, 100, 100), [0, 0, 255])
        close(hsbToRgb(300, 100, 100), [255, 0, 255])
    })

    it('gives greys without saturation and black without brightness', () => {
        close(hsbToRgb(123, 0, 50), [127.5, 127.5, 127.5])
        close(hsbToRgb(123, 100, 0), [0, 0, 0])
    })

    it('wraps hues outside [0, 360)', () => {
        close(hsbToRgb(360 + 30, 100, 80), hsbToRgb(30, 100, 80))
        close(hsbToRgb(-30, 100, 80), hsbToRgb(330, 100, 80))
    })

    it('matches a hand-computed mid-sector colour', () => {
        // hue 210 is halfway through the cyan-to-blue sector: blue full, green half, red at the minimum
        close(hsbToRgb(210, 100, 80), [0, 102, 204])
    })
})

describe('frame timings', () => {
    it('keeps the mean of the last values only', () => {
        const mean = rollingMean(3)
        assert.ok(Number.isNaN(mean.mean()))
        for (const value of [1, 2, 3]) mean.add(value)
        assert.strictEqual(mean.mean(), 2)
        mean.add(10) // drops the 1
        assert.strictEqual(mean.mean(), 5)
        assert.strictEqual(mean.count(), 3)
    })

    it('splits a frame into step and draw, and times frames between two starts', () => {
        const timer = createFrameTimer(10)
        timer.frameStart(0)
        timer.addStep(12)
        timer.addDraw(4)
        timer.frameStart(20)
        const summary = timer.summary()
        assert.strictEqual(summary.frameMs, 20)
        assert.strictEqual(summary.drawShare, 0.25)
        assert.match(formatTimings(summary), /Step 12\.0 ms · draw 4\.0 ms \(25% of the work\) · 20\.0 ms per frame \(50 fps\)/)
    })
})
