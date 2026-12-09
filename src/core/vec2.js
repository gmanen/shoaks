// @ts-check
import {random} from './random.js'

/**
 * Minimal mutable 2D vector, a from-scratch stand-in for the parts of p5.Vector the
 * simulation uses. Instance methods mutate and return `this` so calls chain like p5.
 */
export default class Vec2 {
    /**
     * @param {number} [x]
     * @param {number} [y]
     */
    constructor(x = 0, y = 0) {
        this.x = x
        this.y = y
    }

    /**
     * Unit vector pointing at `angle`, scaled to `length`.
     * @param {number} angle radians
     * @param {number} [length]
     */
    static fromAngle(angle, length = 1) {
        return new Vec2(length * Math.cos(angle), length * Math.sin(angle))
    }

    /** Unit vector in a random direction, drawn from the seeded generator. */
    static random2D() {
        return Vec2.fromAngle(random() * Math.PI * 2)
    }

    /**
     * @param {Vec2} a
     * @param {Vec2} b
     */
    static sub(a, b) {
        return new Vec2(a.x - b.x, a.y - b.y)
    }

    /**
     * @param {Vec2} v
     * @param {number} n
     */
    static div(v, n) {
        return new Vec2(v.x / n, v.y / n)
    }

    copy() {
        return new Vec2(this.x, this.y)
    }

    /**
     * @param {number} x
     * @param {number} y
     */
    set(x, y) {
        this.x = x
        this.y = y
        return this
    }

    /** @param {Vec2} v */
    add(v) {
        this.x += v.x
        this.y += v.y
        return this
    }

    /** @param {Vec2} v */
    sub(v) {
        this.x -= v.x
        this.y -= v.y
        return this
    }

    /** @param {number} n */
    mult(n) {
        this.x *= n
        this.y *= n
        return this
    }

    /** @param {number} n */
    div(n) {
        this.x /= n
        this.y /= n
        return this
    }

    magSq() {
        return this.x * this.x + this.y * this.y
    }

    mag() {
        return Math.sqrt(this.magSq())
    }

    /** @param {Vec2} v */
    dot(v) {
        return this.x * v.x + this.y * v.y
    }

    /** Scale to length 1. A zero vector stays zero (same as p5). */
    normalize() {
        const length = this.mag()
        if (length !== 0) this.mult(1 / length)
        return this
    }

    /** @param {number} length */
    setMag(length) {
        return this.normalize().mult(length)
    }

    /**
     * Cap the length at `max`, keeping the direction.
     * @param {number} max
     */
    limit(max) {
        const lengthSq = this.magSq()
        if (lengthSq > max * max) {
            this.div(Math.sqrt(lengthSq)).mult(max)
        }
        return this
    }

    /** Angle of the vector in radians, in (-PI, PI]. */
    heading() {
        return Math.atan2(this.y, this.x)
    }

    /** @param {number} angle radians, counter-clockwise in maths axes (clockwise on screen) */
    rotate(angle) {
        const newHeading = this.heading() + angle
        const length = this.mag()
        this.x = Math.cos(newHeading) * length
        this.y = Math.sin(newHeading) * length
        return this
    }

    /**
     * Unsigned angle between the two vectors, in [0, PI].
     * @param {Vec2} v
     */
    angleBetween(v) {
        const denominator = this.mag() * v.mag()
        if (denominator === 0) return 0
        return Math.acos(Math.min(1, Math.max(-1, this.dot(v) / denominator)))
    }
}
