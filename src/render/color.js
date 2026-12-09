// @ts-check
/**
 * Colour helpers for the renderer.
 *
 * Agents store their colour as a hue in degrees. p5 0.9 parsed CSS-like strings such as
 * 'hsba(240, 100%, 80%, 1)'; p5 2.x no longer understands the made-up `hsb`/`hsba` CSS syntax (it is not
 * real CSS) and silently returns white. So we convert HSB to RGB ourselves and hand p5 plain numbers.
 */

/**
 * HSB (also called HSV) to RGB.
 *
 * Picture the RGB cube stood on its black corner: brightness is how far up the grey diagonal you are,
 * saturation how far out from that diagonal, and hue which way round you are facing. Walking round the
 * hue circle in six 60° sectors, one channel is always at the top (`brightness`), one at the bottom
 * (`brightness - chroma`), and the third ramps linearly between them.
 *
 * @param {number} hue degrees, any value (wrapped into [0, 360))
 * @param {number} saturation percent, 0-100
 * @param {number} brightness percent, 0-100
 * @returns {[number, number, number]} red, green, blue in 0-255
 */
export const hsbToRgb = (hue, saturation, brightness) => {
    const v = brightness / 100
    const chroma = v * (saturation / 100)
    const sector = (((hue % 360) + 360) % 360) / 60
    // The ramping channel: 0 at the start of a sector, chroma in the middle of the next pair, back to 0
    const ramp = chroma * (1 - Math.abs((sector % 2) - 1))
    const min = v - chroma

    /** @type {[number, number, number]} */
    let rgb
    if (sector < 1) rgb = [chroma, ramp, 0]
    else if (sector < 2) rgb = [ramp, chroma, 0]
    else if (sector < 3) rgb = [0, chroma, ramp]
    else if (sector < 4) rgb = [0, ramp, chroma]
    else if (sector < 5) rgb = [ramp, 0, chroma]
    else rgb = [chroma, 0, ramp]

    return [(rgb[0] + min) * 255, (rgb[1] + min) * 255, (rgb[2] + min) * 255]
}

/**
 * A p5 colour from HSB, with alpha in 0-255.
 *
 * @param {any} sketch the p5 instance
 * @param {number} hue
 * @param {number} saturation
 * @param {number} brightness
 * @param {number} [alpha]
 */
export const hsbColor = (sketch, hue, saturation, brightness, alpha = 255) => {
    const [r, g, b] = hsbToRgb(hue, saturation, brightness)

    return sketch.color(r, g, b, alpha)
}
