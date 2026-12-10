// Gaussian draws come from the seeded generator so weight init is reproducible
export {randomGaussian} from '../core/random.js'

export const dotProduct = (weights, input) => {
    const output = []

    for (let i = 0; i < weights.length; i++) {
        let weightedSum = 0

        for (let j = 0; j < input.length; j++) {
            weightedSum += weights[i][j] * input[j]
        }

        output.push(weightedSum)
    }

    return output
}

export const addVector = (alice, bob) => {
    const output = []

    for (let i = 0; i < alice.length; i++) {
        output.push(alice[i] + bob[i])
    }

    return output
}

export const sigmoid = (value) => 1 / (1 + Math.exp(-value))

export const flatten = (array, output) => {
    // A typed array is already flat: copy it. The generic walk below only descends into plain Arrays, so it
    // used to treat a whole Float64Array as one number and write NaN.
    if (ArrayBuffer.isView(array)) {
        const typed = /** @type {Float64Array} */ (array)
        const flatTyped = output || new Float64Array(typed.length)

        if (flatTyped.length !== typed.length) {
            throw new Error('flatten: output has length ' + flatTyped.length + ', input has ' + typed.length)
        }

        flatTyped.set(typed)

        return flatTyped
    }

    // A Volume keeps its numbers in one flat array, already in flatten order (depth, height, width): copy it
    // instead of building nested arrays with toArray() and walking them.
    if (array && array.values instanceof Float64Array) {
        return flatten(array.values, output)
    }

    const iterable = array && typeof array.toArray === 'function' ? array.toArray() : array

    let flat = output

    if (!flat) {
        let size = 0
        const sizeStack = [iterable]

        while (sizeStack.length > 0) {
            const current = sizeStack.pop()

            if (Array.isArray(current)) {
                for (let i = 0; i < current.length; i++) {
                    sizeStack.push(current[i])
                }
            } else {
                size++
            }
        }

        flat = new Float64Array(size)
    }

    let offset = 0
    const stack = [iterable]

    while (stack.length > 0) {
        const current = stack.pop()

        if (Array.isArray(current)) {
            for (let i = current.length - 1; i >= 0; i--) {
                stack.push(current[i])
            }
        } else {
            flat[offset] = current
            offset++
        }
    }

    return flat
}

export const zeros = (length) => new Float64Array(length)
