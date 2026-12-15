import Volume from './Volume.js'
import Layer from './Layer.js'

export default class Convolution1DLayer extends Layer {
    constructor(params) {
        super(params.weights || [], params.biases)

        this.nbKernels = params.nbKernels
        this.kernelSize = params.kernelSize
        this.inputShape = params.inputShape
        this.stride = params.stride
        this.padding = params.padding || 0
        this.conserveShape = params.conserveShape || false

        if (this.inputShape[1] !== 1) {
            throw new Error("Conv1D Layer can only take input in one dimension (width). Input height should be 1, " + this.inputShape[1] + " given.")
        }

        if (this.padding === 0 && this.conserveShape) {
            this.padding = (this.kernelSize - 1) / 2
        }

        this.outputShape = params.outputShape || this.getOutputShape()

        for (const length of this.outputShape) {
            if (!Number.isInteger(length)) {
                throw new Error("Output shape must be integers, " + JSON.stringify(this.outputShape) + " calculated.")
            }
        }

        if (this.weights.length === 0) {
            for (let i = 0; i < this.nbKernels; i++) {
                this.weights.push(new Volume(this.kernelSize, 1, this.inputShape[2]))
            }
        }

        if (typeof this.biases === "undefined") {
            this.biases = new Volume(this.nbKernels, 1, 1, 0.0)
        }

        this.output = new Volume(...this.outputShape, 0.0)
    }

    feedForward(input) {
        // The loop below runs over input.width, so a wider input would silently write past the output and a
        // narrower one would leave stale values in it.
        if (input.width !== this.inputShape[0] || input.height !== 1 || input.depth !== this.inputShape[2]) {
            throw new Error('Conv1D expects input shape ' + JSON.stringify(this.inputShape) + ', got ' + JSON.stringify(input.getShape()))
        }

        this.input = input

        // Flat index arithmetic (see Volume): with height 1, value (w, d) of a volume sits at d * width + w.
        // A kernel's weights are a [kernelSize x 1 x inputDepth] volume, so tap k of input channel d is at
        // d * kernelSize + k.
        //
        // The sum is accumulated in the same order as the nested version (tap outer, channel inner). Floating
        // point addition is not associative, so another order would change the last bits of the outputs, and
        // a seeded run would no longer reproduce older runs exactly.
        const inputValues = input.values
        const inputWidth = input.width
        const inputDepth = input.depth
        const kernelSize = this.kernelSize
        const stride = this.stride
        const padding = this.padding
        const outputWidth = this.output.width
        const outputValues = this.output.values
        const biases = this.biases.values

        // Kernel `step` starts reading the input at offset = step * stride - padding. Steps whose kernel lies
        // wholly inside the input (no padding taps) are the "interior" ones: with padding 0, all of them.
        let steps = 0
        while ((steps * stride - padding) + kernelSize <= inputWidth + padding) steps++
        const firstInterior = Math.min(steps, Math.ceil(padding / stride))
        let endInterior = firstInterior
        while (endInterior < steps && endInterior * stride - padding + kernelSize <= inputWidth) endInterior++

        let kernelIndex = 0

        // Two kernels x four steps = eight independent sums per pass over the window: each input value read
        // serves two kernels, each weight four steps.
        for (; kernelIndex + 2 <= this.nbKernels; kernelIndex += 2) {
            const weightsA = this.weights[kernelIndex].values
            const weightsB = this.weights[kernelIndex + 1].values
            const biasA = biases[kernelIndex]
            const biasB = biases[kernelIndex + 1]
            const rowA = kernelIndex * outputWidth
            const rowB = rowA + outputWidth
            let step = firstInterior

            for (; step + 4 <= endInterior; step += 4) {
                const offset = step * stride - padding
                let a0 = biasA, a1 = biasA, a2 = biasA, a3 = biasA
                let b0 = biasB, b1 = biasB, b2 = biasB, b3 = biasB

                for (let k = 0; k < kernelSize; k++) {
                    for (let d = 0; d < inputDepth; d++) {
                        const w = d * kernelSize + k
                        const weightA = weightsA[w]
                        const weightB = weightsB[w]
                        const i = d * inputWidth + offset + k
                        const x0 = inputValues[i]
                        const x1 = inputValues[i + stride]
                        const x2 = inputValues[i + 2 * stride]
                        const x3 = inputValues[i + 3 * stride]
                        a0 += x0 * weightA
                        a1 += x1 * weightA
                        a2 += x2 * weightA
                        a3 += x3 * weightA
                        b0 += x0 * weightB
                        b1 += x1 * weightB
                        b2 += x2 * weightB
                        b3 += x3 * weightB
                    }
                }

                outputValues[rowA + step] = a0
                outputValues[rowA + step + 1] = a1
                outputValues[rowA + step + 2] = a2
                outputValues[rowA + step + 3] = a3
                outputValues[rowB + step] = b0
                outputValues[rowB + step + 1] = b1
                outputValues[rowB + step + 2] = b2
                outputValues[rowB + step + 3] = b3
            }

            for (; step < endInterior; step++) {
                outputValues[rowA + step] = this.convolveAt(weightsA, biasA, inputValues, inputWidth, inputDepth, step * stride - padding)
                outputValues[rowB + step] = this.convolveAt(weightsB, biasB, inputValues, inputWidth, inputDepth, step * stride - padding)
            }
        }

        for (; kernelIndex < this.nbKernels; kernelIndex++) {
            const weights = this.weights[kernelIndex].values
            const bias = biases[kernelIndex]
            const row = kernelIndex * outputWidth

            for (let step = firstInterior; step < endInterior; step++) {
                outputValues[row + step] = this.convolveAt(weights, bias, inputValues, inputWidth, inputDepth, step * stride - padding)
            }
        }

        // Edge steps (only with padding), one output at a time.
        for (kernelIndex = 0; kernelIndex < this.nbKernels; kernelIndex++) {
            for (let step = 0; step < steps; step++) {
                if (step < firstInterior || step >= endInterior) {
                    outputValues[kernelIndex * outputWidth + step] = this.convolveAt(this.weights[kernelIndex].values, biases[kernelIndex], inputValues, inputWidth, inputDepth, step * stride - padding)
                }
            }
        }

        return this.output
    }

    /**
     * One output: bias + the kernel's dot product with the input window starting at `offset`.
     * Positions outside the input (padding) count as 0, so they add nothing.
     */
    convolveAt(weights, bias, inputValues, inputWidth, inputDepth, offset) {
        const kernelSize = this.kernelSize
        let sum = bias

        for (let k = 0; k < kernelSize; k++) {
            const inputWidthOffset = offset + k

            if (inputWidthOffset < 0 || inputWidthOffset >= inputWidth) {
                continue
            }

            for (let d = 0; d < inputDepth; d++) {
                sum += inputValues[d * inputWidth + inputWidthOffset] * weights[d * kernelSize + k]
            }
        }

        return sum
    }

    backPropagate() {
        this.input.zeroGradients()

        for (let outputDepth = 0; outputDepth < this.output.depth; outputDepth++) {
            for (let outputWidth = 0; outputWidth < this.output.width; outputWidth++) {
                for (let inputDepth = 0; inputDepth < this.input.depth; inputDepth++) {
                    const offset = outputWidth * this.stride - this.padding

                    for (let k = 0; k < this.kernelSize; k++) {
                        if (offset + k >= 0 && offset + k < this.input.width) {
                            this.input.gradients[inputDepth][0][offset + k] += this.weights[outputDepth].data[inputDepth][0][k] * this.output.gradients[outputDepth][0][outputWidth]
                            this.weights[outputDepth].gradients[inputDepth][0][k] += this.input.data[inputDepth][0][offset + k] * this.output.gradients[outputDepth][0][outputWidth]
                        }
                    }
                }

                this.biases.gradients[0][0][outputDepth] += this.output.gradients[outputDepth][0][outputWidth]
            }
        }
    }

    getOutputShape() {
        if (this.outputShape) {
            return this.outputShape
        }

        return [(this.inputShape[0] - this.kernelSize + 2 * this.padding) / this.stride + 1, 1, this.nbKernels]
    }

    clone() {
        return new Convolution1DLayer({
            nbKernels: this.nbKernels,
            kernelSize: this.kernelSize,
            inputShape: this.inputShape,
            stride: this.stride,
            // Without the padding the clone slid its kernels over fewer positions and left the last outputs at 0.
            padding: this.padding,
            outputShape: this.outputShape,
            // Deep copies: a clone that shared Volumes with its source would change it when mutated.
            weights: this.weights.map(volume => volume.clone()),
            biases: this.biases.clone()
        })
    }
}
