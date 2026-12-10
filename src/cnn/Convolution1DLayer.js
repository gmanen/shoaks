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
        const outputWidth = this.output.width
        const outputValues = this.output.values
        const biases = this.biases.values

        for (let step = 0, offset = -this.padding; offset + kernelSize <= inputWidth + this.padding; step++, offset += this.stride) {
            for (let kernelIndex = 0; kernelIndex < this.nbKernels; kernelIndex++) {
                const weights = this.weights[kernelIndex].values
                let sum = biases[kernelIndex]

                for (let k = 0; k < kernelSize; k++) {
                    const inputWidthOffset = offset + k

                    // Padding: positions outside the input count as 0, so they add nothing.
                    if (inputWidthOffset < 0 || inputWidthOffset >= inputWidth) {
                        continue
                    }

                    for (let d = 0; d < inputDepth; d++) {
                        sum += inputValues[d * inputWidth + inputWidthOffset] * weights[d * kernelSize + k]
                    }
                }

                outputValues[kernelIndex * outputWidth + step] = sum
            }
        }

        return this.output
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
