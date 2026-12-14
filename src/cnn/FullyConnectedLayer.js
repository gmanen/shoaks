import Volume from './Volume.js'
import Layer from './Layer.js'
import {flatten} from './utils.js'

export default class FullyConnectedLayer extends Layer {
    constructor(params) {
        super(params.weights || [], params.biases)

        this.nbNeurons = params.nbNeurons
        this.inputShape = params.inputShape
        this.outputShape = params.outputShape || this.getOutputShape()

        this.inputShape = [this.inputShape[0], this.inputShape[1] || 1, this.inputShape[2] || 1]
        this.inputWidth = this.inputShape[0]
        this.inputHeight = this.inputShape[1]
        this.inputDepth = this.inputShape[2]
        this.inputSize = this.inputWidth * this.inputHeight * this.inputDepth

        if (this.weights.length === 0) {
            for (let i = 0; i < this.nbNeurons; i++) {
                this.weights.push(new Volume(this.inputSize))
            }
        }

        if (typeof this.biases === "undefined") {
            this.biases = new Volume(this.nbNeurons, 1, 1, 0.0)
        }

        this.output = new Volume(...this.outputShape, 0.0)
        this.flattenedInput = new Float64Array(this.inputSize)
    }

    feedForward(input) {
        this.input = input

        this.inputVolume = input instanceof Volume ? input : null

        const flattenedInput = this.getFlattenedInput()
        const outputValues = this.output.values
        const biases = this.biases.values

        // output[n] = bias[n] + sum over i of input[i] * weight[n][i]: one dot product per neuron.
        //
        // Four neurons at a time, for the same reason as in Conv1D: four independent sums keep the CPU busy
        // while each addition waits for the previous one, and each input is read once for four neurons. Every
        // sum still adds its products in the same order (i = 0, 1, 2...), so the outputs are bit-for-bit the same.
        const inputLength = flattenedInput.length
        let n = 0

        for (; n + 4 <= this.nbNeurons; n += 4) {
            const weights0 = this.weights[n].values
            const weights1 = this.weights[n + 1].values
            const weights2 = this.weights[n + 2].values
            const weights3 = this.weights[n + 3].values
            let sum0 = biases[n], sum1 = biases[n + 1], sum2 = biases[n + 2], sum3 = biases[n + 3]

            for (let i = 0; i < inputLength; i++) {
                const value = flattenedInput[i]
                sum0 += value * weights0[i]
                sum1 += value * weights1[i]
                sum2 += value * weights2[i]
                sum3 += value * weights3[i]
            }

            outputValues[n] = sum0
            outputValues[n + 1] = sum1
            outputValues[n + 2] = sum2
            outputValues[n + 3] = sum3
        }

        for (; n < this.nbNeurons; n++) {
            const weights = this.weights[n].values
            let sum = biases[n]

            for (let i = 0; i < inputLength; i++) {
                sum += flattenedInput[i] * weights[i]
            }

            outputValues[n] = sum
        }

        return this.output
    }

    backPropagate() {
        if (this.inputVolume) {
            this.inputVolume.zeroGradients()
        }

        const flattenedInput = this.getFlattenedInput()
        const weightWidth = this.inputWidth
        const weightArea = weightWidth * this.inputHeight

        for (let n = 0; n < this.nbNeurons; n++) {
            const grad = this.output.gradients[0][0][n]
            const weights = this.weights[n].data[0][0]
            const weightGradients = this.weights[n].gradients[0][0]

            for (let i = 0; i < flattenedInput.length; i++) {
                if (this.inputVolume) {
                    const d = Math.floor(i / weightArea)
                    const h = Math.floor((i - d * weightArea) / weightWidth)
                    const w = i - d * weightArea - h * weightWidth

                    this.inputVolume.gradients[d][h][w] += weights[i] * grad
                }

                weightGradients[i] += flattenedInput[i] * grad
            }

            this.biases.gradients[0][0][n] += grad
        }
    }

    getFlattenedInput() {
        // A wrong-sized input must fail loudly. It used to be silently flattened into NaN, and the ReLU after
        // this layer turns NaN into 0, so the network quietly output only its last biases.
        const size = this.input instanceof Volume
            ? this.input.width * this.input.height * this.input.depth
            : this.input.length

        if (size !== this.inputSize) {
            throw new Error('Fully connected layer expects ' + this.inputSize + ' inputs, got ' + size)
        }

        if (this.input instanceof Float64Array) {
            return this.input
        }

        // A Volume's flat values are already in flatten order (depth, then height, then width): no copy.
        if (this.input instanceof Volume) {
            return this.input.values
        }

        if (this.flattenedInput.length !== this.inputSize) {
            this.flattenedInput = new Float64Array(this.inputSize)
        }

        return flatten(this.input, this.flattenedInput)
    }

    getOutputShape() {
        return [this.nbNeurons, 1, 1]
    }

    clone() {
        return new FullyConnectedLayer({
            nbNeurons: this.nbNeurons,
            inputShape: this.inputShape,
            // Deep copies: a clone that shared Volumes with its source would change it when mutated.
            weights: this.weights.map(volume => volume.clone()),
            biases: this.biases.clone()
        })
    }
}
