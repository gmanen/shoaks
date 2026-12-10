import Volume from './Volume.js'
import Layer from './Layer.js'

export default class ReluLayer extends Layer {
    constructor(params) {
        super()

        this.inputShape = params.inputShape
        this.outputShape = params.outputShape || this.getOutputShape()
        this.output = new Volume(...this.outputShape, 0.0)
        this.biases = []
    }

    feedForward(input) {
        this.input = input

        // max(0, x) over the flat values; the shapes match, so index i is the same number in both volumes.
        const inputValues = input.values
        const outputValues = this.output.values

        for (let i = 0; i < outputValues.length; i++) {
            const value = inputValues[i]
            outputValues[i] = value > 0 ? value : 0
        }

        return this.output
    }

    backPropagate() {
        for (let d = 0; d < this.output.depth; d++) {
            for (let h = 0; h < this.output.height; h++) {
                for (let w = 0; w < this.output.width; w++) {
                    if (this.output.data[d][h][w] <= 0) {
                        this.input.gradients[d][h][w] = 0.0
                    } else {
                        this.input.gradients[d][h][w] = this.output.gradients[d][h][w]
                    }
                }
            }
        }
    }

    getOutputShape() {
        return this.inputShape
    }

    clone() {
        return new ReluLayer({
            inputShape: this.inputShape
        })
    }
}
