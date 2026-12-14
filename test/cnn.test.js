import assert from 'node:assert'
import { describe, it } from 'node:test'
import Convolution1DLayer from '../src/cnn/Convolution1DLayer.js'
import MaxPool1DLayer from '../src/cnn/MaxPool1DLayer.js'
import FullyConnectedLayer from '../src/cnn/FullyConnectedLayer.js'
import ReluLayer from '../src/cnn/ReluLayer.js'
import SigmoidLayer from '../src/cnn/SigmoidLayer.js'
import TanhLayer from '../src/cnn/TanhLayer.js'
import SoftmaxLayer from '../src/cnn/SoftmaxLayer.js'
import RegressionLayer from '../src/cnn/RegressionLayer.js'
import NeuralNetwork from '../src/cnn/NeuralNetwork.js'
import Volume from '../src/cnn/Volume.js'
import {sigmoid, flatten} from '../src/cnn/utils.js'

const normalize = (value) => {
    if (ArrayBuffer.isView(value) && !(value instanceof DataView)) {
        return Array.from(value, normalize)
    }

    if (Array.isArray(value)) {
        return value.map(normalize)
    }

    return value
}

const roundNumbers = (value, digits = 2) => {
    const normalized = normalize(value)

    if (Array.isArray(normalized)) {
        return normalized.map((item) => roundNumbers(item, digits))
    }

    if (typeof normalized === 'number') {
        return Number(normalized.toFixed(digits))
    }

    return normalized
}

const assertDeepEqual = (actual, expected) => {
    assert.deepStrictEqual(normalize(actual), normalize(expected))
}

const assertRoundedEqual = (actual, expected, digits = 2) => {
    assert.deepStrictEqual(roundNumbers(actual, digits), roundNumbers(expected, digits))
}

describe('Convolution 1D', function () {
    it('should compute correct shapes', function () {
        const layer = new Convolution1DLayer({nbKernels: 5, kernelSize: 3, stride: 1, inputShape: [4, 1, 2]})

        assert.equal(layer.weights.length, 5)
        assert.equal(layer.weights[0].width, 3)
        assert.equal(layer.weights[0].depth, 2)
        assert.equal(layer.biases.width, 5)
        assertDeepEqual(layer.getOutputShape(), [2, 1, 5])
    })

    it('should throw an error on wrong kernel size / stride compared to input shape', function () {
        assert.throws(function () {
            new Convolution1DLayer({nbKernels: 2, kernelSize: 3, stride: 2, inputShape: [2, 1, 4]})
        }, Error, 'Output shape must be integers, [2,1.5] calculated.')
    })

    it('should throw an error on 2 dimensional inputs', function () {
        assert.throws(function () {
            new Convolution1DLayer({nbKernels: 2, kernelSize: 3, stride: 2, inputShape: [2, 2, 4]})
        }, Error, 'Conv1D Layer can only take input in one dimension (width). Input height should be 1, 4 given.')
    })

    it('should compute padding to conserve shape', function() {
        const layer = new Convolution1DLayer({nbKernels: 5, kernelSize: 3, stride: 1, conserveShape: true, inputShape: [4, 1, 2]})

        assert.equal(layer.padding, 1)
        assert.equal(layer.getOutputShape()[0], 4)
    })

    it('should feed forward', function () {
        const layer = new Convolution1DLayer({
            nbKernels: 2, kernelSize: 3, stride: 1, padding: 1, inputShape: [4, 1, 2],
            weights: [new Volume([[1, 3, 2], [1, -3, 0]]), new Volume([[0, 1, -2], [4, -1, -3]])],
            biases: new Volume([-0.5, 4])
        })

        layer.feedForward(new Volume([[2, 3, 4, 5], [1, 2, 3, 4]]))

        assertDeepEqual(layer.output.data[0][0], [3*2 + 2*3 + -3 + -0.5, 13.5, 17.5, 4 + 3*5 + 3 + -3*4 + -0.5])
        assertDeepEqual(layer.output.data[1][0], [2 + -2*3 + -1 + -3*2 + 4, -8, -9, 5 + 4*3 + -1*4 + 4])
    })

    it('should back propagate', function () {
        const input = [[2, 3, 4, 5], [1, 2, 3, 4]]
        const inputVolume = new Volume(input)
        const weights = [
            [[1, 3, 2], [1, -3, 0.5]],
            [[0.3, 1, -2], [4, -1, -3]]
        ]
        const layer = new Convolution1DLayer({
            nbKernels: 2, kernelSize: 3, stride: 1, padding: 1, inputShape: [4, 1, 2],
            weights: [new Volume(weights[0]), new Volume(weights[1])],
            biases: new Volume([-0.5, 4])
        })
        const outputGradients = [[0.25, -0.2, 0.7, 0.32], [0.52, -1, 2.3, 0.23]]

        layer.feedForward(inputVolume)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        const expectedInputGradients = [
            [
                outputGradients[0][0] * weights[0][0][1] + outputGradients[1][0] * weights[1][0][1] + outputGradients[0][1] * weights[0][0][0] + outputGradients[1][1] * weights[1][0][0],
                outputGradients[0][0] * weights[0][0][2] + outputGradients[1][0] * weights[1][0][2] + outputGradients[0][1] * weights[0][0][1] + outputGradients[1][1] * weights[1][0][1] + outputGradients[0][2] * weights[0][0][0] + outputGradients[1][2] * weights[1][0][0],
                outputGradients[0][1] * weights[0][0][2] + outputGradients[1][1] * weights[1][0][2] + outputGradients[0][2] * weights[0][0][1] + outputGradients[1][2] * weights[1][0][1] + outputGradients[0][3] * weights[0][0][0] + outputGradients[1][3] * weights[1][0][0],
                outputGradients[0][2] * weights[0][0][2] + outputGradients[1][2] * weights[1][0][2] + outputGradients[0][3] * weights[0][0][1] + outputGradients[1][3] * weights[1][0][1],
            ],
            [
                outputGradients[0][0] * weights[0][1][1] + outputGradients[1][0] * weights[1][1][1] + outputGradients[0][1] * weights[0][1][0] + outputGradients[1][1] * weights[1][1][0],
                outputGradients[0][0] * weights[0][1][2] + outputGradients[1][0] * weights[1][1][2] + outputGradients[0][1] * weights[0][1][1] + outputGradients[1][1] * weights[1][1][1] + outputGradients[0][2] * weights[0][1][0] + outputGradients[1][2] * weights[1][1][0],
                outputGradients[0][1] * weights[0][1][2] + outputGradients[1][1] * weights[1][1][2] + outputGradients[0][2] * weights[0][1][1] + outputGradients[1][2] * weights[1][1][1] + outputGradients[0][3] * weights[0][1][0] + outputGradients[1][3] * weights[1][1][0],
                outputGradients[0][2] * weights[0][1][2] + outputGradients[1][2] * weights[1][1][2] + outputGradients[0][3] * weights[0][1][1] + outputGradients[1][3] * weights[1][1][1],
            ],
        ]
        assertRoundedEqual(inputVolume.gradients[0][0], expectedInputGradients[0], 2)
        assertRoundedEqual(inputVolume.gradients[1][0], expectedInputGradients[1], 2)
        const expectedBiasGradients = [0.25 + -0.2 + 0.7 + 0.32, 0.52 + -1 + 2.3 + 0.23]
        assertDeepEqual(layer.biases.gradients[0][0], expectedBiasGradients)
        const expectedWeightGradients = [
            [outputGradients[0][1] * input[0][0] + outputGradients[0][2] * input[0][1] + outputGradients[0][3] * input[0][2], outputGradients[0][0] * input[0][0] + outputGradients[0][1] * input[0][1] + outputGradients[0][2] * input[0][2] + outputGradients[0][3] * input[0][3], outputGradients[0][0] * input[0][1] + outputGradients[0][1] * input[0][2] + outputGradients[0][2] * input[0][3]],
            [outputGradients[0][1] * input[1][0] + outputGradients[0][2] * input[1][1] + outputGradients[0][3] * input[1][2], outputGradients[0][0] * input[1][0] + outputGradients[0][1] * input[1][1] + outputGradients[0][2] * input[1][2] + outputGradients[0][3] * input[1][3], outputGradients[0][0] * input[1][1] + outputGradients[0][1] * input[1][2] + outputGradients[0][2] * input[1][3]],
            [outputGradients[1][1] * input[0][0] + outputGradients[1][2] * input[0][1] + outputGradients[1][3] * input[0][2], outputGradients[1][0] * input[0][0] + outputGradients[1][1] * input[0][1] + outputGradients[1][2] * input[0][2] + outputGradients[1][3] * input[0][3], outputGradients[1][0] * input[0][1] + outputGradients[1][1] * input[0][2] + outputGradients[1][2] * input[0][3]],
            [outputGradients[1][1] * input[1][0] + outputGradients[1][2] * input[1][1] + outputGradients[1][3] * input[1][2], outputGradients[1][0] * input[1][0] + outputGradients[1][1] * input[1][1] + outputGradients[1][2] * input[1][2] + outputGradients[1][3] * input[1][3], outputGradients[1][0] * input[1][1] + outputGradients[1][1] * input[1][2] + outputGradients[1][2] * input[1][3]],
        ]
        assertDeepEqual(layer.weights[0].gradients[0][0], expectedWeightGradients[0])
        assertDeepEqual(layer.weights[0].gradients[1][0], expectedWeightGradients[1])
        assertDeepEqual(layer.weights[1].gradients[0][0], expectedWeightGradients[2])
        assertDeepEqual(layer.weights[1].gradients[1][0], expectedWeightGradients[3])

        const input2 = new Volume([[2, 3, 4, 5], [1, 2, 3, 4]])

        layer.feedForward(input2)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertRoundedEqual(input2.gradients[0][0], expectedInputGradients[0], 2)
        assertDeepEqual(input2.gradients[1][0], expectedInputGradients[1])
        assertDeepEqual(layer.biases.gradients[0][0], expectedBiasGradients.map(value => 2 * value))
        assertRoundedEqual(layer.weights[0].gradients[0][0], expectedWeightGradients[0].map(value => 2 * value), 2)
        assertRoundedEqual(layer.weights[0].gradients[1][0], expectedWeightGradients[1].map(value => 2 * value), 2)
        assertRoundedEqual(layer.weights[1].gradients[0][0], expectedWeightGradients[2].map(value => 2 * value), 2)
        assertRoundedEqual(layer.weights[1].gradients[1][0], expectedWeightGradients[3].map(value => 2 * value), 2)
    })
})

describe('MaxPool 1D', function () {
    it('should compute correct shapes', function () {
        const layer = new MaxPool1DLayer({kernelSize: 2, stride: 2, inputShape: [84, 1, 2]})

        assertDeepEqual(layer.getOutputShape(), [42, 1, 2])
    })

    it('should throw an error on wrong kernel size / stride compared to input shape', function () {
        assert.throws(function () {
            new MaxPool1DLayer({kernelSize: 3, stride: 2, inputShape: [4, 1, 2]})
        }, Error, 'Output shape must be integers, [1.5,1,2] calculated.')
    })

    it('should feed forward', function () {
        const input = new Volume([[1.5, 3, 2, 2.7, 4, 1.8, 2, 3, 2, 5], [3, 7, 1, 5, 2, 8, 4, 1, 0, 8]])
        const layer = new MaxPool1DLayer({kernelSize: 2, stride: 2, inputShape: input.getShape()})

        layer.feedForward(input)

        assertDeepEqual(layer.output.data[0][0], [3, 2.7, 4, 3, 5])
        assertDeepEqual(layer.output.data[1][0], [7, 5, 8, 4, 8])
    })

    it('should back propagate', function () {
        const input = new Volume([[1.5, 3, 2, 2.7, 4, 1.8, 2, 3, 2, 5], [3, 7, 1, 5, 2, 8, 4, 1, 0, 8]])
        const layer = new MaxPool1DLayer({kernelSize: 2, stride: 2, inputShape: input.getShape()})
        const outputGradients = [[-0.2, 0.7, 1.4, -5.2, 0.12], [-1, 2.3, 1.5, -0.45, 0.34]]

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertDeepEqual(input.gradients[0][0], [0, -0.2, 0, 0.7, 1.4, 0, 0, -5.2, 0, 0.12])
        assertDeepEqual(input.gradients[1][0], [0, -1, 0, 2.3, 0, 1.5, -0.45, 0, 0, 0.34])
    })

    it('should feed forward with overlap', function () {
        const input = new Volume([[1.5, 3, 2, 2.7, 4, 1.8, 2], [3, 7, 1, 5, 2, 8, 4]])
        const layer = new MaxPool1DLayer({kernelSize: 3, stride: 2, inputShape: input.getShape()})

        layer.feedForward(input)

        assertDeepEqual(layer.output.data[0][0], [3, 4, 4])
        assertDeepEqual(layer.output.data[1][0], [7, 5, 8])
    })

    it('should back propagate with overlap', function () {
        const input = new Volume([[1.5, 3, 2, 2.7, 4, 1.8, 2], [3, 7, 1, 5, 2, 8, 4]])
        const layer = new MaxPool1DLayer({kernelSize: 3, stride: 2, inputShape: input.getShape()})
        const outputGradients = [[-0.2, 0.7, 1.4], [-1, 2.3, 1.5]]

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertRoundedEqual(input.gradients[0][0], [0, -0.2, 0, 0, 2.1, 0, 0], 1)
        assertDeepEqual(input.gradients[1][0], [0, -1, 0, 2.3, 0, 1.5, 0])
    })
})

describe('Fully connected', function () {
    it('should compute correct shapes', function () {
        const layer = new FullyConnectedLayer({nbNeurons: 5, inputShape: [2, 3, 4]})

        assert.equal(layer.weights.length, 5)
        assert.equal(layer.weights[0].width, 2 * 3 * 4)
        assert.equal(layer.biases.width, 5)
        assertDeepEqual(layer.getOutputShape(), [5, 1, 1])
    })

    it('should feed forward', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const layer = new FullyConnectedLayer({
            nbNeurons: 3,
            inputShape: input.getShape(),
            weights: [
                new Volume([0.5, 1, 1.5, -0.5, -1, 0.75, -0.2, 0.25]),
                new Volume([0.1, -0.3, 0.4, 1, -0.5, 0.7, -0.25, 1.25]),
                new Volume([-0.35, 0.3, -1, 0.25, 1, 0.2, 0.3, -0.75])
            ],
            biases: new Volume([1, 2, -1])
        })

        const output = layer.feedForward(input)

        assertDeepEqual(output.data[0][0], [-6.1, 6.0375, 2.575])
    })

    it('should back propagate', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const layer = new FullyConnectedLayer({
            nbNeurons: 3,
            inputShape: input.getShape(),
            weights: [
                new Volume([0.5, 1, 1.5, -0.5, -1, 0.75, -0.2, 0.25]),
                new Volume([0.1, -0.3, 0.4, 1, -0.5, 0.7, -0.25, 1.25]),
                new Volume([-0.35, 0.3, -1, 0.25, 1, 0.2, 0.3, -0.75])
            ],
            biases: new Volume([1, 2, -1])
        })
        const outputGradients = [-0.2, 0.7, 1.4]

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients
        layer.backPropagate()

        const expectedInputGradients = [
            [-0.2 * 0.5 + 0.7 * 0.1 + 1.4 * -0.35, -0.2 * 1 + 0.7 * -0.3 + 1.4 * 0.3, -0.2 * 1.5 + 0.7 * 0.4 + 1.4 * -1, -0.2 * -0.5 + 0.7 * 1 + 1.4 * 0.25],
            [-0.2 * -1 + 0.7 * -0.5 + 1.4 * 1, -0.2 * 0.75 + 0.7 * 0.7 + 1.4 * 0.2, -0.2 * -0.2 + 0.7 * -0.25 + 1.4 * 0.3, -0.2 * 0.25 + 0.7 * 1.25 + 1.4 * -0.75]
        ]
        assertDeepEqual(input.gradients[0][0], expectedInputGradients[0])
        assertDeepEqual(input.gradients[1][0], expectedInputGradients[1])
        assertDeepEqual(layer.biases.gradients[0][0], outputGradients)
        const expectedWeightGradients = [
            [-0.2 * -2, -0.2 * 1, -0.2 * -3, -0.2 * 4, -0.2 * 0.5, -0.2 * -1, -0.2 * -0.75, -0.2 * 2],
            [0.7 * -2, 0.7 * 1, 0.7 * -3, 0.7 * 4, 0.7 * 0.5, 0.7 * -1, 0.7 * -0.75, 0.7 * 2],
            [1.4 * -2, 1.4 * 1, 1.4 * -3, 1.4 * 4, 1.4 * 0.5, 1.4 * -1, 1.4 * -0.75, 1.4 * 2],
        ]
        assertDeepEqual(layer.weights[0].gradients[0][0], expectedWeightGradients[0])
        assertDeepEqual(layer.weights[1].gradients[0][0], expectedWeightGradients[1])
        assertDeepEqual(layer.weights[2].gradients[0][0], expectedWeightGradients[2])

        const input2 = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])

        layer.feedForward(input2)
        layer.output.gradients[0][0] = outputGradients
        layer.backPropagate()

        assertDeepEqual(input2.gradients[0][0], expectedInputGradients[0])
        assertDeepEqual(input2.gradients[1][0], expectedInputGradients[1])
        assertDeepEqual(layer.biases.gradients[0][0], outputGradients.map(value => 2 * value))
        assertDeepEqual(layer.weights[0].gradients[0][0], expectedWeightGradients[0].map(value => 2 * value))
        assertDeepEqual(layer.weights[1].gradients[0][0], expectedWeightGradients[1].map(value => 2 * value))
        assertDeepEqual(layer.weights[2].gradients[0][0], expectedWeightGradients[2].map(value => 2 * value))
    })
})

describe('Softmax', function () {
    it('should feed forward', function () {
        const layer = new SoftmaxLayer({inputShape: [4, 1, 1]})
        const expectedOutput = [0.2368828181, 0.6439142599, 0.03205860328, 0.08714431874]

        layer.feedForward(new Volume([3, 4, 1, 2]))

        for (let i = 0; i < expectedOutput.length; i++) {
            assert.equal(layer.output.data[0][0][i].toFixed(10), expectedOutput[i].toFixed(10))
        }
    })

    it('should back propagate', function () {
        const layer = new SoftmaxLayer({inputShape: [4, 1, 1]})
        const input = new Volume([3, 4, 1, 2])
        const expectedOutput = [0.2368828181, 0.6439142599, 0.03205860328 - 1, 0.08714431874]

        layer.feedForward(input)

        assert.equal(layer.backPropagate(2), -Math.log(layer.output.data[0][0][2]))
        for (let i = 0; i < expectedOutput.length; i++) {
            assert.equal(input.gradients[0][0][i].toFixed(10), expectedOutput[i].toFixed(10))
        }
    })
})

describe('Regression', function () {
    it('should feed forward', function () {
        const input = new Volume([3, 4, 1, 2])
        const layer = new RegressionLayer({inputShape: input.getShape()})
        const expectedOutput = input.data[0][0].slice(0)

        layer.feedForward(input)

        for (let i = 0; i < expectedOutput.length; i++) {
            assert.equal(layer.output.data[0][0][i], expectedOutput[i])
        }
    })

    it('should back propagate', function () {
        const input = new Volume([3, 4, 1, 2])
        const layer = new RegressionLayer({inputShape: input.getShape()})
        const expectedOutput = [0.2, 1, 4.5, 0]

        layer.feedForward(input)
        layer.backPropagate(expectedOutput)

        for (let i = 0; i < expectedOutput.length; i++) {
            assert.equal(input.gradients[0][0][i], input.data[0][0][i] - expectedOutput[i])
        }
    })
})

describe('Relu', function () {
    it('should output correct shape', function () {
        const layer = new ReluLayer({inputShape: [2, 2, 4]})

        assertDeepEqual(layer.getOutputShape(), [2, 2, 4])
    })

    it('should output relued values', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const layer = new ReluLayer({inputShape: input.getShape()})

        layer.feedForward(input)

        assertDeepEqual(layer.output.data[0][0], [0, 1, 0, 4])
        assertDeepEqual(layer.output.data[1][0], [0.5, 0, 0, 2])
    })

    it('should back propagate', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const outputGradients = [[-0.2, 0.7, 1.4, -5.2], [-1, 2.3, 1.5, -0.45]]
        const layer = new ReluLayer({inputShape: input.getShape()})

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertDeepEqual(layer.input.gradients[0][0], [0, 0.7, 0, -5.2])
        assertDeepEqual(layer.input.gradients[1][0], [-1, 0, 0, -0.45])
    })
})

describe('Sigmoid', function () {
    it('should output correct shape', function () {
        const layer = new SigmoidLayer({inputShape: [2, 2, 4]})

        assertDeepEqual(layer.getOutputShape(), [2, 2, 4])
    })

    it('should output sigmoid values', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const layer = new SigmoidLayer({inputShape: input.getShape()})

        layer.feedForward(input)

        assertDeepEqual(layer.output.data[0][0], [sigmoid(-2), sigmoid(1), sigmoid(-3), sigmoid(4)])
        assertDeepEqual(layer.output.data[1][0], [sigmoid(0.5), sigmoid(-1), sigmoid(-0.75), sigmoid(2)])
    })

    it('should back propagate', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const outputGradients = [[-0.2, 0.7, 1.4, -5.2], [-1, 2.3, 1.5, -0.45]]
        const layer = new SigmoidLayer({inputShape: input.getShape()})

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertDeepEqual(input.gradients[0][0], [
            sigmoid(-2) * (1 - sigmoid(-2)) * outputGradients[0][0],
            sigmoid(1) * (1 - sigmoid(1)) * outputGradients[0][1],
            sigmoid(-3) * (1 - sigmoid(-3)) * outputGradients[0][2],
            sigmoid(4) * (1 - sigmoid(4)) * outputGradients[0][3]
        ])
        assertDeepEqual(input.gradients[1][0], [
            sigmoid(0.5) * (1 - sigmoid(0.5)) * outputGradients[1][0],
            sigmoid(-1) * (1 - sigmoid(-1)) * outputGradients[1][1],
            sigmoid(-0.75) * (1 - sigmoid(-0.75)) * outputGradients[1][2],
            sigmoid(2) * (1 - sigmoid(2)) * outputGradients[1][3]
        ])
    })
})

describe('Tanh', function () {
    it('should output correct shape', function () {
        const layer = new TanhLayer({inputShape: [2, 2, 4]})

        assertDeepEqual(layer.getOutputShape(), [2, 2, 4])
    })

    it('should output tanh values', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const layer = new TanhLayer({inputShape: input.getShape()})

        layer.feedForward(input)

        assertDeepEqual(layer.output.data[0][0], [Math.tanh(-2), Math.tanh(1), Math.tanh(-3), Math.tanh(4)])
        assertDeepEqual(layer.output.data[1][0], [Math.tanh(0.5), Math.tanh(-1), Math.tanh(-0.75), Math.tanh(2)])
    })

    it('should back propagate', function () {
        const input = new Volume([[-2, 1, -3, 4], [0.5, -1, -0.75, 2]])
        const outputGradients = [[-0.2, 0.7, 1.4, -5.2], [-1, 2.3, 1.5, -0.45]]
        const layer = new TanhLayer({inputShape: input.getShape()})

        layer.feedForward(input)
        layer.output.gradients[0][0] = outputGradients[0]
        layer.output.gradients[1][0] = outputGradients[1]
        layer.backPropagate()

        assertDeepEqual(input.gradients[0][0], [
            (1 - Math.pow(Math.tanh(-2), 2)) * outputGradients[0][0],
            (1 - Math.pow(Math.tanh(1), 2)) * outputGradients[0][1],
            (1 - Math.pow(Math.tanh(-3), 2)) * outputGradients[0][2],
            (1 - Math.pow(Math.tanh(4), 2)) * outputGradients[0][3]
        ])
        assertDeepEqual(input.gradients[1][0], [
            (1 - Math.pow(Math.tanh(0.5), 2)) * outputGradients[1][0],
            (1 - Math.pow(Math.tanh(-1), 2)) * outputGradients[1][1],
            (1 - Math.pow(Math.tanh(-0.75), 2)) * outputGradients[1][2],
            (1 - Math.pow(Math.tanh(2), 2)) * outputGradients[1][3]
        ])
    })
})

describe('Neural Network', function () {
    it('should build a classification network', function () {
        const nn = new NeuralNetwork()
        let input = []

        for (let i = 0; i < 4; i++) {
            input.push([])

            for (let j = 0; j < 160; j++) {
                input[i].push(Math.random())
            }
        }

        input = new Volume(input)

        nn.addLayer('conv1d', {nbKernels: 5, kernelSize: 3, stride: 1, inputShape: input.getShape()})
        nn.addLayer('maxpool1d', {kernelSize: 2, stride: 2})
        nn.addLayer('relu')
        nn.addLayer('fc', {nbNeurons: 20})
        nn.addLayer('softmax', {nbClasses: 10})

        const output = nn.predict(input)

        assert.equal(output.width, 10)

        const layers = []

        for (let i = 0; i < nn.layers.length; i++) {
            layers.push(nn.layers[i].constructor.name)
        }

        assertDeepEqual(layers, ['Convolution1DLayer', 'MaxPool1DLayer', 'ReluLayer', 'FullyConnectedLayer', 'FullyConnectedLayer', 'SoftmaxLayer'])
    })

    it('should build a regression network', function () {
        const nn = new NeuralNetwork()
        let input = []

        for (let i = 0; i < 4; i++) {
            input.push([])

            for (let j = 0; j < 160; j++) {
                input[i].push(Math.random())
            }
        }

        input = new Volume(input)

        nn.addLayer('conv1d', {nbKernels: 5, kernelSize: 3, stride: 1, inputShape: input.getShape()})
        nn.addLayer('maxpool1d', {kernelSize: 2, stride: 2})
        nn.addLayer('relu')
        nn.addLayer('fc', {nbNeurons: 20})
        nn.addLayer('regression', {nbOutputs: 5})

        const output = nn.predict(input)

        assert.equal(output.width, 5)

        const layers = []

        for (let i = 0; i < nn.layers.length; i++) {
            layers.push(nn.layers[i].constructor.name)
        }

        assertDeepEqual(layers, ['Convolution1DLayer', 'MaxPool1DLayer', 'ReluLayer', 'FullyConnectedLayer', 'FullyConnectedLayer', 'RegressionLayer'])
    })

    it('should add an activation function', function () {
        const nn = new NeuralNetwork()

        nn.addLayer('conv1d', {nbKernels: 5, kernelSize: 3, stride: 1, inputShape: [160, 1, 4], activation: 'relu'})

        const layers = []

        for (let i = 0; i < nn.layers.length; i++) {
            layers.push(nn.layers[i].constructor.name)
        }

        assertDeepEqual(layers, ['Convolution1DLayer', 'ReluLayer'])
    })

    it('should error on unknown activation function', function () {
        const nn = new NeuralNetwork()

        assert.throws(function () {
            nn.addLayer('conv1d', {
                nbKernels: 5,
                kernelSize: 3,
                stride: 1,
                inputShape: [4, 160],
                activation: 'foobar'
            })
        }, Error, 'Unknown activation function "foobar". Available functions : relu, sigmoid, tanh')
    })
})

describe('Volume', function () {
    it('should take 1D data', function () {
        const data = [1, 2, 3, 4]
        const volume = new Volume(data)

        assert.equal(volume.depth, 1)
        assert.equal(volume.height, 1)
        assert.equal(volume.width, 4)
        assertDeepEqual(volume.data.map(col => col.map(row => Array.from(row))), [[data]])
        assertDeepEqual(volume.gradients.map(col => col.map(row => Array.from(row))), [[data.map(() => 0)]])
    })

    it('should take 2D data', function () {
        const data = [[1, 2, 3, 4], [5, 6, 7, 8]]
        const volume = new Volume(data)

        assert.equal(volume.depth, 2)
        assert.equal(volume.height, 1)
        assert.equal(volume.width, 4)
        assertDeepEqual(volume.data, data.map(row => [row.slice()]))
        assertDeepEqual(volume.gradients, data.map((row) => [row.map(() => 0)]))
    })

    it('should take 3D data', function () {
        const data = [
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]]
        ]
        const volume = new Volume(data)

        assert.equal(volume.depth, 2)
        assert.equal(volume.height, 3)
        assert.equal(volume.width, 4)
        assertDeepEqual(volume.data, data.map((col) => col.map((row) => row.slice())))
        assertDeepEqual(volume.gradients, data.map((col) => col.map((row) => row.map(() => 0))))
    })

    it('should generate 3D data', function () {
        const width = 24
        const height = 12
        const depth = 4
        const volume = new Volume(width, height, depth)

        assert.equal(volume.depth, depth)
        assert.equal(volume.height, height)
        assert.equal(volume.width, width)
        assert.equal(volume.data.length, depth)
        assert.equal(volume.data[0].length, height)
        assert.equal(volume.data[0][0].length, width)
        assert.equal(volume.gradients.length, depth)
        assert.equal(volume.gradients[0].length, height)
        assert.equal(volume.gradients[0][0].length, width)
    })

    it('should generate 3D data with default value', function () {
        const width = 24
        const height = 12
        const depth = 4
        const defaultValue = 2.0
        const volume = new Volume(width, height, depth, defaultValue)

        for (let d = 0; d < depth; d++) {
            for (let h = 0; h < height; h++) {
                for (let w = 0; w < width; w++) {
                    assert.equal(volume.data[d][h][w], defaultValue)
                }
            }
        }
    })

    it('keeps its values in one flat array that the data rows are views of', function () {
        const volume = new Volume([[[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]])

        // Depth-major order: index (w, h, d) = (d * height + h) * width + w
        assertDeepEqual(volume.values, [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        assert.equal(volume.get(2, 1, 1), 12)
        assert.equal(volume.values[volume.index(0, 1, 1)], 10)

        volume.data[1][0][2] = 90
        assert.equal(volume.values[8], 90)
        volume.values[3] = 40
        assert.equal(volume.data[0][1][0], 40)
        volume.gradients[1][1][1] = -1
        assert.equal(volume.gradientValues[10], -1)
    })

    it('clones into a separate flat array', function () {
        const volume = new Volume([1, 2, 3])
        const copy = volume.clone()

        copy.data[0][0][0] = 100
        copy.values[1] = 200

        assertDeepEqual(volume.values, [1, 2, 3])
        assertDeepEqual(copy.data[0][0], [100, 200, 3])
    })
})

/*
 * Audit (roadmap task 4): every layer against outputs worked out by hand, plus the shape checks whose absence
 * let a wrong-sized input turn into NaN and then, through ReLU, into a constant brain output.
 */
describe('Layer audit: hand-computed outputs', function () {
    it('Conv1D, stride 2, no padding, 2 input channels', function () {
        // Input channels: a = [1, 2, 3, 4, 5], b = [0, 1, 0, -1, 0]
        // Kernel: on a [1, 0, -1], on b [2, 2, 2], bias 0.5
        // Windows start at 0 and 2: (5 - 3) / 2 + 1 = 2 outputs
        //   start 0: (1 - 3) + 2 * (0 + 1 + 0) + 0.5 = -2 + 2 + 0.5 = 0.5
        //   start 2: (3 - 5) + 2 * (0 - 1 + 0) + 0.5 = -2 - 2 + 0.5 = -3.5
        const layer = new Convolution1DLayer({
            nbKernels: 1, kernelSize: 3, stride: 2, inputShape: [5, 1, 2],
            weights: [new Volume([[1, 0, -1], [2, 2, 2]])],
            biases: new Volume([0.5])
        })

        assertDeepEqual(layer.getOutputShape(), [2, 1, 1])
        assertDeepEqual(layer.feedForward(new Volume([[1, 2, 3, 4, 5], [0, 1, 0, -1, 0]])).data[0][0], [0.5, -3.5])
    })

    it('Conv1D refuses an input whose shape differs from its inputShape', function () {
        const layer = new Convolution1DLayer({nbKernels: 1, kernelSize: 3, stride: 1, inputShape: [5, 1, 1]})

        assert.throws(() => layer.feedForward(new Volume([1, 2, 3, 4, 5, 6])), /input shape/)
    })

    it('Conv1D clone keeps padding, so it computes the same outputs', function () {
        const layer = new Convolution1DLayer({nbKernels: 2, kernelSize: 3, stride: 1, conserveShape: true, inputShape: [4, 1, 1]})
        const input = new Volume([1, -2, 3, 0.5])
        const expected = layer.feedForward(input).toArray()

        assertDeepEqual(layer.clone().feedForward(input).toArray(), expected)
    })

    it('MaxPool1D, kernel 2, stride 1', function () {
        // [1, 3, 2, 5] -> max(1, 3), max(3, 2), max(2, 5) = [3, 3, 5]
        const layer = new MaxPool1DLayer({kernelSize: 2, stride: 1, inputShape: [4, 1, 1]})

        assertDeepEqual(layer.feedForward(new Volume([1, 3, 2, 5])).data[0][0], [3, 3, 5])
    })

    it('Fully connected on a flat Float64Array input', function () {
        // neuron 0: 1*1 + 2*0 + 3*(-1) + 0.5 = -1.5
        // neuron 1: 1*0.5 + 2*0.5 + 3*0.5 - 1 = 2
        const layer = new FullyConnectedLayer({
            nbNeurons: 2, inputShape: [3, 1, 1],
            weights: [new Volume([1, 0, -1]), new Volume([0.5, 0.5, 0.5])],
            biases: new Volume([0.5, -1])
        })

        assertDeepEqual(layer.feedForward(Float64Array.from([1, 2, 3])).data[0][0], [-1.5, 2])
    })

    it('Fully connected refuses an input of the wrong size instead of producing NaN', function () {
        const layer = new FullyConnectedLayer({nbNeurons: 2, inputShape: [3, 1, 1]})

        assert.throws(() => layer.feedForward(Float64Array.from([1, 2])), /expects 3 inputs, got 2/)
        assert.throws(() => layer.feedForward(new Volume([1, 2, 3, 4])), /expects 3 inputs, got 4/)
    })

    it('Relu, Sigmoid and Tanh at known points', function () {
        const input = new Volume([-1, 0, 2])

        assertDeepEqual(new ReluLayer({inputShape: [3, 1, 1]}).feedForward(input).data[0][0], [0, 0, 2])
        // sigmoid(0) = 1/2, sigmoid(-x) = 1 - sigmoid(x)
        const sig = new SigmoidLayer({inputShape: [3, 1, 1]}).feedForward(input).data[0][0]
        assert.equal(sig[1], 0.5)
        assert.ok(Math.abs(sig[0] + 1 / (1 + Math.exp(-1)) - 1) < 1e-12)
        // tanh(0) = 0, tanh is odd
        const th = new TanhLayer({inputShape: [3, 1, 1]}).feedForward(new Volume([-2, 0, 2])).data[0][0]
        assertDeepEqual([th[1], th[0] + th[2]], [0, 0])
        assert.ok(Math.abs(th[2] - 0.9640275800758169) < 1e-12)
    })

    it('Softmax of equal inputs is uniform, and ignores a constant shift', function () {
        const layer = new SoftmaxLayer({inputShape: [4, 1, 1]})

        assertDeepEqual(layer.feedForward(new Volume([7, 7, 7, 7])).data[0][0], [0.25, 0.25, 0.25, 0.25])
        // softmax([0, ln 3]) = [1/4, 3/4], and adding 1000 to both changes nothing (the max is subtracted first)
        const two = new SoftmaxLayer({inputShape: [2, 1, 1]})
        assertRoundedEqual(two.feedForward(new Volume([1000, 1000 + Math.log(3)])).data[0][0], [0.25, 0.75], 12)
    })

    it('a whole conv -> relu -> fc network, by hand', function () {
        // conv (1 kernel [1, -1], bias 0, stride 1) on [3, 1, 4]: [3 - 1, 1 - 4] = [2, -3]
        // relu: [2, 0]
        // fc (weights [0.5, 10], bias 1): 0.5 * 2 + 10 * 0 + 1 = 2
        const nn = new NeuralNetwork()

        nn.addLayer('conv1d', {inputShape: [3, 1, 1], nbKernels: 1, kernelSize: 2, stride: 1,
            weights: [new Volume([1, -1])], biases: new Volume([0])})
        nn.addLayer('relu')
        nn.addLayer('fc', {nbNeurons: 1, weights: [new Volume([0.5, 10])], biases: new Volume([1])})

        assertDeepEqual(nn.predict(new Volume([3, 1, 4])).data[0][0], [2])
    })
})

describe('Layer audit: init scale', function () {
    it('random weights have mean 0 and standard deviation 1/sqrt(fan-in)', function () {
        // fan-in 50 -> sd = 1/sqrt(50) ~ 0.141. Keeps the variance of a weighted sum about equal to the variance
        // of one input (LeCun init), so activations neither blow up nor vanish layer after layer.
        const fanIn = 50
        const values = []

        for (let i = 0; i < 200; i++) {
            values.push(...new Volume(fanIn).data[0][0])
        }

        const mean = values.reduce((s, v) => s + v, 0) / values.length
        const sd = Math.sqrt(values.reduce((s, v) => s + (v - mean) ** 2, 0) / values.length)

        assert.ok(Math.abs(mean) < 0.01, 'mean ' + mean)
        assert.ok(Math.abs(sd - 1 / Math.sqrt(fanIn)) < 0.005, 'sd ' + sd)
    })
})

describe('flatten', function () {
    it('copies a Float64Array element by element', function () {
        const out = new Float64Array(3)

        assertDeepEqual(flatten(Float64Array.from([1, 2, 3]), out), [1, 2, 3])
    })
})

/*
 * Roadmap task 10: the layers walk flat arrays instead of data[d][h][w]. This reference is the textbook
 * nested-loop convolution, summing in the same order (bias, then tap by tap, channel by channel), so the flat
 * version must match it to the last bit, padding and stride included.
 */
describe('Flat forward pass matches the nested reference exactly', function () {
    /**
     * @param {number[][]} input [channel][position]
     * @param {number[][][]} kernels [kernel][channel][tap]
     * @param {number[]} biases
     */
    const referenceConv = (input, kernels, biases, stride, padding) => {
        const width = input[0].length
        const size = kernels[0][0].length
        const out = kernels.map(() => /** @type {number[]} */ ([]))

        for (let offset = -padding; offset + size <= width + padding; offset += stride) {
            kernels.forEach((kernel, k) => {
                let sum = biases[k]
                for (let tap = 0; tap < size; tap++) {
                    for (let c = 0; c < input.length; c++) {
                        const x = offset + tap
                        if (x >= 0 && x < width) sum += input[c][x] * kernel[c][tap]
                    }
                }
                out[k].push(sum)
            })
        }

        return out
    }

    // The layer computes several outputs at once (two kernels x four steps, see feedForward) and falls back
    // to one at a time for the leftovers and the padded edges, so the shapes cover: widths that are and are not
    // a multiple of the block, an odd number of kernels, one channel, stride 2 and padding.
    for (const [stride, padding, width, channels, nbKernels] of [
        [1, 0, 9, 3, 4], [1, 1, 9, 3, 4], [2, 1, 9, 3, 4],
        [1, 0, 14, 1, 5], [1, 1, 15, 2, 3], [2, 0, 21, 3, 7], [1, 2, 6, 2, 1],
    ]) {
        it(`Conv1D, ${channels} channels, ${nbKernels} kernels, width ${width}, stride ${stride}, padding ${padding}`, function () {
            // Awkward non-integer values, so a different summation order would show in the last bits.
            const wave = (/** @type {number} */ n, /** @type {number} */ phase) => Array.from({length: n}, (_, i) => Math.sin(i * 1.7 + phase) * 0.37)
            const input = Array.from({length: channels}, (_, c) => wave(width, c))
            const kernels = Array.from({length: nbKernels}, (_, k) => Array.from({length: channels}, (_, c) => wave(3, k + c + 3)))
            const biases = wave(nbKernels, 9)
            const layer = new Convolution1DLayer({
                nbKernels, kernelSize: 3, stride, padding, inputShape: [width, 1, channels],
                weights: kernels.map(kernel => new Volume(kernel)),
                biases: new Volume(biases)
            })

            const output = layer.feedForward(new Volume(input))

            assert.deepStrictEqual(output.toArray().map(plane => plane[0]), referenceConv(input, kernels, biases, stride, padding))
        })
    }

    for (const nbNeurons of [1, 3, 4, 5, 8, 9]) {
        it(`Fully connected, ${nbNeurons} neurons, sums each neuron in input order`, function () {
            const wave = (/** @type {number} */ n, /** @type {number} */ phase) => Array.from({length: n}, (_, i) => Math.sin(i * 1.7 + phase) * 0.37)
            const input = wave(23, 0.5)
            const weights = Array.from({length: nbNeurons}, (_, n) => wave(23, n + 1))
            const biases = wave(nbNeurons, 7)
            const layer = new FullyConnectedLayer({
                nbNeurons, inputShape: [23, 1, 1],
                weights: weights.map(row => new Volume(row)),
                biases: new Volume(biases)
            })

            const expected = weights.map((row, n) => {
                let sum = biases[n]
                for (let i = 0; i < input.length; i++) sum += input[i] * row[i]
                return sum
            })

            assert.deepStrictEqual(Array.from(layer.feedForward(new Volume(input)).values), expected)
        })
    }

    it('Fully connected reads a Volume input in flatten order', function () {
        const input = new Volume([[0.3, -1.2], [2.5, 0.7]])
        const layer = new FullyConnectedLayer({
            nbNeurons: 2, inputShape: [2, 1, 2],
            weights: [new Volume([0.1, 0.2, 0.3, 0.4]), new Volume([-1, 0.5, 0.25, 2])],
            biases: new Volume([0.05, -0.5])
        })

        assertDeepEqual(layer.feedForward(input).data[0][0], [
            0.05 + 0.3 * 0.1 + -1.2 * 0.2 + 2.5 * 0.3 + 0.7 * 0.4,
            -0.5 + 0.3 * -1 + -1.2 * 0.5 + 2.5 * 0.25 + 0.7 * 2
        ])
    })
})
